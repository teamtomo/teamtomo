"""Extraction and insertion of central slices, on both backends.

Against the classic functions (the package's own before 0.7.0, which take the
rfft fftshifted along its non-redundant axes) inside the Nyquist circle, and
against what a central slice is: the identity's slice is the kz = 0 plane, a
shift is a phase ramp, slices of symmetry-related poses are conjugates.
"""

import os

import numpy as np
import pytest
import torch
import urllib3
from _classic import (
    extract_central_slices_rfft_3d as classic_extract_central_slices_rfft_3d,
)
from _classic import (
    insert_central_slices_rfft_3d as classic_insert_central_slices_rfft_3d,
)
from _fourier_cases import random_rotations, rfft_layouts
from _ops import BACKENDS, DEVICES
from scipy.spatial.transform import Rotation
from scipy.stats import special_ortho_group
from ttsim3d.models import Simulator, SimulatorConfig


def _radius_mask(boxsize: int, fftfreq_max: float) -> torch.Tensor:
    """Boolean (H, W//2+1) mask of rfft pixels with |k| <= fftfreq_max."""
    h = torch.fft.fftshift(
        torch.fft.fftfreq(boxsize)
    )  # as the classic functions fftshift h
    w = torch.fft.rfftfreq(boxsize)
    ky, kx = torch.meshgrid(h, w, indexing="ij")
    return (ky**2 + kx**2).sqrt() <= fftfreq_max


# NOTE: These are sets of ZYZ Euler angles, in degrees, which should produce mirrored
# projections (i.e. are 180 degrees apart in orientation space) *and* have ambiguous
# points lying around x=0 in Fourier space. Slice extraction should handle these cases
# exactly and produce conjugate slices.
ORIENTATION_SYMMETRY_PAIRS = [
    ([0, 0, 0], [0, 0, 180]),
    ([0, 0, 0], [180, 0, 0]),
    ([0, 20, 0], [0, 20, 180]),
    ([0, 20, 90], [0, 20, 270]),
    ([0, 60, 0], [0, 60, 180]),
    ([90, 90, 0], [90, 90, 180]),
    ([45, 0, 0], [45, 0, 180]),
    ([45, 90, 0], [45, 90, 180]),
]


def setup_slice_volume(
    pixel_spacing: float = 1.0, volume_dim: int = 128
) -> torch.Tensor:
    """Downloads and prepares a test volume from a set PDB file using ttsim3D."""
    tmp_dir = os.path.join(os.path.dirname(__file__), "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    # Download PDB file
    url = "https://files.rcsb.org/download/pdb_00007myi.cif"
    pdb_path = os.path.join(tmp_dir, "pdb_00007myi.cif")
    if not os.path.exists(pdb_path):
        http = urllib3.PoolManager()
        response = http.request("GET", url)
        with open(pdb_path, "wb") as f:
            f.write(response.data)

    # Instantiate the configuration object
    sim_conf = SimulatorConfig(
        voltage=300.0,  # in keV
        apply_dose_weighting=True,
        dose_start=0.0,  # in e-/A^2
        dose_end=35.0,  # in e-/A^2
        upsampling=2,
    )

    # Instantiate the simulator
    sim = Simulator(
        pdb_filepath=pdb_path,
        pixel_spacing=pixel_spacing,  # Angstroms
        volume_shape=(volume_dim, volume_dim, volume_dim),
        b_factor_scaling=1.0,
        additional_b_factor=0.0,
        simulator_config=sim_conf,
    )

    return sim.run()


# Even and odd sizes. In float32, `fftfreq(n) * n` lands just outside the array for
# the edge samples of some odd sizes (7, 51, 105, ...): the most negative frequency
# just below index 0 and the highest rfft frequency just above index n // 2.
IDENTITY_SIDELENGTHS = [7, 20, 21, 51, 96, 97, 105, 112]


@pytest.mark.parametrize("backend", BACKENDS)
def test_identity_exact_in_band(backend):
    """Identity rotation needs no interpolation -> in-band agreement is exact.

    (The Nyquist edge is covered in ``test_nyquist_edge.py``.)
    """
    torch.manual_seed(0)
    d = 32
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft, shifted = rfft_layouts(volume)

    rot = torch.eye(3).reshape(1, 3, 3)
    ref = classic_extract_central_slices_rfft_3d(
        volume_rfft=shifted, rotation_matrices=rot
    )
    out = backend.extract_central_slices_rfft_3d(
        rfft, zyx_matrices=True, rotation_matrices=rot, fftfreq_max=1.0
    )
    out_shifted = torch.fft.fftshift(out, dim=-2)

    mask = _radius_mask(d, fftfreq_max=0.45)
    assert torch.allclose(out_shifted[:, mask], ref[:, mask], atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_extraction_matches_classic_within_nyquist(backend):
    """Random rotations agree with the classic extraction inside the Nyquist circle."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 32
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft, shifted = rfft_layouts(volume)

    rot = torch.tensor(
        Rotation.random(8, random_state=2).as_matrix(), dtype=torch.float32
    )
    ref = classic_extract_central_slices_rfft_3d(
        volume_rfft=shifted, rotation_matrices=rot
    )
    out = backend.extract_central_slices_rfft_3d(
        rfft, rotation_matrices=rot
    )  # (1, 8, d, d//2+1)
    out_shifted = torch.fft.fftshift(out, dim=-2)

    mask = _radius_mask(d, fftfreq_max=0.4)  # stay clear of the out-of-band corners
    diff = (out_shifted - ref).abs()[:, mask]
    scale = ref.abs()[:, mask].mean()
    assert diff.max() < 1e-2 * scale.clamp(min=1.0) + 1e-3
    assert diff.mean() < 1e-4 * scale.clamp(min=1.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_shifts_apply_phase_ramp(backend):
    """A 2D shift must apply the expected Fourier phase ramp."""
    torch.manual_seed(1)
    d = 16
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft, _ = rfft_layouts(volume)
    rot = torch.eye(3).reshape(1, 3, 3)

    no_shift = backend.extract_central_slices_rfft_3d(
        rfft, zyx_matrices=True, rotation_matrices=rot
    )
    shift = torch.tensor([[[2.0, -3.0]]])  # (1, 1, 2) xy
    with_shift = backend.extract_central_slices_rfft_3d(
        rfft, zyx_matrices=True, rotation_matrices=rot, shifts_2d=shift, yx_shifts=True
    )

    # Build the expected phase ramp: phase = -2pi/box * (ky*sx + kx*sy)
    ky = torch.fft.fftfreq(d)[:, None] * d  # rfft-ordered cycles (DC at origin)
    kx = torch.fft.rfftfreq(d)[None, :] * d
    phase = -2.0 * np.pi / d * (ky * shift[0, 0, 0] + kx * shift[0, 0, 1])
    ramp = torch.complex(torch.cos(phase), torch.sin(phase))
    assert torch.allclose(with_shift[0], no_shift[0] * ramp, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_insertion_matches_classic_within_nyquist(backend):
    """The insertion agrees with the classic insertion inside the band.

    Slices are the rfft of real images, so they carry the Hermitian symmetry
    both kernels assume on the kx=0 plane. The DC voxel is excluded: it picks up
    an (unphysical) imaginary part from neighbouring samples splatting onto it,
    and the two kernels distribute that differently.
    """
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 24
    P = 6
    fftfreq_max = 0.4
    rot = torch.tensor(
        Rotation.random(P, random_state=1).as_matrix(), dtype=torch.float32
    )
    images = torch.randn(P, d, d, dtype=torch.float32)
    proj = torch.fft.rfftn(images, dim=(-2, -1))  # Hermitian, DC at origin

    mine, mine_w = backend.insert_central_slices_rfft_3d(
        proj,
        (d,) * 3,
        rotation_matrices=rot,
        weights=torch.ones_like(proj, dtype=torch.float32),
        fftfreq_max=fftfreq_max,
    )
    ref, ref_w = classic_insert_central_slices_rfft_3d(
        image_rfft=torch.fft.fftshift(proj, dim=-2),  # classic: DC centred on h
        volume_shape=(d, d, d),
        rotation_matrices=rot,
        fftfreq_max=fftfreq_max,
    )
    ref = torch.fft.ifftshift(ref, dim=(-3, -2))  # classic -> DC at origin
    ref_w = torch.fft.ifftshift(ref_w, dim=(-3, -2))
    assert mine.shape == ref.shape

    kz = torch.fft.fftfreq(d)[:, None, None]
    ky = torch.fft.fftfreq(d)[None, :, None]
    kx = torch.fft.rfftfreq(d)[None, None, :]
    in_band = (kz**2 + ky**2 + kx**2).sqrt() < 0.3
    in_band[0, 0, 0] = False  # DC, see docstring

    scale = ref[in_band].abs().mean()
    assert (mine - ref).abs()[in_band].max() < 5e-3 * scale
    # the accumulated density (weights of ones) must match closely everywhere
    assert torch.allclose(mine_w[in_band], ref_w[in_band], atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rank_single_and_multichannel(backend):
    """Fourier-layer extract/insert: single (squeeze) vs multichannel (transpose)."""

    torch.manual_seed(0)
    d, P, bv = 24, 5, 3
    dh = d // 2 + 1
    rot = random_rotations(P, 1)  # (P, 3, 3) -- shared poses
    vols = torch.randn(bv, d, d, dh, dtype=torch.complex64)

    # single extract: (d, h, w) -> (P, h, w)
    s0 = backend.extract_central_slices_rfft_3d(vols[0], rot)
    assert s0.shape == (P, d, dh)

    # multichannel, shared poses: (bv, d, h, w) -> (P, bv, h, w)
    sm = backend.extract_central_slices_rfft_3d_multichannel(vols, rot)
    assert sm.shape == (P, bv, d, dh)
    for i in range(bv):
        assert torch.allclose(
            sm[:, i], backend.extract_central_slices_rfft_3d(vols[i], rot)
        )

    # multichannel, per-volume poses: rotations (bv, P, 3, 3)
    rots_pv = torch.stack([random_rotations(P, i + 1) for i in range(bv)])
    smp = backend.extract_central_slices_rfft_3d_multichannel(vols, rots_pv)
    assert smp.shape == (P, bv, d, dh)
    for i in range(bv):
        ref = backend.extract_central_slices_rfft_3d(vols[i], rots_pv[i])
        assert torch.allclose(smp[:, i], ref, atol=1e-5)  # float32 rounding

    # single insert: (P, h, w) -> (d, h, w)
    imgs = torch.randn(P, d, dh, dtype=torch.complex64)
    v0, w0 = backend.insert_central_slices_rfft_3d(imgs, (d,) * 3, rot)
    assert v0.shape == w0.shape == (d, d, dh)

    # multichannel insert: (P, bv, h, w) -> (bv, d, h, w)
    imgs_m = torch.randn(P, bv, d, dh, dtype=torch.complex64)
    vm, wm = backend.insert_central_slices_rfft_3d_multichannel(imgs_m, (d,) * 3, rot)
    assert vm.shape == wm.shape == (bv, d, d, dh)
    for i in range(bv):
        vi, _ = backend.insert_central_slices_rfft_3d(imgs_m[:, i], (d,) * 3, rot)
        assert torch.allclose(vm[i], vi)

    # gradients flow through the rank adaptation (squeeze / transpose)
    v = vols[0].clone().requires_grad_(True)
    backend.extract_central_slices_rfft_3d(v, rot).abs().pow(2).sum().backward()
    assert v.grad is not None and v.grad.shape == vols[0].shape


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_is_more_accurate_than_linear(backend):
    """Tricubic interpolation beats trilinear against an exact ground truth.

    The rfft of an isotropic blob is itself isotropic, so its exact central slice
    is the *same* for every rotation -- and the identity rotation samples the
    volume on integer coordinates, i.e. with no interpolation at all. That makes
    the identity slice an exact reference, and any deviation of a rotated slice
    from it pure interpolation error.
    """
    from scipy.spatial.transform import Rotation

    d = 48
    axis = torch.arange(d, dtype=torch.float32) - d // 2
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
    volume = torch.exp(-(zz**2 + yy**2 + xx**2) / (2 * 3.0**2))
    rfft, _ = rfft_layouts(volume)
    cutoff = 0.25  # stay well inside the band, away from the boundary clamp

    truth = backend.extract_central_slices_rfft_3d(
        rfft,
        zyx_matrices=True,
        rotation_matrices=torch.eye(3).reshape(1, 3, 3),
        fftfreq_max=cutoff,
    )[0]
    rotations = torch.tensor(
        Rotation.random(8, random_state=5).as_matrix(), dtype=torch.float32
    )

    errors = {}
    for interpolation in ("linear", "cubic"):
        out = backend.extract_central_slices_rfft_3d(
            rfft,
            zyx_matrices=True,
            rotation_matrices=rotations,
            fftfreq_max=cutoff,
            interpolation=interpolation,
        )
        errors[interpolation] = (out - truth[None]).abs().mean()

    scale = truth.abs().mean()
    assert errors["cubic"] < 0.01 * scale
    assert 3 * errors["cubic"] < errors["linear"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("flip_sign", [False, True])
def test_ewald_curvature_matches_classic(backend, flip_sign):
    """The Ewald arguments bend the slice exactly as the classic extraction does."""
    from scipy.spatial.transform import Rotation

    torch.manual_seed(0)
    d = 32
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft, shifted = rfft_layouts(volume)
    rot = torch.tensor(
        Rotation.random(8, random_state=2).as_matrix(), dtype=torch.float32
    )
    # a tiny pixel size makes the curvature large enough to matter at d = 32
    ewald = {
        "apply_ewald_curvature": True,
        "ewald_voltage_kv": 200.0,
        "ewald_flip_sign": flip_sign,
        "ewald_px_size": 0.02,
    }
    ref = classic_extract_central_slices_rfft_3d(
        volume_rfft=shifted, rotation_matrices=rot, **ewald
    )
    flat = classic_extract_central_slices_rfft_3d(
        volume_rfft=shifted, rotation_matrices=rot
    )
    out = backend.extract_central_slices_rfft_3d(rfft, rotation_matrices=rot, **ewald)
    out_shifted = torch.fft.fftshift(out, dim=-2)

    mask = _radius_mask(d, fftfreq_max=0.3)  # curved slice must stay in band
    # the classic extraction zeroes the DC pixel for some rotations with a curvature
    mask[d // 2, 0] = False
    scale = ref.abs()[:, mask].mean()
    assert (flat - ref).abs()[:, mask].mean() > 0.1 * scale  # not vacuous
    diff = (out_shifted - ref).abs()[:, mask]
    assert diff.max() < 1e-2 * scale.clamp(min=1.0) + 1e-3
    assert diff.mean() < 1e-4 * scale.clamp(min=1.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_output_shape_and_batching(backend):
    """Multi-volume / per-volume poses and custom output_shape (pose-major out)."""

    torch.manual_seed(2)
    d = 16
    vols = torch.randn(2, d, d, d, dtype=torch.float32)
    # (bv=2, d, d, d//2+1)
    rfft = torch.stack([rfft_layouts(v)[0] for v in vols])

    rot = torch.eye(3).reshape(1, 1, 3, 3).repeat(2, 3, 1, 1)  # (bv=2, P=3, 3, 3)
    out = backend.extract_central_slices_rfft_3d_multichannel(rfft, rot)
    assert out.shape == (3, 2, d, d // 2 + 1)  # (P, bv, h, w)
    assert out.is_complex()

    out_small = backend.extract_central_slices_rfft_3d_multichannel(
        rfft, rot, output_shape=(8, 8)
    )
    assert out_small.shape == (3, 2, 8, 8 // 2 + 1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_shifts_default_to_xyz_order(backend):
    """Shifts are xyz / xy by default; the zyx / yx flags take them flipped."""
    torch.manual_seed(0)
    d, P = 16, 4
    rfft = torch.randn(d, d, d // 2 + 1, dtype=torch.complex64)
    proj = torch.randn(P, d, d // 2 + 1, dtype=torch.complex64)
    rot = random_rotations(P, 3)
    s3 = torch.randn(1, P, 3) * 0.5
    s2 = torch.randn(1, P, 2) * 0.5
    flipped = {
        "shifts_3d": s3.flip(-1),
        "shifts_2d": s2.flip(-1),
        "zyx_shifts": True,
        "yx_shifts": True,
    }

    xyz = backend.extract_central_slices_rfft_3d(rfft, rot, shifts_3d=s3, shifts_2d=s2)
    zyx = backend.extract_central_slices_rfft_3d(rfft, rot, **flipped)
    unshifted = backend.extract_central_slices_rfft_3d(rfft, rot)
    assert torch.equal(xyz, zyx)
    assert not torch.allclose(xyz, unshifted, atol=1e-4)

    xyz_vol, _ = backend.insert_central_slices_rfft_3d(
        proj, (d,) * 3, rot, shifts_3d=s3, shifts_2d=s2
    )
    zyx_vol, _ = backend.insert_central_slices_rfft_3d(proj, (d,) * 3, rot, **flipped)
    # atomic accumulation order varies between runs: not bit-for-bit
    assert torch.allclose(xyz_vol, zyx_vol, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d(backend, device: str):
    """Tests the extract_central_slices_rfft_3d function (standard, no edge cases)."""
    volume = setup_slice_volume().to(device)
    image_shape = volume.shape

    # Prepare volume for slicing in RFFT (DC at the origin)
    volume_rfft = torch.fft.ifftshift(volume, dim=(-3, -2, -1))
    volume_rfft = torch.fft.rfftn(volume_rfft, dim=(-3, -2, -1))

    # Prepare random rotation matrices
    num_slices = 10
    rotation_matrices = special_ortho_group.rvs(dim=3, size=num_slices)

    slices = backend.extract_central_slices_rfft_3d(
        volume_rfft=volume_rfft,
        rotation_matrices=torch.tensor(rotation_matrices, device=device),
    )

    assert slices.device.type == device
    assert torch.is_complex(slices)
    assert slices.shape == (num_slices, image_shape[-2], image_shape[-1] // 2 + 1)

    # Check that the slice has Friedel symmetry along x=0
    x_zero_line = slices[:, :, 0]
    slice_half = x_zero_line[:, 1 : x_zero_line.shape[1] // 2]
    slice_conj_half = torch.conj(x_zero_line[:, -(x_zero_line.shape[1] // 2 - 1) :])
    slice_conj_half = torch.flip(slice_conj_half, dims=[1])

    # float32 resolution at the slice's magnitude, as in the symmetry tests below
    atol = 1e-6 * slices.abs().max().item()
    assert torch.allclose(slice_half, slice_conj_half, atol=atol), (
        "Extracted slices do not obey Friedel symmetry along x=0 (expected for rfft)."
    )


@pytest.mark.parametrize("multichannel", [False, True])
@pytest.mark.parametrize("sidelength", IDENTITY_SIDELENGTHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d_identity_is_central_plane(
    backend, sidelength: int, multichannel: bool
):
    """At the identity, the extracted slice is the z = 0 plane of the DFT."""
    n = sidelength
    volume = torch.randn((n, n, n), generator=torch.Generator().manual_seed(n))
    volume_rfft = torch.fft.ifftshift(volume, dim=(-3, -2, -1))
    volume_rfft = torch.fft.rfftn(volume_rfft, dim=(-3, -2, -1))
    expected = volume_rfft[0]

    # every frequency: the default cutoff (0.5) leaves out the slice's corners
    if multichannel:
        slices = backend.extract_central_slices_rfft_3d_multichannel(
            volume_rfft[None], torch.eye(3)[None], fftfreq_max=None
        )[0, 0]
    else:
        slices = backend.extract_central_slices_rfft_3d(
            volume_rfft, torch.eye(3)[None], fftfreq_max=None
        )[0]

    # every sample, including the Nyquist row and column, is read from the array
    assert torch.all(slices != 0)
    atol = 1e-5 * expected.abs().max().item()
    torch.testing.assert_close(slices, expected, rtol=1e-4, atol=atol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("angle_pair", ORIENTATION_SYMMETRY_PAIRS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d_symmetry_cases(
    backend, device: str, angle_pair: tuple[list[float], list[float]]
):
    """Tests extract_central_slices_rfft_3d on symmetry-related orientations."""
    volume = setup_slice_volume().to(device)

    # Prepare volume for slicing in RFFT (DC at the origin)
    volume_rfft = torch.fft.ifftshift(volume, dim=(-3, -2, -1))
    volume_rfft = torch.fft.rfftn(volume_rfft, dim=(-3, -2, -1))

    left_angles, right_angles = angle_pair

    left_rot = Rotation.from_euler("ZYZ", left_angles, degrees=True).as_matrix()
    right_rot = Rotation.from_euler("ZYZ", right_angles, degrees=True).as_matrix()

    left_rot = torch.from_numpy(left_rot).to(device)[None]
    right_rot = torch.from_numpy(right_rot).to(device)[None]

    # Extract slices for both orientations
    left_slice = backend.extract_central_slices_rfft_3d(
        volume_rfft=volume_rfft,
        rotation_matrices=left_rot,
    )
    right_slice = backend.extract_central_slices_rfft_3d(
        volume_rfft=volume_rfft,
        rotation_matrices=right_rot,
    )

    # Check that the slices are conjugates of each other, to float32 precision at
    # the slice's scale: the 180 degree matrix keeps ~1e-16 entries, which can move
    # a sample by a rounding step on some platforms (arm64)
    atol = 1e-6 * left_slice.abs().max().item()
    assert torch.allclose(left_slice, torch.conj(right_slice), atol=atol), (
        f"Slices for angles {left_angles} and {right_angles} are not conjugates."
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("angle_pair", ORIENTATION_SYMMETRY_PAIRS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d_symmetry_cases_large_volume(
    backend, device: str, angle_pair: tuple[list[float], list[float]]
):
    """Tests extract_central_slices_rfft_3d on symmetry-related orientations."""
    volume = setup_slice_volume().to(device)

    # Prepare volume for slicing in RFFT (DC at the origin)
    volume_rfft = torch.fft.ifftshift(volume, dim=(-3, -2, -1))
    volume_rfft = torch.fft.rfftn(volume_rfft, dim=(-3, -2, -1))

    left_angles, right_angles = angle_pair

    left_rot = Rotation.from_euler("ZYZ", left_angles, degrees=True).as_matrix()
    right_rot = Rotation.from_euler("ZYZ", right_angles, degrees=True).as_matrix()

    left_rot = torch.from_numpy(left_rot).to(device)[None]
    right_rot = torch.from_numpy(right_rot).to(device)[None]

    # Extract slices for both orientations
    left_slice = backend.extract_central_slices_rfft_3d(
        volume_rfft=volume_rfft,
        rotation_matrices=left_rot,
    )
    right_slice = backend.extract_central_slices_rfft_3d(
        volume_rfft=volume_rfft,
        rotation_matrices=right_rot,
    )

    # Check that the slices are conjugates of each other, to float32 precision at
    # the slice's scale: the 180 degree matrix keeps ~1e-16 entries, which can move
    # a sample by a rounding step on some platforms (arm64)
    atol = 1e-6 * left_slice.abs().max().item()
    assert torch.allclose(left_slice, torch.conj(right_slice), atol=atol), (
        f"Slices for angles {left_angles} and {right_angles} are not conjugates."
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d_symmetry_random_angles(backend, device: str):
    """Generates and tests random angle pairs that should produce conjugate slices."""
    NUM_ORIENTATIONS = 100

    left_angles = torch.zeros((NUM_ORIENTATIONS, 3))
    left_angles[:, 0] = torch.rand(NUM_ORIENTATIONS) * 360
    left_angles[:, 1] = torch.rand(NUM_ORIENTATIONS) * 180
    left_angles[:, 2] = torch.rand(NUM_ORIENTATIONS) * 360

    volume = setup_slice_volume().to(device)

    # Prepare volume for slicing in RFFT (DC at the origin)
    volume_rfft = torch.fft.ifftshift(volume, dim=(-3, -2, -1))
    volume_rfft = torch.fft.rfftn(volume_rfft, dim=(-3, -2, -1))

    # Angles on the right side are rotated 180 degrees for in-plane rotation
    right_offset = Rotation.from_euler("ZYZ", [0, 0, 180], degrees=True).as_matrix()

    for i in range(NUM_ORIENTATIONS):
        left_rot = Rotation.from_euler(
            "ZYZ", left_angles[i].numpy(), degrees=True
        ).as_matrix()
        right_rot = left_rot @ right_offset

        left_rot = torch.from_numpy(left_rot).to(device)[None]
        right_rot = torch.from_numpy(right_rot).to(device)[None]

        # Extract slices for both orientations
        left_slice = backend.extract_central_slices_rfft_3d(
            volume_rfft=volume_rfft,
            rotation_matrices=left_rot,
        )
        right_slice = backend.extract_central_slices_rfft_3d(
            volume_rfft=volume_rfft,
            rotation_matrices=right_rot,
        )

        # to float32 precision at the slice's scale, as above
        atol = 1e-6 * left_slice.abs().max().item()
        assert torch.allclose(left_slice, torch.conj(right_slice), atol=atol), (
            "Slices are not conjugates."
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("multichannel", [False, True])
@pytest.mark.parametrize("sidelength", [7, 20, 21, 51, 96, 97, 105, 112])
def test_insert_central_slices_rfft_3d_identity_fills_central_plane(
    backend, sidelength, multichannel
):
    """At the identity, every sample of the slice lands on the z = 0 plane.

    Covers the edge samples which float32 places just outside the array for some odd
    sizes (7, 51, 105, ...), and, for even sizes, the -Nyquist sample on the x = 0
    line, which is its own Friedel mate and must not be dropped as redundant.
    """
    n = sidelength
    image = torch.randn((n, n), generator=torch.Generator().manual_seed(n))
    image_rfft = torch.fft.rfftn(torch.fft.ifftshift(image), dim=(-2, -1))

    # every frequency: the default cutoff (0.5) leaves out the slice's corners
    if multichannel:
        dft, weights = backend.insert_central_slices_rfft_3d_multichannel(
            image_rfft[None, None], (n, n, n), torch.eye(3)[None], fftfreq_max=None
        )
        dft, weights = dft[0], weights[0]
    else:
        dft, weights = backend.insert_central_slices_rfft_3d(
            image_rfft[None], (n, n, n), torch.eye(3)[None], fftfreq_max=None
        )

    assert torch.all(weights[0] > 0)
    atol = 1e-5 * image_rfft.abs().max().item()
    torch.testing.assert_close(dft[0] / weights[0], image_rfft, rtol=1e-4, atol=atol)
