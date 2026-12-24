"""Extraction and insertion of central slices, on both backends.

Against the classic functions (the package's own before 0.7.0, which take the
rfft fftshifted along its non-redundant axes) inside the Nyquist circle, and
against what a central slice is: the identity's slice is the kz = 0 plane, a
shift is a phase ramp, slices of symmetry-related poses are conjugates.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from _fourier_cases import rfft_layouts
from _ops import BACKENDS, DEVICES
from scipy.spatial.transform import Rotation
from scipy.stats import special_ortho_group
from ttsim3d.models import Simulator, SimulatorConfig

# PDB 7MYI as RCSB serves it, gzipped: in the repository (CC0), so no network
PDB_7MYI = Path(__file__).parent / "data" / "pdb_00007myi.cif.gz"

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


def _zyx(matrix: np.ndarray) -> np.ndarray:
    """scipy's xyz matrix as the same rotation of zyx vectors."""
    return np.ascontiguousarray(matrix[..., ::-1, ::-1])


def setup_slice_volume(
    pixel_spacing: float = 1.0, volume_dim: int = 128
) -> torch.Tensor:
    """Simulates a test volume of PDB 7MYI using ttsim3D."""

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
        pdb_filepath=PDB_7MYI,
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
def test_shifts_apply_phase_ramp(backend):
    """A 2D shift must apply the expected Fourier phase ramp."""
    torch.manual_seed(1)
    d = 16
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft, _ = rfft_layouts(volume)
    rot = torch.eye(3).reshape(1, 3, 3)

    no_shift = backend.extract_central_slices_rfft_3d(rfft, rotation_matrices=rot)
    shift = torch.tensor([[[2.0, -3.0]]])  # (1, 1, 2) yx
    with_shift = backend.extract_central_slices_rfft_3d(
        rfft, rotation_matrices=rot, shifts_2d=shift
    )

    # Build the expected phase ramp: phase = -2pi/box * (ky*sy + kx*sx)
    ky = torch.fft.fftfreq(d)[:, None] * d  # rfft-ordered cycles (DC at origin)
    kx = torch.fft.rfftfreq(d)[None, :] * d
    phase = -2.0 * np.pi / d * (ky * shift[0, 0, 0] + kx * shift[0, 0, 1])
    ramp = torch.complex(torch.cos(phase), torch.sin(phase))
    assert torch.allclose(with_shift[0], no_shift[0] * ramp, atol=1e-4)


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
            rotation_matrices=rotations,
            fftfreq_max=cutoff,
            interpolation=interpolation,
        )
        errors[interpolation] = (out - truth[None]).abs().mean()

    scale = truth.abs().mean()
    assert errors["cubic"] < 0.01 * scale
    assert 3 * errors["cubic"] < errors["linear"]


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

    left_rot = _zyx(Rotation.from_euler("ZYZ", left_angles, degrees=True).as_matrix())
    right_rot = _zyx(Rotation.from_euler("ZYZ", right_angles, degrees=True).as_matrix())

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

    left_rot = _zyx(Rotation.from_euler("ZYZ", left_angles, degrees=True).as_matrix())
    right_rot = _zyx(Rotation.from_euler("ZYZ", right_angles, degrees=True).as_matrix())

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
    right_offset = _zyx(
        Rotation.from_euler("ZYZ", [0, 0, 180], degrees=True).as_matrix()
    )

    for i in range(NUM_ORIENTATIONS):
        left_rot = _zyx(
            Rotation.from_euler("ZYZ", left_angles[i].numpy(), degrees=True).as_matrix()
        )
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
def test_opposite_curvature_gives_the_missing_half_of_a_curved_slice(backend):
    """The full slice of an Ewald sphere is two rfft slices, of opposite curvature.

    A curved slice isn't Hermitian, so its kx < 0 half isn't the conjugate of its
    kx > 0 half. It is the conjugate of the slice bent the other way, as the mirror
    of a sphere is the opposite sphere: ``F+(-k) = conj F-(k)``. Here ``F+(-k)`` is
    read directly, by turning the slice 180 degrees in its own plane.
    """
    n = 20
    volume = torch.randn((n, n, n), generator=torch.Generator().manual_seed(0))
    volume_rfft = torch.fft.rfftn(volume)
    rotations = torch.tensor(
        Rotation.random(4, random_state=0).as_matrix(), dtype=torch.float32
    )
    half_turn = torch.diag(torch.tensor([1.0, -1.0, -1.0]))

    def curved_slices(matrices, flip_sign):
        return backend.extract_central_slices_rfft_3d(
            volume_rfft,
            matrices,
            apply_ewald_curvature=True,
            ewald_px_size=0.03,
            ewald_flip_sign=flip_sign,
        )

    other_half = curved_slices(rotations @ half_turn, flip_sign=False)
    opposite = curved_slices(rotations, flip_sign=True)
    atol = 1e-5 * opposite.abs().max().item()
    torch.testing.assert_close(other_half, opposite.conj(), rtol=0, atol=atol)
    # the curvature matters here: the slice is not its own other half
    same = curved_slices(rotations, flip_sign=False)
    assert not torch.allclose(other_half, same.conj(), atol=1e3 * atol)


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
