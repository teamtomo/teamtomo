"""The current functions against the classic ones, on both backends.

The classic functions are torch-fourier-slice's API before 0.7.0, kept frozen in
this directory. These tests show that the switch changes only what the changelog
lists; what the functions compute is pinned without them, by ground truths, the
periodic sampling reference, the Hermitian adjoint and finite differences.
Everything that uses the classic functions is here, so that removing this
directory removes them without breaking another test.
"""

import itertools

import numpy as np
import pytest
import torch
from _fourier_cases import (
    N_POSES,
    gradients_of,
    random_rotations,
    rfft_layouts,
)
from _ops import BACKENDS, assert_close
from scipy.spatial.transform import Rotation

import _classic
from _classic import (
    extract_central_slices_rfft_2d,
    extract_central_slices_rfft_3d,
    extract_central_slices_rfft_3d_multichannel,
    insert_central_slices_rfft_3d,
)
from _classic import (
    extract_central_slices_rfft_3d as classic_extract_central_slices_rfft_3d,
)
from _classic import (
    insert_central_slices_rfft_3d as classic_insert_central_slices_rfft_3d,
)
from _classic import project_2d_to_1d as classic_project_2d_to_1d
from _classic import project_3d_to_2d as classic_project_3d_to_2d
from torch_fourier_slice import reference


def _radius_mask(boxsize: int, fftfreq_max: float) -> torch.Tensor:
    """Boolean (H, W//2+1) mask of rfft pixels with |k| <= fftfreq_max."""
    h = torch.fft.fftshift(
        torch.fft.fftfreq(boxsize)
    )  # as the classic functions fftshift h
    w = torch.fft.rfftfreq(boxsize)
    ky, kx = torch.meshgrid(h, w, indexing="ij")
    return (ky**2 + kx**2).sqrt() <= fftfreq_max


def _blob_2d(
    sidelength: int, sigma: float = 4.0, centre: tuple[float, float] = (0.0, 0.0)
) -> torch.Tensor:
    """Isotropic 2D Gaussian on pixel ``sidelength // 2``, or ``centre`` (yx) off it."""
    axis = torch.arange(sidelength, dtype=torch.float32) - sidelength // 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.exp(-((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) / (2 * sigma**2))


def _angles(n: int, seed: int = 7) -> torch.Tensor:
    return 2 * torch.pi * torch.rand(n, generator=torch.Generator().manual_seed(seed))


def _blob_on_background(sidelength, background, sigma=3.0):
    """An off-centre Gaussian blob on a constant background."""
    axis = torch.arange(sidelength, dtype=torch.float32) - sidelength // 2
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
    r2 = (zz - 2.0) ** 2 + (yy + 3.0) ** 2 + (xx - 1.0) ** 2
    return torch.exp(-r2 / (2 * sigma**2)) + background


SIDELENGTH = 32


CENTER = SIDELENGTH // 2


def _gaussian_blobs(ndim: int, n_blobs: int, seed: int = 0) -> np.ndarray:
    """Randomly placed Gaussian blobs, an image or volume with no symmetry."""
    rng = np.random.default_rng(seed)
    grid = np.meshgrid(*[np.arange(SIDELENGTH) - CENTER] * ndim, indexing="ij")
    out = np.zeros((SIDELENGTH,) * ndim, dtype=np.float32)
    for _ in range(n_blobs):
        position = rng.uniform(-7, 7, ndim)
        d2 = sum((g - p) ** 2 for g, p in zip(grid, position, strict=True))
        out += np.exp(-d2 / (2 * 1.5**2))
    return out


def _cc(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def _tensor(array: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.ascontiguousarray(array), dtype=torch.float32)


@pytest.fixture
def volume() -> np.ndarray:
    return _gaussian_blobs(ndim=3, n_blobs=12)


@pytest.fixture
def rotations() -> np.ndarray:
    return Rotation.random(8, random_state=1).as_matrix()


N_ROTATIONS = 24


# a line only reaches the edge near the axis directions, so use many more
N_LINE_ROTATIONS = 256


def _linear_kernel(s: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, 1.0 - np.abs(s))


def _cubic_kernel(s: np.ndarray) -> np.ndarray:
    """Catmull-Rom (a = -0.5), as in the Mojo kernels."""
    s = np.abs(s)
    a = -0.5
    near = (a + 2) * s**3 - (a + 3) * s**2 + 1
    far = a * s**3 - 5 * a * s**2 + 8 * a * s - 4 * a
    return np.where(s <= 1, near, np.where(s <= 2, far, 0.0))


def _stencil(interpolation: str):
    if interpolation == "cubic":
        return _cubic_kernel, (-1, 0, 1, 2)
    return _linear_kernel, (0, 1)


def _reference_sample(
    dft: np.ndarray, k: np.ndarray, interpolation: str = "linear"
) -> np.ndarray:
    """Interpolate a DC-at-origin rfft of a square/cube at sample coordinates ``k``.

    ``k`` is ``(..., ndim)`` in voxels, ordered like the array's axes. Frequencies
    past the stored grid are read periodically, negative kx as the conjugate at -k,
    and points outside the Nyquist box are 0.
    """
    n = dft.shape[0]
    lo = n // 2 - n + 1

    def wrap(i):
        return np.mod(i - lo, n) + lo

    kernel, offsets = _stencil(interpolation)
    lower = np.floor(k)
    frac = k - lower
    lower = lower.astype(int)
    ndim = k.shape[-1]
    out = np.zeros(k.shape[:-1], dtype=np.complex128)
    for corner in itertools.product(offsets, repeat=ndim):
        weight = np.prod(
            [kernel(frac[..., i] - corner[i]) for i in range(ndim)], axis=0
        )
        idx = [wrap(lower[..., i] + corner[i]) for i in range(ndim)]
        conj = idx[-1] < 0
        idx = [np.where(conj, wrap(-i), i) for i in idx[:-1]] + [np.abs(idx[-1])]
        values = dft[(*(np.mod(i, n) for i in idx[:-1]), idx[-1])]
        out += weight * np.where(conj, values.conj(), values)
    in_box = np.all(np.abs(k) <= n / 2 + 1e-3, axis=-1)
    return np.where(in_box, out, 0)


def _n_edge_samples(k: np.ndarray, n: int, interpolation: str = "linear") -> int:
    """Samples inside the Nyquist box whose stencil leaves the stored grid."""
    _, offsets = _stencil(interpolation)
    lower = np.floor(k).astype(int)
    lo, hi = n // 2 - n + 1, n // 2
    outside = (lower + offsets[0] < lo) | (lower + offsets[-1] > hi)
    in_box = np.all(np.abs(k) <= n / 2 + 1e-3, axis=-1)
    return int(np.sum(np.any(outside, axis=-1) & in_box))


def _rotations(ndim: int) -> torch.Tensor:
    """Random float32 rotation matrices acting on zyx (yx) column vectors."""
    if ndim == 3:
        matrices = Rotation.random(N_ROTATIONS, random_state=7).as_matrix()
    else:
        angles = np.random.default_rng(7).uniform(0, 2 * np.pi, N_LINE_ROTATIONS)
        c, s = np.cos(angles), np.sin(angles)
        matrices = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    return torch.tensor(matrices, dtype=torch.float32)


def _slice_coordinates(n: int, rotations: torch.Tensor) -> np.ndarray:
    """(b, n, n//2+1, 3) zyx sample coordinates of a central slice, DC at origin."""
    ky, kx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.rfftfreq(n) * n, indexing="ij")
    grid = np.stack([np.zeros_like(ky), ky, kx], axis=-1)
    return np.einsum("bij,hwj->bhwi", rotations.double().numpy(), grid)


def _line_coordinates(n: int, rotations: torch.Tensor) -> np.ndarray:
    """(b, n//2+1, 2) yx sample coordinates of a central line, DC at origin."""
    kx = np.fft.rfftfreq(n) * n
    grid = np.stack([np.zeros_like(kx), kx], axis=-1)
    return np.einsum("bij,wj->bwi", rotations.double().numpy(), grid)


def _random_rfft(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    """rfft (DC at origin) of a random real array, so Hermitian symmetric."""
    generator = torch.Generator().manual_seed(seed)
    return torch.fft.rfftn(torch.randn(shape, generator=generator))


def _assert_matches(output: torch.Tensor, reference: np.ndarray, dft: torch.Tensor):
    scale = dft.abs().max().item()
    error = np.abs(output.numpy() - reference).max() / scale
    assert error < 1e-5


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
        volume_rfft=shifted, rotation_matrices=rot, zyx_matrices=True
    )
    out = backend.extract_central_slices_rfft_3d(
        rfft, rotation_matrices=rot, fftfreq_max=1.0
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
        volume_rfft=shifted, rotation_matrices=rot, zyx_matrices=True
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
        zyx_matrices=True,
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
        volume_rfft=shifted, rotation_matrices=rot, zyx_matrices=True, **ewald
    )
    flat = classic_extract_central_slices_rfft_3d(
        volume_rfft=shifted, rotation_matrices=rot, zyx_matrices=True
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
@pytest.mark.parametrize("background", [0.0, 0.3])
@pytest.mark.parametrize("d", [64, 63])
def test_line_projection_matches_classic(backend, d, background):
    """The classic function takes an active rotation R; the line is along R's
    first row. Both subtract the image's edge mean before padding and add its
    projection back, so a background projects alike too."""
    image = _blob_2d(d, sigma=3.0, centre=(4.0, -3.0)) + background
    angles = _angles(8)
    cos, sin = angles.cos(), angles.sin()
    rotations = torch.stack(
        [torch.stack([cos, -sin], dim=-1), torch.stack([sin, cos], dim=-1)], dim=-2
    )

    classic = classic_project_2d_to_1d(image, rotations)
    # the classic function takes xy matrices; directions are yx
    lines = backend.project_2d_to_1d(image, rotations[..., 0, :].flip(-1))
    assert torch.allclose(lines, classic, atol=1e-5 * classic.abs().max())


@pytest.mark.parametrize("background", [0.0, 0.3])
@pytest.mark.parametrize("sidelength", [64, 63])
def test_project_2d_to_1d_matches_classic(sidelength, background):
    """Runs without Mojo: an off-centre blob projects as the classic function
    does, with u the first row of its active rotation R, on a background too: both
    subtract the image's edge mean before padding and add its projection back.

    The blob's exact projection is the reference for the centred case (to the
    linear interpolation's accuracy).
    """
    axis = torch.arange(sidelength, dtype=torch.float32) - sidelength // 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    angles = (
        2 * torch.pi * torch.rand(N_POSES, generator=torch.Generator().manual_seed(7))
    )
    cos, sin = angles.cos(), angles.sin()
    rotations = torch.stack(
        [torch.stack([cos, -sin], dim=-1), torch.stack([sin, cos], dim=-1)], dim=-2
    )

    image = torch.exp(-((yy - 4.0) ** 2 + (xx + 3.0) ** 2) / 18.0) + background
    assert_close(
        reference.project_2d_to_1d(image, rotations[..., 0, :].flip(-1)),
        classic_project_2d_to_1d(image, rotations),
        rtol=1e-5,
    )

    centred = torch.exp(-(yy**2 + xx**2) / 32.0)
    lines = reference.project_2d_to_1d(centred, rotations[..., 0, :].flip(-1))
    assert_close(lines, centred.sum(dim=0).expand_as(lines), rtol=1e-2)


@pytest.mark.parametrize("background", [0.0, 0.3])
@pytest.mark.parametrize("sidelength", [32, 31])
@pytest.mark.parametrize("backend", BACKENDS)
def test_projection_matches_classic_without_a_cutoff(backend, sidelength, background):
    """With ``fftfreq_max=None`` the projection is the classic function's at its
    default, values and volume gradients, background and slice corners included.

    Both subtract the volume's edge mean before padding and add its projection
    back; without that step the background would ring against the padding.
    """
    rotations = random_rotations(N_POSES, seed=4)
    inputs = {"volume": _blob_on_background(sidelength, background)}

    def projection(volume):
        return backend.project_3d_to_2d(volume, rotations, fftfreq_max=None)

    def classic(volume):
        return classic_project_3d_to_2d(volume, rotations, zyx_matrices=True)

    assert_close(projection(**inputs), classic(**inputs), rtol=1e-5)
    actual = gradients_of(projection, inputs, {})["volume"]
    expected = gradients_of(classic, inputs, {})["volume"]
    assert_close(actual, expected, rtol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_project_3d_to_2d_matches_classic(backend, volume, rotations):
    projections = backend.project_3d_to_2d(_tensor(volume), _tensor(rotations))
    classic = _classic.project_3d_to_2d(
        _tensor(volume), _tensor(rotations), zyx_matrices=True
    )
    for a, b in zip(projections, classic, strict=True):
        assert _cc(a, b) > 0.9999


@pytest.mark.parametrize("sidelength", [16, 15])
def test_classic_slices_match_periodic_reference(sidelength):
    dft = _random_rfft((sidelength,) * 3)
    rotations = _rotations(ndim=3)
    k = _slice_coordinates(sidelength, rotations)
    assert _n_edge_samples(k, sidelength) > 100

    slices = extract_central_slices_rfft_3d(
        torch.fft.fftshift(dft, dim=(-3, -2)), rotations, zyx_matrices=True
    )
    slices = torch.fft.ifftshift(slices, dim=-2)
    _assert_matches(slices, _reference_sample(dft.numpy(), k), dft)


def test_classic_multichannel_slices_match_periodic_reference():
    sidelength = 16
    dft = torch.stack([_random_rfft((sidelength,) * 3, seed=i) for i in range(2)])
    rotations = _rotations(ndim=3)
    k = _slice_coordinates(sidelength, rotations)

    slices = extract_central_slices_rfft_3d_multichannel(
        torch.fft.fftshift(dft, dim=(-3, -2)), rotations, zyx_matrices=True
    )  # (b, c, h, w)
    slices = torch.fft.ifftshift(slices, dim=-2)
    for channel in range(2):
        expected = _reference_sample(dft[channel].numpy(), k)
        _assert_matches(slices[:, channel], expected, dft)


@pytest.mark.parametrize("sidelength", [16, 15])
def test_classic_lines_match_periodic_reference(sidelength):
    dft = _random_rfft((sidelength,) * 2)
    rotations = _rotations(ndim=2)
    k = _line_coordinates(sidelength, rotations)
    if sidelength % 2 == 0:  # odd lines stop at (n - 1) / 2, inside the stored grid
        assert _n_edge_samples(k, sidelength) > 50

    lines = extract_central_slices_rfft_2d(
        torch.fft.fftshift(dft, dim=-2),
        image_shape=(sidelength, sidelength),
        rotation_matrices=rotations,
        yx_matrices=True,
    )
    _assert_matches(lines, _reference_sample(dft.numpy(), k), dft)


@pytest.mark.parametrize("sidelength", [16, 15])
@pytest.mark.parametrize("backend", BACKENDS)
def test_backends_match_classic_slices(backend, sidelength):
    """Every pixel, including the slice corners and the Nyquist row."""
    extract = backend.extract_central_slices_rfft_3d
    dft = _random_rfft((sidelength,) * 3)
    rotations = _rotations(ndim=3)

    backend_slices = extract(dft.contiguous(), rotations, fftfreq_max=1.0)
    canonical = extract_central_slices_rfft_3d(
        torch.fft.fftshift(dft, dim=(-3, -2)), rotations, zyx_matrices=True
    )
    canonical = torch.fft.ifftshift(canonical, dim=-2)
    scale = dft.abs().max()
    assert torch.allclose(backend_slices, canonical, atol=1e-5 * scale.item(), rtol=0)


@pytest.mark.parametrize("sidelength", [16, 15])
@pytest.mark.parametrize("backend", BACKENDS)
def test_backends_match_classic_backprojection(backend, sidelength):
    """Every voxel of the data and weights, self-conjugate ones included."""
    insert = backend.insert_central_slices_rfft_3d
    rotations = _rotations(ndim=3)
    generator = torch.Generator().manual_seed(1)
    images = torch.randn((N_ROTATIONS, sidelength, sidelength), generator=generator)
    images_rfft = torch.fft.rfftn(images, dim=(-2, -1))

    # without weights, as the canonical insertion: both weigh every sample one
    backend_dft, backend_weights = insert(
        images_rfft,
        (sidelength,) * 3,
        rotations,
        fftfreq_max=1.0,
    )
    canonical, canonical_weights = insert_central_slices_rfft_3d(
        image_rfft=torch.fft.fftshift(images_rfft, dim=-2),
        volume_shape=(sidelength,) * 3,
        rotation_matrices=rotations,
        zyx_matrices=True,
    )
    canonical = torch.fft.ifftshift(canonical, dim=(-3, -2))
    canonical_weights = torch.fft.ifftshift(canonical_weights, dim=(-3, -2))

    # both relative to the largest value: the Mojo CPU insertion adds in a
    # varying order (atomics across threads), so float32 rounding varies by run
    scale = canonical.abs().max().item()
    assert torch.allclose(backend_dft, canonical, atol=1e-5 * scale, rtol=0)
    weight_scale = canonical_weights.max().item()
    assert torch.allclose(
        backend_weights, canonical_weights, atol=1e-5 * weight_scale, rtol=0
    )

    def reconstruct(dft, weights):
        normalised = torch.where(weights > 1e-3, dft / weights, 0)
        return torch.fft.irfftn(normalised, s=(sidelength,) * 3)

    backend_volume = reconstruct(backend_dft, backend_weights)
    canonical_volume = reconstruct(canonical, canonical_weights)
    assert torch.allclose(
        backend_volume,
        canonical_volume,
        atol=1e-5 * canonical_volume.abs().max().item(),
    )
