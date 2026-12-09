"""Projection and backprojection, on both backends.

The padding, the FFTs and the gridding correction around the Fourier layer.
The workhorse is an isotropic Gaussian blob: its projection is the same in every
direction, so ``volume.sum(dim=0)`` is an exact ground truth at any pose. Also
against the classic functions, and by round trips through a backprojection.
"""

import numpy as np
import pytest
import torch
from _classic import project_2d_to_1d as classic_project_2d_to_1d
from _classic import project_3d_to_2d as classic_project_3d_to_2d
from _fourier_cases import (
    MAGNIFICATION,
    N_POSES,
    gaussian_blob,
    gradients_of,
    random_directions,
    random_rotations,
)
from _ops import BACKENDS, DEVICES, assert_close
from scipy.spatial.transform import Rotation
from scipy.stats import special_ortho_group
from torch_fourier_shell_correlation import fsc

from torch_fourier_slice import reference
from torch_fourier_slice._gridding import _kernel_transform, gridding_correction


def _rotations(n: int, seed: int = 7) -> torch.Tensor:
    """Random rotation matrices."""
    xyz = torch.tensor(
        Rotation.random(n, random_state=seed).as_matrix(), dtype=torch.float32
    )
    return torch.flip(xyz, dims=(-2, -1)).contiguous()


def _interpolation_kernel(u: torch.Tensor, interpolation: str) -> torch.Tensor:
    """The interpolation kernels themselves, as implemented in `_common.mojo`."""
    a = u.abs()
    if interpolation == "linear":
        return torch.clamp(1 - a, min=0)
    inner = 1.5 * a**3 - 2.5 * a**2 + 1  # Catmull-Rom, Keys a = -1/2
    outer = -0.5 * a**3 + 2.5 * a**2 - 4 * a + 2
    return torch.where(a < 1, inner, torch.where(a < 2, outer, torch.zeros_like(a)))


def _magnified_projection(d: int, centre, matrix: torch.Tensor) -> torch.Tensor:
    """Exact projection along z of ``gaussian_blob(d, 2.0)`` moved to ``centre``
    (zyx), read at ``A r``: an image magnified by ``A`` (yx), as
    ``transform_matrix`` makes it."""
    axis = torch.arange(d, dtype=torch.float32) - d // 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    r = torch.stack([yy, xx], dim=-1) @ matrix.T
    sigma = 2.0
    profile = (r[..., 0] - centre[1]) ** 2 + (r[..., 1] - centre[2]) ** 2
    return (2 * torch.pi) ** 0.5 * sigma * torch.exp(-profile / (2 * sigma**2))


def _offset_blob(d: int, centre, sigma: float = 2.0) -> torch.Tensor:
    axis = torch.arange(d, dtype=torch.float32) - d // 2
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
    r2 = (zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2
    return torch.exp(-r2 / (2 * sigma**2))


MAGNIFICATIONS = {
    "stretch": torch.tensor([[1.1, 0.0], [0.0, 0.95]]),
    "shear": torch.tensor([[1.04, 0.03], [-0.02, 0.97]]),
}


def _blob_2d(
    sidelength: int, sigma: float = 4.0, centre: tuple[float, float] = (0.0, 0.0)
) -> torch.Tensor:
    """Isotropic 2D Gaussian on pixel ``sidelength // 2``, or ``centre`` (yx) off it."""
    axis = torch.arange(sidelength, dtype=torch.float32) - sidelength // 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.exp(-((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) / (2 * sigma**2))


def _angles(n: int, seed: int = 7) -> torch.Tensor:
    return 2 * torch.pi * torch.rand(n, generator=torch.Generator().manual_seed(seed))


def _directions_2d(n: int, seed: int = 7) -> torch.Tensor:
    """Random xy unit vectors."""
    angles = _angles(n, seed)
    return torch.stack([angles.cos(), angles.sin()], dim=-1)


def _blob_on_background(sidelength, background, sigma=3.0):
    """An off-centre Gaussian blob on a constant background."""
    axis = torch.arange(sidelength, dtype=torch.float32) - sidelength // 2
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
    r2 = (zz - 2.0) ** 2 + (yy + 3.0) ** 2 + (xx - 1.0) ** 2
    return torch.exp(-r2 / (2 * sigma**2)) + background


@pytest.fixture(autouse=True)
def _seeded():
    """Fixed random rotations (numpy's global generator) and volumes (torch's)."""
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_kernel_transform_is_the_fourier_transform_of_the_kernel(interpolation):
    """`_kernel_transform` must be the continuous FT of the interpolation kernel.

    Checked against direct numerical quadrature -- this is what makes the cubic
    correction trustworthy, since it is not the familiar `sinc**2`.
    """
    u = torch.linspace(-2, 2, 400_001, dtype=torch.float64)
    k = _interpolation_kernel(u, interpolation)

    # an interpolating kernel integrates to 1, so K(0) == 1
    assert torch.trapezoid(k, u).item() == pytest.approx(1.0, abs=1e-6)

    for frequency in (0.0, 0.1, 0.25, 0.4, 0.5):
        quadrature = torch.trapezoid(k * torch.cos(2 * torch.pi * frequency * u), u)
        closed_form = _kernel_transform(
            torch.tensor(frequency, dtype=torch.float64), interpolation
        )
        assert closed_form.item() == pytest.approx(quadrature.item(), abs=1e-6)


def test_gridding_correction_is_separable_and_unit_at_the_origin():
    """The correction is the outer product of the per-axis 1D transforms."""
    d = 16
    correction = gridding_correction(d, "cubic")
    assert correction.shape == (d, d, d)
    assert correction[d // 2, d // 2, d // 2].item() == pytest.approx(1.0)

    frequency = torch.fft.fftshift(torch.fft.fftfreq(d))
    k = _kernel_transform(frequency, "cubic")
    assert torch.allclose(
        correction, k[:, None, None] * k[None, :, None] * k[None, None, :]
    )


def test_gridding_correction_rejects_unknown_interpolation():
    with pytest.raises(ValueError, match="interpolation"):
        gridding_correction(8, "nope")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("d", [64, 63])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_projection_matches_analytic_projection(backend, interpolation, d):
    """Projections of an isotropic blob match its exact analytic projection.

    An odd box too: the blob sits on voxel ``d // 2`` either way.
    """
    volume = gaussian_blob(d)
    truth = volume.sum(dim=0)
    scale = truth.abs().max()

    images = backend.project_3d_to_2d(
        volume, _rotations(8), interpolation=interpolation
    )
    assert images.shape == (8, d, d)
    assert not images.is_complex()

    error = (images - truth[None]).pow(2).mean().sqrt() / scale
    assert error < 1e-3


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_projection_beats_linear(backend):
    """The correction follows the interpolation, so cubic stays the better one.

    Applying `sinc**2` (the linear kernel's transform) to a cubic projection
    would leave it *worse* than linear, so this pins the correction to the
    kernel actually used.
    """
    volume = gaussian_blob(64)
    truth = volume.sum(dim=0)[None]
    rotations = _rotations(8)

    errors = {
        interpolation: (
            backend.project_3d_to_2d(volume, rotations, interpolation=interpolation)
            - truth
        )
        .pow(2)
        .mean()
        .sqrt()
        for interpolation in ("linear", "cubic")
    }
    assert 5 * errors["cubic"] < errors["linear"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("d", [48, 47])
def test_project_backproject_round_trip(backend, d):
    """Reconstructing from dense views recovers the volume."""
    volume = gaussian_blob(d, sigma=3.0)
    rotations = _rotations(300, seed=1)

    images = backend.project_3d_to_2d(volume, rotations)
    reconstruction = backend.backproject_2d_to_3d(images, rotations)
    assert reconstruction.shape == (d, d, d)
    assert not reconstruction.is_complex()

    # a weighted backprojection recovers the volume up to a global scale
    reconstruction = reconstruction / reconstruction.max() * volume.max()
    error = (reconstruction - volume).pow(2).mean().sqrt() / volume.max()
    assert error < 1e-3


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("d", [64, 63])
@pytest.mark.parametrize("magnification", MAGNIFICATIONS)
@pytest.mark.parametrize(
    ("interpolation", "tolerance"), [("linear", 3e-4), ("cubic", 3e-5)]
)
def test_magnified_projection_matches_analytic_projection(
    backend, interpolation, tolerance, magnification, d
):
    """With ``transform_matrix`` A the image at r is the projection at A r."""
    centre = (2.0, -3.0, 1.0)
    matrix = MAGNIFICATIONS[magnification]
    images = backend.project_3d_to_2d(
        _offset_blob(d, centre),
        torch.eye(3),
        transform_matrix=matrix,
        interpolation=interpolation,
    )
    truth = _magnified_projection(d, centre, matrix)
    error = (images[0] - truth).pow(2).mean().sqrt() / truth.abs().max()
    assert error < tolerance


@pytest.mark.parametrize("backend", BACKENDS)
def test_identity_magnification_changes_nothing(backend):
    volume = gaussian_blob(32, sigma=3.0)
    rotations = _rotations(4)
    plain = backend.project_3d_to_2d(volume, rotations)
    identity = backend.project_3d_to_2d(
        volume, rotations, transform_matrix=torch.eye(2)
    )
    assert torch.equal(plain, identity)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("magnification", MAGNIFICATIONS)
def test_magnified_round_trip(backend, magnification):
    """Backprojecting magnified images with the same matrix recovers the volume,
    scale included: the backprojection undoes the images' 1 / |det A|."""
    d = 48
    volume = _offset_blob(d, (2.0, -3.0, 1.0), sigma=3.0)
    rotations = _rotations(300, seed=1)
    matrix = MAGNIFICATIONS[magnification]

    images = backend.project_3d_to_2d(volume, rotations, transform_matrix=matrix)
    reconstruction = backend.backproject_2d_to_3d(
        images, rotations, transform_matrix=matrix
    )
    plain = backend.backproject_2d_to_3d(
        backend.project_3d_to_2d(volume, rotations), rotations
    )
    assert torch.allclose(reconstruction, plain, atol=1e-3 * volume.max())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scale", [1.25, 0.8])
def test_sparse_magnified_round_trip(backend, scale):
    """With few poses the round trip still matches the unmagnified one.

    Many voxels are then clamped, so this checks the weights stay the unmagnified
    sampling density: a magnification scales a slice's sample density by
    ``|det A|`` and the insertion's ``1 / |det A|`` per sample cancels it.
    """
    d = 48
    volume = _offset_blob(d, (2.0, -3.0, 1.0), sigma=3.0)
    rotations = _rotations(20, seed=1)
    matrix = scale * torch.eye(2)

    images = backend.project_3d_to_2d(volume, rotations, transform_matrix=matrix)
    reconstruction = backend.backproject_2d_to_3d(
        images, rotations, transform_matrix=matrix
    )
    plain = backend.backproject_2d_to_3d(
        backend.project_3d_to_2d(volume, rotations), rotations
    )
    error = (reconstruction - plain).norm() / plain.norm()
    assert error < 0.04


@pytest.mark.parametrize("backend", BACKENDS)
def test_rank_forms_agree(backend):
    """The multichannel forms reproduce the single-volume ones, volume by volume."""
    d, bv, bp = 32, 3, 5
    volumes = torch.stack([gaussian_blob(d, sigma=2.0 + i) for i in range(bv)])
    rotations = _rotations(bp)

    stacked = backend.project_3d_to_2d_multichannel(volumes, rotations)
    assert stacked.shape == (bp, bv, d, d)  # pose-major
    for i in range(bv):
        single = backend.project_3d_to_2d(volumes[i], rotations)
        assert torch.allclose(stacked[:, i], single, atol=1e-4)

    volumes_out = backend.backproject_2d_to_3d_multichannel(stacked, rotations)
    assert volumes_out.shape == (bv, d, d, d)
    for i in range(bv):
        single = backend.backproject_2d_to_3d(stacked[:, i], rotations)
        assert torch.allclose(volumes_out[i], single, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("d", [64, 63])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_line_projection_matches_analytic_projection(backend, interpolation, d):
    """Lines of an isotropic 2D blob match its exact projection, in any direction."""
    image = _blob_2d(d)
    truth = image.sum(dim=0)

    lines = backend.project_2d_to_1d(
        image, _directions_2d(8), interpolation=interpolation
    )
    assert lines.shape == (8, d)
    assert not lines.is_complex()

    error = (lines - truth[None]).pow(2).mean().sqrt() / truth.abs().max()
    assert error < 1e-3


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
    lines = backend.project_2d_to_1d(image, rotations[..., 0, :])
    assert torch.allclose(lines, classic, atol=1e-5 * classic.abs().max())


@pytest.mark.parametrize("backend", BACKENDS)
def test_line_projection_shift_translates_the_image(backend):
    """``shifts_2d`` (xy) moves the image by that much before it is projected."""
    d, n = 64, 6
    image = _blob_2d(d, sigma=3.0)
    directions = _directions_2d(n)
    shifts = torch.tensor([3.0, -2.0]).expand(n, 2)

    shifted = backend.project_2d_to_1d(
        image, directions, shifts_2d=shifts, interpolation="cubic"
    )
    moved = torch.roll(image, shifts=(-2, 3), dims=(-2, -1))  # (y, x)
    expected = backend.project_2d_to_1d(moved, directions, interpolation="cubic")
    assert torch.allclose(shifted, expected, atol=1e-3 * expected.abs().max())


@pytest.mark.parametrize("backend", BACKENDS)
def test_line_projection_rank_forms_agree(backend):
    """The multichannel form reproduces the single-image one, image by image."""
    d, bv, bp = 32, 3, 5
    images = torch.stack([_blob_2d(d, sigma=2.0 + i) for i in range(bv)])
    directions = _directions_2d(bp)

    stacked = backend.project_2d_to_1d_multichannel(images, directions)
    assert stacked.shape == (bp, bv, d)  # pose-major
    for i in range(bv):
        single = backend.project_2d_to_1d(images[i], directions)
        assert torch.allclose(stacked[:, i], single, atol=1e-4)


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
        reference.project_2d_to_1d(image, rotations[..., 0, :]),
        classic_project_2d_to_1d(image, rotations),
        rtol=1e-5,
    )

    centred = torch.exp(-(yy**2 + xx**2) / 32.0)
    lines = reference.project_2d_to_1d(centred, rotations[..., 0, :])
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
        return classic_project_3d_to_2d(volume, rotations)

    assert_close(projection(**inputs), classic(**inputs), rtol=1e-5)
    actual = gradients_of(projection, inputs, {})["volume"]
    expected = gradients_of(classic, inputs, {})["volume"]
    assert_close(actual, expected, rtol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_default_projection_cuts_the_corners(backend):
    """The default cutoff, 0.5, leaves the images' DFT corners at zero; ``None``
    keeps them."""
    d = 16
    volume = torch.randn((d,) * 3, generator=torch.Generator().manual_seed(5))
    rotations = random_rotations(N_POSES, seed=4)
    ky = torch.fft.fftfreq(d)[:, None]
    kx = torch.fft.rfftfreq(d)[None, :]
    corners = ky**2 + kx**2 > 0.25

    def corner_spectrum(**kwargs):
        images = backend.project_3d_to_2d(volume, rotations, pad_factor=1.0, **kwargs)
        return torch.fft.rfftn(torch.fft.ifftshift(images, dim=(-2, -1)))[..., corners]

    scale = torch.fft.rfftn(volume).abs().max()
    assert corner_spectrum().abs().max() < 1e-4 * scale
    assert corner_spectrum(fftfreq_max=None).abs().max() > 1e-2 * scale


@pytest.mark.parametrize("backend", BACKENDS)
def test_multichannel_projection_takes_each_channel_edge_mean(backend):
    """Each channel's own background is subtracted and added back."""
    d = 24
    volumes = torch.stack(
        [_blob_on_background(d, background) for background in (0.0, 0.3, -0.2)]
    )
    rotations = random_rotations(N_POSES, seed=4)
    stacked = backend.project_3d_to_2d_multichannel(volumes, rotations)
    for i, volume in enumerate(volumes):
        assert_close(
            stacked[:, i], backend.project_3d_to_2d(volume, rotations), rtol=1e-5
        )

    images = volumes[:, 0]
    directions = random_directions(N_POSES, 2, seed=4)
    lines = backend.project_2d_to_1d_multichannel(images, directions)
    for i, image in enumerate(images):
        assert_close(
            lines[:, i], backend.project_2d_to_1d(image, directions), rtol=1e-5
        )


@pytest.mark.parametrize("sidelength", [3, 5, 8, 9, 16, 17])
@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_projects_to_its_path_length(backend, sidelength):
    """A constant volume is all edge mean: every pixel is ``c * d``, at any pose,
    magnified or not, also in boxes too small for the classic 4-voxel shell."""
    c = 0.7
    rotations = random_rotations(N_POSES, seed=4)
    volume = torch.full((sidelength,) * 3, c)
    expected = torch.full((N_POSES, sidelength, sidelength), c * sidelength)
    assert_close(backend.project_3d_to_2d(volume, rotations), expected, rtol=1e-6)
    assert_close(
        backend.project_3d_to_2d(volume, rotations, transform_matrix=MAGNIFICATION),
        expected,
        rtol=1e-6,
    )

    image = torch.full((sidelength,) * 2, c)
    directions = random_directions(N_POSES, 2, seed=4)
    assert_close(
        backend.project_2d_to_1d(image, directions),
        torch.full((N_POSES, sidelength), c * sidelength),
        rtol=1e-6,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_project_3d_to_2d_rotation_center(backend, device):
    # rotation center should be at position of DC in DFT
    volume = torch.zeros((32, 32, 32), device=device)
    volume[16, 16, 16] = 1

    # make projections
    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=100),
        device=device,
    )
    projections = backend.project_3d_to_2d(
        volume=volume,
        rotation_matrices=rotation_matrices,
    )

    assert device in str(projections.device)
    # check max is always at (16, 16), implying point (16, 16) never moves
    for image in projections:
        max_idx = torch.argmax(image)
        i, j = divmod(max_idx.item(), 32)
        assert (i, j) == (16, 16)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_project_2d_to_1d_rotation_center(backend, device):
    # rotation center should be at position of DC in DFT
    image = torch.zeros((32, 32), device=device)
    image[16, 16] = 1

    # make projections, along random directions
    directions = torch.tensor(
        special_ortho_group.rvs(dim=2, size=100)[:, 0],
        dtype=torch.float32,
        device=device,
    )
    projections = backend.project_2d_to_1d(image=image, directions=directions)

    assert device in str(projections.device)
    # check max is always at (16), implying point (16) never moves
    for image in projections:
        i = torch.argmax(image)
        assert i == 16


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_project_3d_to_2d_rotation_center_odd_size(backend, device):
    # same as test_project_3d_to_2d_rotation_center but with an odd box size,
    # to check that the real-space fftshift/ifftshift pair used around the
    # forward/inverse rfft correctly centers the volume for odd sizes too
    # (fftshift and ifftshift are only interchangeable for even sizes)
    volume = torch.zeros((31, 31, 31), device=device)
    volume[15, 15, 15] = 1

    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=100),
        device=device,
    )
    projections = backend.project_3d_to_2d(
        volume=volume,
        rotation_matrices=rotation_matrices,
        pad_factor=1.0,
    )

    assert device in str(projections.device)
    # check max is always at (15, 15), implying point (15, 15) never moves
    for image in projections:
        max_idx = torch.argmax(image)
        i, j = divmod(max_idx.item(), 31)
        assert (i, j) == (15, 15)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_project_2d_to_1d_rotation_center_odd_size(backend, device):
    # same as test_project_2d_to_1d_rotation_center but with an odd box size
    image = torch.zeros((31, 31), device=device)
    image[15, 15] = 1

    directions = torch.tensor(
        special_ortho_group.rvs(dim=2, size=100)[:, 0],
        dtype=torch.float32,
        device=device,
    )
    projections = backend.project_2d_to_1d(
        image=image, directions=directions, pad_factor=1.0
    )

    assert device in str(projections.device)
    # check max is always at (15), implying point (15) never moves
    for image in projections:
        i = torch.argmax(image)
        assert i == 15


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_3d_2d_projection_backprojection_cycle(backend, cube, device):
    # make projections
    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=1500),
        device=device,
    )
    # every frequency: the default cutoff (0.5 cycles/pixel) leaves out the
    # corners, which the Nyquist shell of the FSC below reaches into
    projections = backend.project_3d_to_2d(
        volume=cube.to(device),
        rotation_matrices=rotation_matrices,
        fftfreq_max=None,
    )

    # reconstruct
    volume = backend.backproject_2d_to_3d(
        images=projections,
        rotation_matrices=rotation_matrices,
        fftfreq_max=None,
    )

    assert device in str(projections.device)
    assert device in str(volume.device)

    # calculate FSC between the ground truth volume and the reconstruction
    # move to cpu as a workaround for FSC not running on GPU
    _fsc = fsc(cube.to("cpu"), volume.float().to("cpu"))
    assert torch.all(_fsc[-10:] > 0.98)  # few low res shells at 0.98...


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_3d_2d_projection_backprojection_cycle_odd_size(backend, device):
    # same as test_3d_2d_projection_backprojection_cycle but with an odd box
    # size, exercising the real-space fftshift/ifftshift pair in both
    # project_3d_to_2d and backproject_2d_to_3d for odd sizes
    cube = torch.zeros((31, 31, 31))
    cube[7:23, 7:23, 7:23] = 1
    cube[15, 15, 15] = 31

    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=1500),
        device=device,
    )
    projections = backend.project_3d_to_2d(
        volume=cube.to(device),
        rotation_matrices=rotation_matrices,
    )

    # reconstruct
    volume = backend.backproject_2d_to_3d(
        images=projections,
        rotation_matrices=rotation_matrices,
    )

    assert device in str(projections.device)
    assert device in str(volume.device)

    # calculate FSC between the ground truth volume and the reconstruction
    _fsc = fsc(cube.to("cpu"), volume.float().to("cpu"))
    assert torch.all(_fsc[-10:] > 0.98)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("device", DEVICES)
def test_projection_backprojection_cycle_with_ewald(backend, device):
    """Test projection-backprojection cycle with Ewald curvature."""
    volume = torch.randn((24, 24, 24), device=device)
    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=100),
        device=device,
    )

    # Project with Ewald curvature, every frequency (the FSC's Nyquist shell
    # reaches past the default cutoff)
    projections = backend.project_3d_to_2d(
        volume=volume,
        rotation_matrices=rotation_matrices,
        fftfreq_max=None,
        apply_ewald_curvature=True,
        ewald_voltage_kv=300.0,
        ewald_px_size=1.0,
    )

    # Backproject with Ewald curvature (must match!)
    reconstruction = backend.backproject_2d_to_3d(
        images=projections,
        rotation_matrices=rotation_matrices,
        fftfreq_max=None,
        apply_ewald_curvature=True,
        ewald_voltage_kv=300.0,
        ewald_px_size=1.0,
    )

    assert device in str(projections.device)
    assert device in str(reconstruction.device)
    assert reconstruction.shape == volume.shape

    # Calculate FSC between original and reconstruction
    # Move to cpu as a workaround for FSC not running on GPU
    _fsc = fsc(volume.to("cpu"), reconstruction.float().to("cpu"))
    # With Ewald curvature, reconstruction quality may be different
    # but should still be reasonable (lower threshold than flat case)
    assert torch.all(_fsc[-10:] > 0.85)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", DEVICES)
def test_dtypes_slice_insertion(backend, dtype, device):
    images = torch.rand((10, 28, 28), dtype=dtype, device=device)
    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=10),
        dtype=dtype,
        device=device,
    )
    result = backend.backproject_2d_to_3d(images, rotation_matrices)
    assert result.dtype == dtype
    assert device in str(result.device)
