"""Pin the direction of rotation of every layer against a real-space ground truth.

Real-space functions take an *active* rotation: the projection with ``R`` is of the
volume rotated by ``R``. Fourier-space functions take the *passive* rotation (image
frame -> volume frame), so the slice extracted with ``R`` is of the volume rotated
by ``R.T``. See teamtomo/teamtomo#145.

Round-trip tests pass under either convention, so these compare against
``scipy.ndimage.affine_transform`` on an asymmetric volume instead. Projecting with
the wrong convention gives a correlation of ~0.6 here, the right one ~1.0.
"""

import numpy as np
import pytest
import torch
from _ops import BACKENDS
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation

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


def _rotate(array: np.ndarray, rotation_matrix: np.ndarray) -> np.ndarray:
    """Actively rotate an image/volume about its center (DC position in the DFT).

    `rotation_matrix` acts on (z)yx column vectors, ordered like the array's axes;
    `affine_transform` pulls samples, hence the transpose.
    """
    matrix = rotation_matrix.T
    center = np.full(array.ndim, CENTER)
    return affine_transform(array, matrix, offset=center - matrix @ center, order=1)


def _cc(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def _tensor(array: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.ascontiguousarray(array), dtype=torch.float32)


def _xyz_to_zyx(rotation_matrices: np.ndarray) -> np.ndarray:
    """scipy builds xyz matrices; the same rotations acting on zyx vectors."""
    return np.ascontiguousarray(rotation_matrices[..., ::-1, ::-1])


@pytest.fixture
def volume() -> np.ndarray:
    return _gaussian_blobs(ndim=3, n_blobs=12)


@pytest.fixture
def rotations() -> np.ndarray:
    """Random zyx rotation matrices."""
    return _xyz_to_zyx(Rotation.random(8, random_state=1).as_matrix())


@pytest.mark.parametrize("backend", BACKENDS)
def test_project_3d_to_2d_rotates_volume_actively(backend, volume, rotations):
    projections = backend.project_3d_to_2d(_tensor(volume), _tensor(rotations))
    for projection, rotation in zip(projections, rotations, strict=True):
        assert _cc(projection, _rotate(volume, rotation).sum(axis=0)) > 0.99


@pytest.mark.parametrize("backend", BACKENDS)
def test_project_3d_to_2d_multichannel_rotates_volume_actively(
    backend, volume, rotations
):
    channels = np.stack([volume, volume[::-1]])
    projections = backend.project_3d_to_2d_multichannel(
        _tensor(channels), _tensor(rotations)
    )
    for projection, rotation in zip(projections, rotations, strict=True):
        for channel, channel_volume in zip(projection, channels, strict=True):
            expected = _rotate(channel_volume, rotation).sum(axis=0)
            assert _cc(channel, expected) > 0.99


@pytest.mark.parametrize("backend", BACKENDS)
def test_project_2d_to_1d_rotates_image_actively(backend):
    image = _gaussian_blobs(ndim=2, n_blobs=8)
    angles = (25, 70, 130, 200)
    rotations = _xyz_to_zyx(
        np.stack(
            [
                Rotation.from_euler("z", a, degrees=True).as_matrix()[:2, :2]
                for a in angles
            ]
        )
    )  # yx
    # the line runs along the x row (the last) of the active yx rotation
    lines = backend.project_2d_to_1d(_tensor(image), _tensor(rotations[:, 1]))
    for line, rotation in zip(lines, rotations, strict=True):
        assert _cc(line, _rotate(image, rotation).sum(axis=0)) > 0.99


@pytest.mark.parametrize("multichannel", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_backproject_2d_to_3d_takes_the_rotation_of_the_volume(
    backend, volume, multichannel
):
    # images of the volume actively rotated by each matrix, made in real space
    rotations = _xyz_to_zyx(Rotation.random(50, random_state=2).as_matrix())
    images = _tensor(np.stack([_rotate(volume, r).sum(axis=0) for r in rotations]))
    if multichannel:
        reconstruction = backend.backproject_2d_to_3d_multichannel(
            images[:, None], _tensor(rotations)
        )[0]
    else:
        reconstruction = backend.backproject_2d_to_3d(images, _tensor(rotations))
    assert _cc(reconstruction, volume) > 0.98


@pytest.mark.parametrize("backend", BACKENDS)
def test_extract_central_slices_rfft_3d_takes_the_passive_rotation(
    backend, volume, rotations
):
    # rfft with DC at the origin: the volume's centre voxel to the array origin
    dft = torch.fft.rfftn(torch.fft.ifftshift(_tensor(volume)), dim=(-3, -2, -1))
    slices = backend.extract_central_slices_rfft_3d(dft, _tensor(rotations))
    images = torch.fft.irfftn(slices, dim=(-2, -1), s=(SIDELENGTH, SIDELENGTH))
    images = torch.fft.fftshift(images, dim=(-2, -1))
    for image, rotation in zip(images, rotations, strict=True):
        assert _cc(image, _rotate(volume, rotation.T).sum(axis=0)) > 0.98


@pytest.mark.parametrize("backend", BACKENDS)
def test_matrices_and_shifts_are_zyx(backend):
    """Matrices and shifts are ordered like the array axes; there is no option.

    ``Rz(90)`` in zyx sends +x to +y. Neither the matrix nor the shifts are
    symmetric under reversing their order, so an xyz reading would move the
    blob somewhere else.
    """
    volume = torch.zeros((SIDELENGTH,) * 3)
    volume[CENTER, CENTER, CENTER + 5] = 1  # (z, y, x): a voxel at +x
    rz90 = torch.tensor([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])  # zyx, x -> y
    assert torch.allclose(rz90 @ torch.tensor([0.0, 0, 1]), torch.tensor([0.0, 1, 0]))
    image = backend.project_3d_to_2d(
        volume,
        rz90[None],
        shifts_3d=torch.tensor([[0.0, 0.0, 2.0]]),  # x += 2 before rotating
        shifts_2d=torch.tensor([[0.0, 3.0]]),  # x += 3 after
        fftfreq_max=None,
    )[0]
    peak = divmod(int(image.argmax()), SIDELENGTH)
    # x = +5 (+2) -> y = +7 by Rz(90), then x += 3
    assert peak == (CENTER + 7, CENTER + 3)
    for flag in ("zyx_matrices", "zyx_shifts", "yx_shifts"):
        with pytest.raises(TypeError):
            backend.project_3d_to_2d(volume, rz90[None], **{flag: True})
