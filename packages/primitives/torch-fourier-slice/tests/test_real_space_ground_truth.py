"""Compare projections and reconstructions against a real-space ground truth.

Round trips and the position of a point's peak still pass when the DFT is sampled
half a voxel off, so these compare against ``scipy.ndimage.affine_transform`` of an
asymmetric volume about voxel ``n // 2`` instead. Both even and odd box sizes are
checked: odd sizes put DC at ``n // 2 = (n - 1) / 2`` in a fftshifted DFT, which the
even case can't distinguish from ``n / 2``.
"""

import functools

import numpy as np
import pytest
import torch
from _ops import BACKENDS
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation

SIDELENGTHS = [32, 33]


def _gaussian_blobs(
    sidelength: int, ndim: int, n_blobs: int, seed: int = 0
) -> np.ndarray:
    """Randomly placed Gaussian blobs, an image or volume with no symmetry."""
    rng = np.random.default_rng(seed)
    center = sidelength // 2
    grid = np.meshgrid(*[np.arange(sidelength) - center] * ndim, indexing="ij")
    out = np.zeros((sidelength,) * ndim, dtype=np.float32)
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
    center = np.full(array.ndim, array.shape[0] // 2)
    return affine_transform(array, matrix, offset=center - matrix @ center, order=1)


def _project(array: np.ndarray, rotation_matrix: np.ndarray) -> np.ndarray:
    """Real-space projection along z (or y) with the rotation the package takes.

    The real-space projection functions take the active rotation of the volume, so the
    projection with `R` is of the volume rotated by `R`.
    """
    return _rotate(array, rotation_matrix).sum(axis=0)


def _cc(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def _zyx(matrices: np.ndarray) -> np.ndarray:
    """scipy's xyz (xy) matrices as the same rotations of zyx (yx) vectors."""
    return np.ascontiguousarray(matrices[..., ::-1, ::-1])


def _tensor(array: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.ascontiguousarray(array), dtype=torch.float32)


def _rotations_3d() -> np.ndarray:
    """The identity, which needs no interpolation in real space, and some others."""
    random = _zyx(Rotation.random(4, random_state=1).as_matrix())
    return np.concatenate([np.eye(3)[None], random])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("pad_factor, min_cc", [(2.0, 0.998), (1.0, 0.99)])
@pytest.mark.parametrize("sidelength", SIDELENGTHS)
def test_project_3d_to_2d_matches_real_space(backend, sidelength, pad_factor, min_cc):
    volume = _gaussian_blobs(sidelength, ndim=3, n_blobs=12)
    rotations = _rotations_3d()
    projections = backend.project_3d_to_2d(
        _tensor(volume), _tensor(rotations), pad_factor=pad_factor
    )
    for projection, rotation in zip(projections, rotations, strict=True):
        assert _cc(projection, _project(volume, rotation)) > min_cc


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sidelength", SIDELENGTHS)
def test_project_3d_to_2d_multichannel_matches_real_space(backend, sidelength):
    volume = _gaussian_blobs(sidelength, ndim=3, n_blobs=12)
    channels = np.stack([volume, volume[::-1]])
    rotations = _rotations_3d()
    projections = backend.project_3d_to_2d_multichannel(
        _tensor(channels), _tensor(rotations)
    )
    for projection, rotation in zip(projections, rotations, strict=True):
        for channel, channel_volume in zip(projection, channels, strict=True):
            assert _cc(channel, _project(channel_volume, rotation)) > 0.998


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sidelength", SIDELENGTHS)
def test_project_3d_to_2d_transform_matrix_matches_real_space(backend, sidelength):
    volume = _gaussian_blobs(sidelength, ndim=3, n_blobs=12)
    transform_matrix = np.array([[1.1, 0.0], [0.0, 0.95]])
    projection = backend.project_3d_to_2d(
        _tensor(volume), torch.eye(3), transform_matrix=_tensor(transform_matrix)
    )
    center = np.full(2, sidelength // 2)
    expected = affine_transform(
        volume.sum(axis=0),
        transform_matrix,
        offset=center - transform_matrix @ center,
        order=1,
    )
    assert _cc(projection, expected) > 0.998


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("pad_factor, min_cc", [(2.0, 0.998), (1.0, 0.99)])
@pytest.mark.parametrize("sidelength", SIDELENGTHS)
def test_project_2d_to_1d_matches_real_space(backend, sidelength, pad_factor, min_cc):
    image = _gaussian_blobs(sidelength, ndim=2, n_blobs=8)
    angles = (0, 25, 70, 130, 200, 290)
    rotations = _zyx(
        np.stack(
            [
                Rotation.from_euler("z", a, degrees=True).as_matrix()[:2, :2]
                for a in angles
            ]
        )
    )
    # the line runs along the x row (the last) of the active yx rotation
    directions = _tensor(rotations[:, 1])
    lines = backend.project_2d_to_1d(_tensor(image), directions, pad_factor=pad_factor)
    for line, rotation in zip(lines, rotations, strict=True):
        assert _cc(line, _project(image, rotation)) > min_cc


@functools.cache
def _volume_and_its_images(sidelength: int) -> tuple[np.ndarray, ...]:
    """A volume, 200 rotations and its images made in real space; don't modify them."""
    volume = _gaussian_blobs(sidelength, ndim=3, n_blobs=12)
    rotations = _zyx(Rotation.random(200, random_state=2).as_matrix())
    return volume, rotations, np.stack([_project(volume, r) for r in rotations])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("pad_factor, min_cc", [(2.0, 0.995), (1.0, 0.97)])
@pytest.mark.parametrize("multichannel", [False, True])
@pytest.mark.parametrize("sidelength", SIDELENGTHS)
def test_backproject_2d_to_3d_matches_real_space(
    backend, sidelength, multichannel, pad_factor, min_cc
):
    volume, rotations, images = _volume_and_its_images(sidelength)
    images = _tensor(images)
    if multichannel:
        images = torch.stack([images, images], dim=-3)
        reconstruction = backend.backproject_2d_to_3d_multichannel(
            images, _tensor(rotations), pad_factor=pad_factor
        )[1]
    else:
        reconstruction = backend.backproject_2d_to_3d(
            images, _tensor(rotations), pad_factor=pad_factor
        )
    assert _cc(reconstruction, volume) > min_cc


def _float32_rotation(axis: str, degrees: float) -> np.ndarray:
    """zyx rotation about x, y or z with its trig done in float32, as in torch.

    In float32, cos(90°) is -4.4e-8 rather than 0, so points of the x = 0 plane
    can land just below it.
    """
    theta = torch.deg2rad(torch.tensor(degrees, dtype=torch.float32))
    c, s = torch.cos(theta).item(), torch.sin(theta).item()
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    matrix = np.eye(3, dtype=np.float32)
    matrix[i, i], matrix[i, j], matrix[j, i], matrix[j, j] = c, -s, s, c
    return _zyx(matrix)


RIGHT_ANGLE_ROTATIONS = [
    *[[(axis, degrees)] for axis in "xyz" for degrees in (90, -90, 180, 270)],
    [("x", 90), ("y", 90)],
    [("y", 90), ("z", 90)],
]


def _rotation_id(rotations: list[tuple[str, float]]) -> str:
    return "@".join(f"R{axis}({degrees})" for axis, degrees in rotations)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("multichannel", [False, True])
@pytest.mark.parametrize("rotations", RIGHT_ANGLE_ROTATIONS, ids=_rotation_id)
def test_project_3d_to_2d_float32_right_angles_match_real_space(
    backend, rotations, multichannel
):
    # e.g. a view along x leaves every point of the slice ~1e-8 below the x=0 plane
    # of the rfft, too close to flip into the non-redundant half, and samples taken
    # outside the array are zero
    rotation = np.eye(3, dtype=np.float32)
    for axis, degrees in rotations:
        rotation = rotation @ _float32_rotation(axis, degrees)
    volume = _gaussian_blobs(32, ndim=3, n_blobs=12)
    if multichannel:
        channels = np.stack([volume, volume[::-1]])
        projection = backend.project_3d_to_2d_multichannel(
            _tensor(channels), _tensor(rotation[None])
        )[0, 0]
    else:
        projection = backend.project_3d_to_2d(_tensor(volume), _tensor(rotation[None]))[
            0
        ]
    assert _cc(projection, _project(volume, rotation.astype(np.float64))) > 0.998


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("float32_trig", [False, True])
@pytest.mark.parametrize("sidelength", [40, 41])
def test_project_3d_to_2d_right_angle_about_y_separates_blobs(
    backend, sidelength, float32_trig
):
    # two blobs on the z axis, 6 voxels either side of the center, end up 12 voxels
    # apart along x after a 90° rotation about y
    center = sidelength // 2
    grid = np.meshgrid(*[np.arange(sidelength) - center] * 3, indexing="ij")
    volume = sum(
        np.exp(-((grid[0] - z) ** 2 + grid[1] ** 2 + grid[2] ** 2) / (2 * 1.5**2))
        for z in (-6, 6)
    ).astype(np.float32)
    if float32_trig:
        rotation = _float32_rotation("y", 90)
    else:
        rotation = _zyx(Rotation.from_euler("y", 90, degrees=True).as_matrix())

    projection = backend.project_3d_to_2d(_tensor(volume), _tensor(rotation[None]))[
        0
    ].numpy()

    profile = projection.sum(axis=0)
    x = np.arange(sidelength) - center
    left, right = x < 0, x > 0
    centroids = [
        (x[side] * profile[side]).sum() / profile[side].sum() for side in (left, right)
    ]
    assert abs(centroids[1] - centroids[0] - 12) < 0.1
    # and the blobs stay centred in y
    assert np.argmax(projection.sum(axis=1)) == center


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sidelength", SIDELENGTHS)
def test_project_2d_to_1d_fftfreq_max_is_low_pass(backend, sidelength):
    fftfreq_max = 0.25
    image = _gaussian_blobs(sidelength, ndim=2, n_blobs=8)
    angles = (0, 25, 70, 130, 200, 290)
    rotations = _tensor(
        _zyx(
            np.stack(
                [
                    Rotation.from_euler("z", a, degrees=True).as_matrix()[:2, :2]
                    for a in angles
                ]
            )
        )
    )

    # the line runs along the x row (the last) of the active yx rotation
    directions = rotations[:, 1]

    # without padding, the projection limited to fftfreq_max is the full projection
    # with every frequency above fftfreq_max removed
    lines = backend.project_2d_to_1d(_tensor(image), directions, pad_factor=1.0)
    lines_rfft = torch.fft.rfft(torch.fft.ifftshift(lines, dim=-1), dim=-1)
    lines_rfft[..., torch.fft.rfftfreq(sidelength) > fftfreq_max] = 0
    expected = torch.fft.fftshift(torch.fft.irfft(lines_rfft, n=sidelength), dim=-1)

    low_passed = backend.project_2d_to_1d(
        _tensor(image), directions, pad_factor=1.0, fftfreq_max=fftfreq_max
    )
    torch.testing.assert_close(low_passed, expected, rtol=1e-4, atol=1e-4)

    # with padding (the default) it runs and is close to the real-space projection
    low_passed = backend.project_2d_to_1d(
        _tensor(image), directions, fftfreq_max=fftfreq_max
    )
    for line, rotation in zip(low_passed, rotations, strict=True):
        assert _cc(line, _project(image, rotation.numpy())) > 0.99
