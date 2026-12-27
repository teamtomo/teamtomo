import itertools

import torch
from torch_grid_utils.coordinate_grid import coordinate_grid
from torch_grid_utils.fftfreq_grid import dft_center

from torch_find_peaks.gaussians import Gaussian2D, Gaussian3D


def test_gaussian_2d_basic():
    gaus = Gaussian2D()

    center = dft_center(image_shape=(20, 20), rfft=False, fftshift=True)
    grid = coordinate_grid(
        image_shape=(20, 20),
        center=center,
    )

    forward = gaus(grid)
    assert forward.shape == (20, 20)
    assert forward[tuple(center)] == torch.max(forward)
    assert forward[0, 0] == torch.min(forward)


def test_gaussian_2d_batching():
    """Each Gaussian of a batch, of any shape, is the one with its parameters."""
    shape = (3, 2, 1, 2)
    names = ["amplitude", "center_y", "center_x", "sigma_y", "sigma_x"]
    generator = torch.Generator().manual_seed(0)
    parameters = torch.rand((*shape, len(names)), generator=generator) + 1
    grid = coordinate_grid(image_shape=(20, 20), center=(10, 10))

    batch = Gaussian2D(**dict(zip(names, parameters.unbind(-1), strict=True)))(grid)

    assert batch.shape == (*shape, 20, 20)
    for index in itertools.product(*map(range, shape)):
        values = parameters[index].unbind()
        single = Gaussian2D(**dict(zip(names, values, strict=True)))(grid)
        torch.testing.assert_close(batch[index], single)


def test_gaussian_3d_basic():

    gaus = Gaussian3D()

    center = dft_center(image_shape=(10, 10, 10), rfft=False, fftshift=True)
    grid = coordinate_grid(
        image_shape=(10, 10, 10),
        center=center,
    )

    forward = gaus(grid)
    assert forward.shape == (10, 10, 10)
    assert forward[tuple(center)] == torch.max(forward)
    assert forward[0, 0, 0] == torch.min(forward)


def test_gaussian_3d_batching():
    """Each Gaussian of a batch, of any shape, is the one with its parameters."""
    shape = (2, 3, 2, 3)
    names = [
        "amplitude",
        "center_z",
        "center_y",
        "center_x",
        "sigma_z",
        "sigma_y",
        "sigma_x",
    ]
    generator = torch.Generator().manual_seed(0)
    parameters = torch.rand((*shape, len(names)), generator=generator) + 1
    grid = coordinate_grid(image_shape=(10, 10, 10), center=(5, 5, 5))

    batch = Gaussian3D(**dict(zip(names, parameters.unbind(-1), strict=True)))(grid)

    assert batch.shape == (*shape, 10, 10, 10)
    for index in itertools.product(*map(range, shape)):
        values = parameters[index].unbind()
        single = Gaussian3D(**dict(zip(names, values, strict=True)))(grid)
        torch.testing.assert_close(batch[index], single)
