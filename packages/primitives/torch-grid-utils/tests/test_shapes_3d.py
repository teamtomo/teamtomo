import math

import pytest
import torch

from torch_grid_utils.shapes_3d import cone, cube, cuboid, sphere

IMAGE_SHAPE = (7, 9, 12)


def _offsets_from_centre():
    """Offsets (d, h, w) of every voxel of `IMAGE_SHAPE` from its centre."""
    axes = [torch.arange(n) - n // 2 for n in IMAGE_SHAPE]
    return torch.meshgrid(*axes, indexing="ij")


def test_sphere():
    mask = sphere(radius=2.5, image_shape=IMAGE_SHAPE)
    d, h, w = _offsets_from_centre()
    torch.testing.assert_close(mask, (d**2 + h**2 + w**2 < 2.5**2).float())


def test_cuboid():
    mask = cuboid(dimensions=(1, 3, 5), image_shape=IMAGE_SHAPE)
    expected = torch.zeros(IMAGE_SHAPE)
    expected[3, 3:6, 4:9] = 1  # around voxel (3, 4, 6)
    torch.testing.assert_close(mask, expected)


def test_cube():
    mask = cube(sidelength=3, image_shape=IMAGE_SHAPE, center=(2, 3, 7))
    expected = torch.zeros(IMAGE_SHAPE)
    expected[1:4, 2:5, 6:9] = 1
    torch.testing.assert_close(mask, expected)


@pytest.mark.parametrize("axis", [0, 2])
def test_cone(axis):
    """A 60 degree cone holds the voxels within 30 degrees of its axis."""
    principal_axis = [0, 0, 0]
    principal_axis[axis] = 2
    mask = cone(aperture=60, image_shape=IMAGE_SHAPE, principal_axis=principal_axis)
    offsets = torch.stack(_offsets_from_centre())
    along = offsets[axis].abs()
    across = ((offsets**2).sum(dim=0) - along**2).sqrt()
    expected = across <= along * math.tan(math.radians(30))
    torch.testing.assert_close(mask, expected.float())


@pytest.mark.parametrize(
    ("shape", "size"),
    [
        (sphere, {"radius": 2}),
        (cuboid, {"dimensions": (3, 2, 1)}),
        (cube, {"sidelength": 3}),
        (cone, {"aperture": 60}),
    ],
)
def test_int_image_shape_is_cubic(shape, size):
    torch.testing.assert_close(
        shape(**size, image_shape=7), shape(**size, image_shape=(7, 7, 7))
    )
