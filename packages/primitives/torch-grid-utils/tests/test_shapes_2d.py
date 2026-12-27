import math

import pytest
import torch

from torch_grid_utils.shapes_2d import circle, rectangle, soft_circle, square, wedge


@pytest.mark.parametrize(
    ("shape", "smoothing_fraction"), [((256, 256), 1.0), ((300, 211), 0.5)]
)
def test_soft_circle_matches_circle(shape, smoothing_fraction):
    radius = min(shape) / 4
    expected = circle(
        radius=radius, image_shape=shape, smoothing_radius=radius * smoothing_fraction
    )
    actual = soft_circle(
        radius=radius, image_shape=shape, smoothing_radius=radius * smoothing_fraction
    )
    # circle measures the edge distance to the nearest pixel inside the circle, so it
    # differs only by that pixel rounding
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0)
    assert actual[shape[0] // 2, shape[1] // 2] == 1
    assert actual[0, 0] == 0


def test_soft_circle_edge_values():
    radius, smoothing_radius = 10.0, 4.0
    mask = soft_circle(
        radius=radius,
        image_shape=(64, 64),
        center=(20.0, 30.0),
        smoothing_radius=smoothing_radius,
    )
    # Distances 10, 12 and 14 from the centre along +x
    assert mask[20, 40] == pytest.approx(1.0)
    assert mask[20, 42] == pytest.approx(torch.cos(torch.tensor(torch.pi / 4)).item())
    assert mask[20, 44] == pytest.approx(0.0, abs=1e-6)
    assert mask[20, 45] == 0
    assert mask[20, 30] == 1


def test_soft_circle_without_smoothing_is_binary():
    mask = soft_circle(radius=10, image_shape=(32, 32), smoothing_radius=0)
    assert set(mask.unique().tolist()) == {0.0, 1.0}
    torch.testing.assert_close(mask, circle(radius=10, image_shape=(32, 32)))


def test_rectangle():
    mask = rectangle(dimensions=(3, 5), image_shape=(9, 12))
    expected = torch.zeros(9, 12)
    expected[3:6, 4:9] = 1  # 3 rows and 5 columns around pixel (4, 6)
    torch.testing.assert_close(mask, expected)


def test_square():
    mask = square(sidelength=3, image_shape=(9, 12), center=(2, 7))
    expected = torch.zeros(9, 12)
    expected[1:4, 6:9] = 1
    torch.testing.assert_close(mask, expected)


@pytest.mark.parametrize("principal_axis", [(1, 0), (0, 2)])
def test_wedge(principal_axis):
    """A 60 degree wedge holds the pixels within 30 degrees of its axis."""
    mask = wedge(aperture=60, image_shape=(9, 12), principal_axis=principal_axis)
    h, w = torch.meshgrid(torch.arange(9) - 4, torch.arange(12) - 6, indexing="ij")
    along, across = (h, w) if principal_axis[0] else (w, h)
    expected = across.abs() <= along.abs() * math.tan(math.radians(30))
    torch.testing.assert_close(mask, expected.float())


@pytest.mark.parametrize(
    ("shape", "size"),
    [
        (circle, {"radius": 2}),
        (soft_circle, {"radius": 2}),
        (rectangle, {"dimensions": (3, 2)}),
        (square, {"sidelength": 3}),
        (wedge, {"aperture": 60}),
    ],
)
def test_int_image_shape_is_square(shape, size):
    torch.testing.assert_close(
        shape(**size, image_shape=7), shape(**size, image_shape=(7, 7))
    )
