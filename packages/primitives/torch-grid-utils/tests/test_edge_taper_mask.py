import pytest
import torch

from torch_grid_utils import edge_taper_mask


@pytest.mark.parametrize("image_shape", [(40, 64), (41, 63), (24, 31, 40)])
def test_edge_taper_is_flat_inside_and_symmetric(image_shape):
    mask = edge_taper_mask(image_shape, width=8)
    assert mask.shape == image_shape
    assert torch.all(mask[(slice(8, -8),) * len(image_shape)] == 1)
    assert mask.min() >= 0
    for dim in range(len(image_shape)):
        torch.testing.assert_close(mask, mask.flip(dim))
        middle = [n // 2 for n in image_shape]
        middle[dim] = slice(None)
        profile = mask[tuple(middle)]
        assert profile[0] < 0.01
        assert torch.all(profile[:9].diff()[:7] > 0)
        assert profile[7] < 1


def test_edge_taper_follows_a_raised_cosine():
    mask = edge_taper_mask((16,), width=4)
    distance = torch.tensor([0.5, 1.5, 2.5, 3.5])
    expected = 0.5 - 0.5 * torch.cos(torch.pi * distance / 4)
    torch.testing.assert_close(mask[:4], expected)


def test_edge_taper_width_per_axis():
    mask = edge_taper_mask((32, 32), width=(0, 4.5))
    assert torch.all(mask[:, 5:-5] == 1)
    assert torch.all(mask[:, 0] < 0.1)
    torch.testing.assert_close(mask, mask[:1].expand(32, -1))


def test_edge_taper_wider_than_half_the_image_still_reaches_one():
    assert edge_taper_mask((9, 33), width=100)[4, 16] == 1
    assert torch.all(edge_taper_mask((9, 33), width=0) == 1)
