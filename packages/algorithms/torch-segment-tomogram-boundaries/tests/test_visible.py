import pytest
import torch
import torch.nn.functional as F

from torch_segment_tomogram_boundaries import find_sample_z_range


def _synthetic(z0, z1, shape=(96, 160, 160), seed=0):
    """White noise everywhere, plus faint ~150 Å blobs inside z0:z1 (30 Å/px)."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(shape, generator=g)
    blobs = torch.zeros(shape)
    blobs[z0:z1] = (torch.rand((z1 - z0, *shape[1:]), generator=g) < 0.01).float()
    blobs = F.avg_pool3d(blobs[None, None], 5, stride=1, padding=2)[0, 0]
    return v + 15 * blobs


def _overlap(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (max(a[1], b[1]) - min(a[0], b[0]))


@pytest.mark.parametrize(("z0", "z1"), [(30, 60), (10, 40), (40, 85)])
def test_finds_the_textured_slab(z0, z1):
    found = find_sample_z_range(_synthetic(z0, z1), pixel_spacing=30.0)
    assert _overlap(found, (z0, z1)) >= 0.7


def test_bins_fine_tomograms():
    v = _synthetic(30, 60)
    fine = F.interpolate(v[None, None], scale_factor=(2, 2, 2), mode="nearest")[0, 0]
    found = find_sample_z_range(fine, pixel_spacing=15.0)
    assert _overlap(found, (60, 120)) >= 0.7


def test_validates_input():
    with pytest.raises(ValueError, match="pixel_spacing"):
        find_sample_z_range(torch.zeros(8, 8, 8), pixel_spacing=0)
    with pytest.raises(ValueError, match="tomogram"):
        find_sample_z_range(torch.zeros(8, 8), pixel_spacing=10)
