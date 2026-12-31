import math

import pytest
import torch

from torch_trace_filaments import correlate_cylinder, cylinder_axes, trace_filaments

CORRELATE = {
    "length": 300,
    "outer_radius": 40,
    "background_radius": 70,
    "min_std": 0.02,
}
TRACE = {
    "min_seed": 0.42, "min_continuation": 0.35, "max_step": 400,
    "direction_coefficient": 0.2, "min_distance": 80, "min_length": 500,
}  # fmt: skip


def _line(shape, start, end, radius=3.0):
    """Volume with a rod between two zyx points."""
    grid = torch.stack(
        torch.meshgrid(*[torch.arange(n).float() for n in shape], indexing="ij"), -1
    )
    a, b = torch.tensor(start).float(), torch.tensor(end).float()
    t = (((grid - a) @ (b - a)) / (b - a).square().sum()).clamp(0, 1)
    return ((grid - (a + t[..., None] * (b - a))).norm(dim=-1) <= radius).float()


def _trace(volume, **kwargs):
    cc, index, axes = correlate_cylinder(
        volume, 10.0, axes=cylinder_axes(10.0), **CORRELATE
    )
    return trace_filaments(cc, index, axes, 10.0, **(TRACE | kwargs))


def test_axes():
    axes = cylinder_axes(5.0)
    assert len(axes) == 843
    assert torch.allclose(axes.norm(dim=-1), torch.ones(len(axes)))
    # every direction has an axis nearby
    v = torch.nn.functional.normalize(torch.randn(500, 3), dim=-1)
    nearest = (v @ axes.T).abs().max(dim=1).values
    assert nearest.min() > math.cos(math.radians(5))


@pytest.mark.parametrize("gap", [0, 20, 30])
def test_joins_fragments(gap):
    volume = _line((24, 40, 140), (12, 16, 10), (12, 24, 130))
    middle = 70
    volume[..., middle - gap // 2 : middle + gap // 2] = 0
    filaments = _trace(volume)
    assert len(filaments) == 1
    points = filaments[0].points
    assert points[:, 2].min() < 25 and points[:, 2].max() > 115
    expected = 16 + 8 * (points[:, 2] - 10) / 120
    # stays within the rod (radius 3), up to rounding to voxels
    assert (points[:, 1] - expected).abs().max() < 3.9
    assert (points[:, 0] - 12).abs().max() < 3.9


def test_matches_direct_correlation():
    """The FFT score equals a Pearson correlation computed voxel by voxel."""
    volume = _line((30, 40, 50), (10, 8, 5), (20, 30, 45))
    volume += 0.1 * torch.randn(volume.shape, generator=torch.manual_seed(0))
    axes = cylinder_axes(30.0)
    cc, index, _ = correlate_cylinder(
        volume, 10.0, length=120, outer_radius=30, background_radius=60, axes=axes
    )
    grid = torch.stack(
        torch.meshgrid(*[torch.arange(n) for n in volume.shape], indexing="ij"), -1
    ).float()
    sub = torch.tensor([-0.25, 0.25])
    sub = torch.cartesian_prod(sub, sub, sub)
    for p in [(15, 19, 25), (12, 12, 12), (14, 25, 30)]:
        scores = []
        for axis in axes:
            offset = grid - torch.tensor(p).float()
            along = offset @ axis
            r2 = offset.square().sum(-1) - along**2
            mask = (along.abs() <= 6) & (r2 <= 36)
            fine = offset[mask][:, None] + sub
            along = fine @ axis
            r2 = fine.square().sum(-1) - along**2
            template = ((along.abs() <= 6) & (r2 <= 9)).float().mean(1)
            pair = torch.stack([template, volume[mask]])
            scores.append(torch.corrcoef(pair)[0, 1])
        scores = torch.stack(scores)
        assert torch.isclose(cc[p], scores.max(), atol=2e-3)
        assert torch.isclose(scores[index[p].long()], scores.max(), atol=2e-3)


def test_keeps_parallel_filaments_apart():
    volume = _line((24, 64, 120), (12, 20, 10), (12, 20, 110))
    volume += _line((24, 64, 120), (12, 44, 10), (12, 44, 110))
    filaments = _trace(volume)
    assert len(filaments) == 2
    for f in filaments:
        assert f.points[:, 1].std() < 2


def test_empty():
    assert _trace(torch.zeros(48, 48, 120)) == []
