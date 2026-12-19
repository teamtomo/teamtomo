import pytest
import torch

from torch_segment_tomogram_boundaries import (
    predict_slab_mask,
    predict_slab_probabilities,
)
from torch_segment_tomogram_boundaries._predict import _hann_blend


def _blend_per_slab(sections, slab_size):
    """The original package's slab blending, one slab per output section."""
    h = sections.shape[1]
    window = torch.hann_window(slab_size, periodic=False)
    half = slab_size // 2
    out = torch.empty_like(sections)
    for i in range(h):
        weights = window.clone()
        if i - half < 0:
            weights[: half - i] = 0
        if i + half + 1 > h:
            weights[h - (i + half + 1) :] = 0
        idx = torch.arange(i - half, i + half + 1).clamp(0, h - 1)
        slab = sections[:, idx, :]
        out[:, i, :] = (slab * weights.view(1, -1, 1)).sum(1) / weights.sum()
    return out


@pytest.mark.parametrize("slab_size", [1, 3, 15])
def test_hann_blend_matches_per_slab_blending(slab_size):
    sections = torch.rand(5, 20, 7)
    got = _hann_blend(sections, slab_size)
    expected = sections if slab_size == 1 else _blend_per_slab(sections, slab_size)
    torch.testing.assert_close(got, expected)


def test_predict_shapes(tiny_checkpoint):
    tomogram = torch.randn(20, 40, 30)
    prob = predict_slab_probabilities(
        tomogram, slab_size=3, checkpoint=tiny_checkpoint, device="cpu"
    )
    assert prob.shape == tomogram.shape
    assert prob.dtype == torch.float32
    assert 0 <= float(prob.min()) and float(prob.max()) <= 1
    mask = predict_slab_mask(
        tomogram, slab_size=3, checkpoint=tiny_checkpoint, device="cpu"
    )
    assert mask.dtype == torch.bool
    torch.testing.assert_close(mask, prob > 0.5)


def test_rejects_even_slab_size(tiny_checkpoint):
    with pytest.raises(ValueError, match="odd"):
        predict_slab_probabilities(
            torch.zeros(4, 4, 4), slab_size=4, checkpoint=tiny_checkpoint
        )
