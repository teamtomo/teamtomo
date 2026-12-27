"""Tests for volume preprocessing utilities."""

import torch

from torch_fit_in_map import crop_or_pad_to_shape


def test_crop_or_pad_smaller():
    """crop_or_pad_to_shape should zero-pad a smaller volume."""
    vol = torch.ones(10, 10, 10)
    out = crop_or_pad_to_shape(vol, (20, 20, 20))
    assert out.shape == (20, 20, 20)
    # Corners (padding region) should be zero; centre of original data should be one
    assert out[0, 0, 0].item() == 0.0
    assert out[10, 10, 10].item() == 1.0  # data placed at [5:15,5:15,5:15]
