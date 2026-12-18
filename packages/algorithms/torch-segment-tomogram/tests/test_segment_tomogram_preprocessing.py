"""Fast tests: normalisation and resampling."""

import numpy as np
import pytest
import torch

from torch_segment_tomogram._normalize import global_mad_stats
from torch_segment_tomogram._resize import (
    mirror_index,
    reflect_pad,
    resize,
    zoom_aligned_linear,
)


def test_global_mad_stats_matches_hand_computation():
    rng = np.random.default_rng(0)
    vol = rng.normal(3.0, 2.0, size=(40, 100, 90)).astype(np.float32)
    z = np.linspace(0, 39, 32).astype(int)
    region = vol[z][:, 20:80, 18:72]
    center, scale = global_mad_stats(torch.from_numpy(vol))
    assert center == pytest.approx(region.mean(), rel=1e-5)
    mad = np.median(np.abs(region - np.median(region)))
    assert scale == pytest.approx(1.4826 * mad + 1e-7, rel=1e-5)


def test_global_mad_border_capped_at_64():
    vol = torch.zeros(4, 400, 400)
    vol[:, 64:336, 64:336] = 1.0  # exactly the sampled region
    center, _ = global_mad_stats(vol)
    assert center == 1.0


def test_mirror_index_and_reflect_pad_match_numpy():
    x = np.arange(5)
    idx = mirror_index(torch.arange(-12, 17), 5).numpy()
    np.testing.assert_array_equal(x[idx], np.pad(x, (12, 12), mode="reflect"))
    a = np.random.default_rng(0).normal(size=(3, 4, 6))
    np.testing.assert_array_equal(
        reflect_pad(torch.from_numpy(a), [(7, 2), (1, 9)]).numpy(),
        np.pad(a, ((0, 0), (7, 2), (1, 9)), mode="reflect"),
    )


@pytest.mark.parametrize("order", [1, 3])
def test_resize_identity_and_constant(order):
    x = torch.randn(5, 17, 19)
    torch.testing.assert_close(resize(x, (17, 19), order=order), x)
    c = torch.full((5, 17, 19), 2.5)
    torch.testing.assert_close(
        resize(c, (9, 30), order=order), torch.full((5, 9, 30), 2.5)
    )


@pytest.mark.parametrize(
    ("shape", "order", "anti_aliasing"),
    [
        ((7, 50, 55), 1, True),
        ((7, 20, 23), 1, True),
        ((9, 50, 30), 3, True),
        ((5, 20, 60), 3, None),
    ],
)
def test_resize_matches_skimage(shape, order, anti_aliasing):
    skimage = pytest.importorskip("skimage.transform")
    x = np.random.default_rng(0).standard_normal((7, 37, 41)).astype(np.float32)
    expected = skimage.resize(x, shape, order=order, anti_aliasing=anti_aliasing)
    result = resize(
        torch.from_numpy(x), shape, order=order, anti_aliasing=anti_aliasing
    )
    np.testing.assert_allclose(result.numpy(), expected, atol=1e-5)


def test_zoom_aligned_linear_matches_scipy():
    ndimage = pytest.importorskip("scipy.ndimage")
    x = np.random.default_rng(0).standard_normal((3, 37, 41)).astype(np.float32)
    expected = ndimage.zoom(x, (1, 50 / 37, 60 / 41), order=1, prefilter=False)
    result = zoom_aligned_linear(torch.from_numpy(x), expected.shape[1:])
    np.testing.assert_allclose(result.numpy(), expected, atol=1e-5)
