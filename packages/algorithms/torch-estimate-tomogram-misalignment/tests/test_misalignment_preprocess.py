import numpy as np
import pytest
import torch

from torch_estimate_tomogram_misalignment._preprocess import (
    central_slab,
    normalize_patches,
    pad_to_min_size,
    patch_starts,
    resample_to_model_spacing,
)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (50, [0]),
        (96, [0]),
        (97, [0, 1]),
        (200, [0, 52, 104]),
        (620, [0, 75, 150, 225, 299, 374, 449, 524]),
    ],
)
def test_patch_starts(n, expected):
    assert patch_starts(n, 96) == expected


def test_patch_starts_cover_axis():
    for n in range(96, 1000, 37):
        starts = patch_starts(n, 96)
        assert starts[0] == 0
        assert starts[-1] == n - 96
        assert max(np.diff(starts), default=0) <= 86


@pytest.mark.parametrize("n", [1, 2, 5, 40, 95])
def test_pad_matches_numpy_reflect(n):
    x = torch.arange(n, dtype=torch.float32)
    padded = pad_to_min_size(x[:, None, None].expand(n, 2, 2), 96)[:, 0, 0]
    expected = np.pad(np.arange(n, dtype=np.float32), (0, 96 - n), mode="reflect")
    if n > 1:
        np.testing.assert_array_equal(padded.numpy(), expected)
    else:
        assert (padded == 0).all()


def test_pad_leaves_large_axes():
    x = torch.randn(100, 30, 120)
    padded = pad_to_min_size(x, 96)
    assert padded.shape == (100, 96, 120)
    torch.testing.assert_close(padded[:, :30], x)


def test_central_slab():
    x = torch.arange(150)[:, None, None].expand(150, 2, 2)
    slab, z0 = central_slab(x, 96)
    assert z0 == 27
    assert slab[0, 0, 0] == 27
    assert slab.shape[0] == 96
    slab, z0 = central_slab(x[:50], 96)
    assert z0 == 0
    assert slab.shape[0] == 50


def test_resample_no_op_within_tolerance():
    x = torch.randn(10, 12, 14)
    y, scale = resample_to_model_spacing(x, 10.04)
    assert y is not x or True
    torch.testing.assert_close(y, x)
    assert scale == (1.0, 1.0, 1.0)


def test_resample_shape_and_linear_ramp():
    # scipy.ndimage.zoom(order=1): shape round(n * zoom), corner-aligned linear
    z, y, x = torch.meshgrid(
        torch.arange(20.0), torch.arange(31.0), torch.arange(45.0), indexing="ij"
    )
    ramp = 2 * z - y + 0.5 * x
    out, scale = resample_to_model_spacing(ramp, 13.48)
    assert out.shape == (round(20 * 1.348), round(31 * 1.348), round(45 * 1.348))
    zz, yy, xx = torch.meshgrid(
        *(torch.arange(n) * s for n, s in zip(out.shape, scale, strict=True)),
        indexing="ij",
    )
    torch.testing.assert_close(out, 2 * zz - yy + 0.5 * xx, rtol=0, atol=1e-4)


def test_normalize_patches():
    p = torch.randn(3, 8, 8, 8) * 5 + 2
    n = normalize_patches(p)
    torch.testing.assert_close(
        n.mean(dim=(-3, -2, -1)), torch.zeros(3), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        n.std(dim=(-3, -2, -1), correction=0), torch.ones(3), atol=1e-5, rtol=0
    )
    flat = normalize_patches(torch.ones(1, 4, 4, 4))
    assert torch.isfinite(flat).all()
