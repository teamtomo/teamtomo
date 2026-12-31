"""The functions, modes, inputs and comparisons the test modules share.

The name is unique across the repository: the packages' tests run in one pytest
session, where a helper module is imported once, by its file name.
"""

import contextlib

import pytest
import torch
from teamtomo_mojo_utils.testing import MojoDevices

import torch_image_interpolation as tii
from torch_image_interpolation import (
    insert_into_image_1d,
    insert_into_image_2d,
    insert_into_image_3d,
    sample_image_1d,
    sample_image_2d,
    sample_image_3d,
    use_backend,
)
from torch_image_interpolation._mojo_backend._kernels import load_error

requires_mojo = pytest.mark.skipif(
    not tii.mojo_available("cpu"),
    reason="mojo package not installed / kernels failed to compile",
)

MOJO = MojoDevices(load_error)

# The devices on which both backends run, so that a test can compare them on
# the same device: the CPU, and CUDA (skipped where the GPU kernels didn't
# build). MPS is left out because the reference backend's sampling doesn't run there.
TORCH_DEVICES = ["cpu", MOJO.param("cuda")]

# Every device the Mojo kernels run on, skipped (with the reason) where it is
# absent or the GPU kernels didn't build.
MOJO_DEVICES = ["cpu", MOJO.param("cuda"), MOJO.param("mps")]

SAMPLE = {1: sample_image_1d, 2: sample_image_2d, 3: sample_image_3d}
INSERT = {1: insert_into_image_1d, 2: insert_into_image_2d, 3: insert_into_image_3d}
SAMPLE_MODES = {
    1: ["nearest", "linear", "cubic"],
    2: ["nearest", "bilinear", "bicubic"],
    3: ["nearest", "trilinear"],
}
INSERT_MODES = {
    1: ["nearest", "linear"],
    2: ["nearest", "bilinear"],
    3: ["nearest", "trilinear"],
}

# small, and different along every axis, so that a swapped axis shows
SHAPES = {1: (9,), 2: (6, 7), 3: (4, 5, 6)}

NONFINITE = [float("nan"), float("inf"), float("-inf")]


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------


def random_image(ndim, dtype=torch.float32, channels=None, seed=0, shape=None):
    """A random image of `SHAPES[ndim]` (or `shape`), with `channels` if given."""
    g = torch.Generator().manual_seed(seed)
    shape = SHAPES[ndim] if shape is None else shape
    shape = shape if channels is None else (channels, *shape)
    if dtype.is_complex:
        return torch.complex(
            torch.randn(shape, generator=g), torch.randn(shape, generator=g)
        ).to(dtype)
    return torch.randn(shape, generator=g, dtype=dtype)


def inside_coords(ndim, n=(8,), seed=1, shape=None):
    """Random coordinates strictly inside the image, away from .5 ties."""
    g = torch.Generator().manual_seed(seed)
    shape = SHAPES[ndim] if shape is None else shape
    extents = torch.tensor(shape, dtype=torch.float32) - 1
    c = torch.rand((*n, ndim), generator=g) * extents
    c = c.floor() + 0.1 + 0.3 * (c - c.floor())  # fractional part in [0.1, 0.4)
    c = torch.minimum(c, extents)
    return c.squeeze(-1) if ndim == 1 else c


def spilling_coords(ndim, n=(5, 7), seed=1, spill=0.15, shape=None):
    """Random coordinates over the image, about `spill` of them out of bounds."""
    g = torch.Generator().manual_seed(seed)
    shape = SHAPES[ndim] if shape is None else shape
    extents = torch.tensor(shape, dtype=torch.float32) - 1
    c = (
        torch.rand((*n, ndim), generator=g) * (extents * (1 + 2 * spill))
        - extents * spill
    )
    return c.squeeze(-1) if ndim == 1 else c


def spoil(coords, ndim, bad):
    """`coords` with every 7th sample made `bad` on one axis, and those samples'
    mask. Also returns the same coordinates with -1 (plainly outside) instead."""
    flat = coords.clone().reshape(-1, ndim)
    rows = torch.arange(0, flat.shape[0], 7)
    mask = torch.zeros(flat.shape[0], dtype=torch.bool)
    mask[rows] = True
    outside = flat.clone()
    flat[rows, rows % ndim] = bad
    outside[rows, rows % ndim] = -1.0
    batch = coords.shape[: coords.ndim - (ndim > 1)]
    return (
        flat.reshape(coords.shape),
        outside.reshape(coords.shape),
        mask.reshape(batch),
    )


# The non-contiguous layouts of `laid_out`.
STRIDED_LAYOUTS = ["permuted", "stepped", "offset", "expanded"]


def laid_out(x, layout):
    """``x``'s values (``expanded``: its first entry along axis 0) in ``layout``.

    Returns the view and, for comparison, the same values contiguous.
    """
    if layout == "permuted":  # e.g. channels-last: the axes' order in memory reversed
        order = tuple(reversed(range(x.dim())))
        view = x.permute(order).contiguous().permute(order)
    elif layout == "stepped":  # every other element of a larger tensor, offset by 1
        big = torch.zeros(tuple(2 * s + 1 for s in x.shape), dtype=x.dtype)
        index = (slice(1, None, 2),) * x.dim()
        big[index] = x
        view = big[index]
    elif layout == "offset":  # a contiguous view at a storage offset
        big = torch.zeros(x.numel() + 5, dtype=x.dtype)
        big[5:] = x.flatten()
        view = big[5:].view(x.shape)
    else:  # "expanded": stride 0 along axis 0
        view = x[:1].expand(x.shape)
    return view, view.contiguous()


def on_device(t, device):
    """``t`` on ``device`` with its strides and storage offset kept."""
    if device == "cpu":
        return t
    base = t.as_strided((t.untyped_storage().nbytes() // t.element_size(),), (1,), 0)
    return base.to(device).as_strided(t.shape, t.stride(), t.storage_offset())


def grid_first(coords):
    """``(..., ndim)`` coordinates stored axis-first, as ``(ndim, ...)``."""
    return coords.movedim(-1, 0).contiguous() if coords.dim() == 3 else coords


def grid_last(coords_first):
    """The ``(..., ndim)`` view of axis-first coordinates."""
    return coords_first.movedim(0, -1) if coords_first.dim() == 3 else coords_first


def ramp(t):
    """A tensor of `t`'s shape running from -1 to 1: a loss weight per element."""
    return torch.linspace(-1, 1, t.numel(), device=t.device).reshape(t.shape)


# ---------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------


def close(a, b, rtol=1e-4, atol=1e-4):
    """`a` and `b` agree to `atol` relative to `a`'s largest magnitude."""
    assert a.shape == b.shape and a.dtype == b.dtype, (
        a.shape,
        b.shape,
        a.dtype,
        b.dtype,
    )
    scale = a.abs().max().clamp(min=1.0)
    assert torch.allclose(a, b, rtol=rtol, atol=atol * scale), (a - b).abs().max()


def assert_same(a, b):
    """Two tensors, or two tuples of them, agree to float32 rounding."""
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape)
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5, equal_nan=True), (a, b)
    else:
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_same(x, y)


def outcome(backend, fn):
    """``("ok", result)`` or ``("raised", exception type)`` of ``fn()``."""
    try:
        with use_backend(backend):
            return "ok", fn()
    except Exception as e:
        return "raised", type(e)


def assert_auto_matches_torch(fn):
    """``fn()`` behaves under "auto" exactly as it does under "reference"."""
    ref = outcome("reference", fn)
    out = outcome("auto", fn)
    assert ref[0] == out[0], (ref, out)
    if ref[0] == "raised":
        assert ref[1] is out[1], (ref, out)
    else:
        assert_same(ref[1], out[1])
    return ref


def assert_falls_back(fn, match):
    """``fn()`` is served by torch under "auto" and refused by name under "mojo"."""
    ref = assert_auto_matches_torch(fn)
    with use_backend("mojo"), pytest.raises(RuntimeError, match=match):
        fn()
    return ref


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def deterministic_algorithms(warn_only=False):
    """``torch.use_deterministic_algorithms(True)`` for the block."""
    enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=was_warn_only)


def bitwise_repeatable(fn, repeats=5):
    """``fn()`` returns the same tensor, bit for bit, ``repeats`` times."""
    first = fn()
    return all(torch.equal(first, fn()) for _ in range(repeats - 1))
