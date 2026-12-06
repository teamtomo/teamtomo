"""The Mojo path must be a drop-in for the torch path -- or step aside.

Regression tests for inputs on which the Mojo kernels used to disagree with the
pure-torch implementation (wrong values, out-of-bounds memory access, different
errors). Each one runs the public function under ``use_backend("torch")`` and
under ``"auto"`` and requires the same outcome: the same values, or the same
exception type. Where ``"auto"`` gets there by falling back to torch,
``use_backend("mojo")`` must raise a ``RuntimeError`` naming the reason.
"""

import pytest
import torch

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

pytestmark = pytest.mark.skipif(
    not tii.mojo_available("cpu"),
    reason="mojo package not installed / kernels failed to compile",
)

SAMPLE = {1: sample_image_1d, 2: sample_image_2d, 3: sample_image_3d}
INSERT = {1: insert_into_image_1d, 2: insert_into_image_2d, 3: insert_into_image_3d}
SHAPES = {1: (9,), 2: (6, 7), 3: (4, 5, 6)}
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
ALL_NAMES = ["nearest", "linear", "bilinear", "trilinear", "cubic", "bicubic", "foo"]


def _image(ndim, dtype=torch.float32, channels=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    shape = SHAPES[ndim] if channels is None else (channels, *SHAPES[ndim])
    if dtype.is_complex:
        return torch.complex(
            torch.randn(shape, generator=g), torch.randn(shape, generator=g)
        ).to(dtype)
    return torch.randn(shape, generator=g, dtype=dtype)


def _coords(ndim, n=(8,), seed=1):
    """Random coordinates strictly inside the image, away from .5 ties."""
    g = torch.Generator().manual_seed(seed)
    extents = torch.tensor(SHAPES[ndim], dtype=torch.float32) - 1
    c = torch.rand((*n, ndim), generator=g) * extents
    c = c.floor() + 0.1 + 0.3 * (c - c.floor())  # fractional part in [0.1, 0.4)
    c = torch.minimum(c, extents)
    return c.squeeze(-1) if ndim == 1 else c


def _outcome(backend, fn):
    """``("ok", result)`` or ``("raised", exception type)`` of ``fn()``."""
    try:
        with use_backend(backend):
            return "ok", fn()
    except Exception as e:
        return "raised", type(e)


def _assert_same(a, b):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape)
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5, equal_nan=True), (a, b)
    else:
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _assert_same(x, y)


def _assert_auto_matches_torch(fn):
    """``fn()`` behaves under "auto" exactly as it does under "torch"."""
    ref = _outcome("torch", fn)
    out = _outcome("auto", fn)
    assert ref[0] == out[0], (ref, out)
    if ref[0] == "raised":
        assert ref[1] is out[1], (ref, out)
    else:
        _assert_same(ref[1], out[1])
    return ref


def _assert_falls_back(fn, match):
    """``fn()`` is served by torch under "auto" and refused by name under "mojo"."""
    ref = _assert_auto_matches_torch(fn)
    with use_backend("mojo"), pytest.raises(RuntimeError, match=match):
        fn()
    return ref


# ---------------------------------------------------------------------------
# interpolation names: each function takes exactly the names it documents
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("name", ALL_NAMES)
def test_sample_interpolation_names_match_torch(ndim, name):
    """Names of another rank used to be accepted by Mojo where torch raises."""
    image, coords = _image(ndim), _coords(ndim)

    def fn():
        return SAMPLE[ndim](image, coords, interpolation=name)

    if name in SAMPLE_MODES[ndim]:
        ref = _assert_auto_matches_torch(fn)
        assert ref[0] == "ok"
        with use_backend("mojo"):
            _assert_same(ref[1], fn())
    else:
        # most raise in torch; a few undocumented aliases work there (e.g.
        # "bilinear" for a 3D sample) and must keep working through the fallback
        _assert_falls_back(fn, match="interpolation")


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("name", ALL_NAMES)
@pytest.mark.parametrize("backend", ["torch", "auto", "mojo"])
def test_insert_interpolation_names(ndim, name, backend):
    """Unknown names raise: torch used to return the image untouched, Mojo to
    insert with whatever kind the name meant for another rank."""
    coords = _coords(ndim)
    values = torch.ones(coords.shape[0])

    def fn():
        return INSERT[ndim](values, coords, torch.zeros(SHAPES[ndim]), None, name)

    if name in INSERT_MODES[ndim]:
        with use_backend(backend):
            image, weights = fn()
        assert torch.isclose(image.sum(), torch.tensor(float(len(values))))
        assert torch.isclose(weights.sum(), torch.tensor(float(len(values))))
    else:
        with use_backend(backend), pytest.raises(ValueError, match="interpolation"):
            fn()
