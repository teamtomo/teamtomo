"""The Mojo path must be a drop-in for the torch path -- or step aside.

Regression tests for inputs on which the Mojo kernels used to disagree with the
pure-torch implementation (wrong values, out-of-bounds memory access, different
errors). Each one runs the public function under ``use_backend("torch")`` and
under ``"auto"`` and requires the same outcome: the same values, or the same
exception type. Where ``"auto"`` gets there by falling back to torch,
``use_backend("mojo")`` must raise a ``RuntimeError`` naming the reason.
"""

import contextlib
import itertools
import math
import sys
import time

import pytest
import torch
from torch.autograd import forward_ad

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
from torch_image_interpolation._mojo_backend import _ops
from torch_image_interpolation._mojo_backend._kernels import load_error

pytestmark = pytest.mark.skipif(
    not tii.mojo_available("cpu"),
    reason="mojo package not installed / kernels failed to compile",
)

# CPU kernels, plus the CUDA ones where they are present and compile. Not MPS:
# these compare with the torch backend on the same device, and torch's own
# sampling doesn't run there (see test_mojo_backend for the Metal kernels).
# `load_error` rather than `kernels_available`, so a failed GPU build skips these
# instead of warning while the module is collected.
DEVICES = ["cpu"] + (
    ["cuda"] if torch.cuda.is_available() and load_error("gpu") is None else []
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


# ---------------------------------------------------------------------------
# shapes and devices: the kernels index raw memory and re-check nothing, so a
# buffer of the wrong shape (or on another device) must never reach them
# ---------------------------------------------------------------------------

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _weights_smaller_than_image():
    # torch: IndexError. Mojo used to write past the (2, 2) buffer.
    coords = torch.tensor([[6.5, 6.5], [7.0, 7.0], [3.2, 4.1]])
    return insert_into_image_2d(
        torch.ones(3), coords, torch.zeros(8, 8), weights=torch.zeros(2, 2)
    )


def _weights_larger_than_image():
    # torch: accumulates into the top-left corner
    coords = torch.tensor([[2.5, 1.5], [3.0, 3.0], [0.2, 1.1]])
    return insert_into_image_2d(
        torch.ones(3), coords, torch.zeros(4, 4), weights=torch.zeros(8, 8)
    )


def _weights_with_extra_dim():
    coords = torch.tensor([[2.5, 1.5], [3.0, 3.0], [0.2, 1.1]])
    return insert_into_image_2d(
        torch.ones(3), coords, torch.zeros(4, 4), weights=torch.zeros(1, 4, 4)
    )


def _sample_3d_with_2d_coordinates():
    # torch: RuntimeError. Mojo used to read past the coordinates.
    return sample_image_3d(torch.ones(4, 4, 4), torch.ones(4, 2))


def _sample_3d_with_2d_coordinate_grid():
    # torch: RuntimeError. Mojo used to return partly uninitialised memory.
    return sample_image_3d(torch.ones(4, 4, 4), torch.ones(3, 5, 2))


def _sample_2d_with_scalar_coordinates():
    return sample_image_2d(torch.ones(4, 4), torch.tensor(1.0))


def _single_channel_values_into_multichannel_image(insert=insert_into_image_2d):
    # torch: fills channel 0 only. Mojo used to read past the values.
    coords = _coords(2, n=(6,))
    return insert(torch.ones(6, 1), coords, torch.zeros(4, *SHAPES[2]))


def _too_few_value_channels():
    coords = _coords(3, n=(6,))
    return insert_into_image_3d(torch.ones(6, 2), coords, torch.zeros(4, *SHAPES[3]))


def _single_channel_values_into_multichannel_image_1d():
    coords = _coords(1, n=(6,))
    return insert_into_image_1d(torch.ones(6, 1), coords, torch.zeros(4, *SHAPES[1]))


def _insert_into_image_with_batch_dimension():
    # torch: einops error. Mojo used to treat it as a single (h, w) image.
    coords = _coords(2, n=(6,))
    return insert_into_image_2d(torch.ones(6), coords, torch.zeros(2, 3, *SHAPES[2]))


@pytest.mark.parametrize(
    "fn, match",
    [
        (_weights_smaller_than_image, "weights must have the image's spatial shape"),
        (_weights_larger_than_image, "weights must have the image's spatial shape"),
        (_weights_with_extra_dim, "weights must have the image's spatial shape"),
        (_sample_3d_with_2d_coordinates, "coordinates must have shape"),
        (_sample_3d_with_2d_coordinate_grid, "coordinates must have shape"),
        (_sample_2d_with_scalar_coordinates, "coordinates must have shape"),
        (_single_channel_values_into_multichannel_image, "values must have shape"),
        (_too_few_value_channels, "values must have shape"),
        (_single_channel_values_into_multichannel_image_1d, "values must have shape"),
        (_insert_into_image_with_batch_dimension, "image must have 2 or 3 dim"),
    ],
)
def test_mismatched_shapes_fall_back(fn, match):
    _assert_falls_back(fn, match=match)


def test_scalar_coordinate_samples_a_1d_image():
    """A 0-d coordinate is a valid 1D batch: `(...)` is `()`."""
    image = _image(1)
    ref = _assert_auto_matches_torch(lambda: sample_image_1d(image, torch.tensor(2.3)))
    assert ref[0] == "ok" and ref[1].shape == ()
    with use_backend("mojo"):
        _assert_same(ref[1], sample_image_1d(image, torch.tensor(2.3)))


@_CUDA
@pytest.mark.parametrize("stray", ["values", "weights", "coordinates"])
def test_insert_tensor_on_another_device_falls_back(stray):
    """torch raises a device-mismatch error; Mojo dereferenced the CPU pointer
    on the GPU (SIGSEGV for values) or "worked" by accident (weights)."""
    tensors = {
        "values": torch.ones(6, device="cuda"),
        "coordinates": _coords(2, n=(6,)).cuda(),
        "weights": torch.zeros(SHAPES[2], device="cuda"),
    }
    tensors[stray] = tensors[stray].cpu()

    def fn():
        return insert_into_image_2d(
            tensors["values"],
            tensors["coordinates"],
            torch.zeros(SHAPES[2], device="cuda"),
            weights=tensors["weights"],
        )

    ref = _assert_falls_back(fn, match="same device")
    assert ref[0] == "raised"


@_CUDA
def test_sample_coordinates_on_another_device_fall_back():
    image = _image(2).cuda()
    ref = _assert_falls_back(
        lambda: sample_image_2d(image, _coords(2)), match="same device"
    )
    assert ref[0] == "raised"


# ---------------------------------------------------------------------------
# lazy conjugate / negative views: memory holds the base's values, not the
# tensor's -- the kernels used to read (and write) it as it is
# ---------------------------------------------------------------------------


def _lazy(kind, t):
    """`t`'s values as a contiguous lazy view: conjugated or negated base + flag."""
    lazy = t.conj().clone().conj() if kind == "conj" else torch._neg_view(-t)
    assert lazy.is_contiguous() and (lazy.is_conj() or lazy.is_neg())
    assert torch.equal(lazy, t)
    return lazy


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    "kind, dtype", [("conj", torch.complex64), ("neg", torch.float32)]
)
def test_insert_lazy_values_match_torch(device, ndim, kind, dtype):
    """`insert(values.conj(), ...)` used to insert the un-conjugated values."""
    coords = _coords(ndim).to(device)
    values = _lazy(kind, _image(1, dtype)[: coords.shape[0]].to(device))
    for mode in INSERT_MODES[ndim]:

        def fn(mode=mode):
            image = torch.zeros(SHAPES[ndim], dtype=dtype, device=device)
            return INSERT[ndim](values, coords, image, interpolation=mode)

        ref = _assert_auto_matches_torch(fn)
        assert ref[0] == "ok" and ref[1][0].abs().sum() > 0
        with use_backend("mojo"):  # served by the kernels, not by a fallback
            _assert_same(ref[1], fn())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [2, 3])
def test_lazy_negative_coordinates_match_torch(device, ndim):
    image = _image(ndim).to(device)
    coords = _lazy("neg", _coords(ndim).to(device))
    values = torch.ones(coords.shape[0], device=device)

    def sample():
        return SAMPLE[ndim](image, coords, interpolation="nearest")

    def insert():
        return INSERT[ndim](values, coords, torch.zeros_like(image))

    for fn in (sample, insert):
        ref = _assert_auto_matches_torch(fn)
        assert ref[0] == "ok"
        with use_backend("mojo"):
            _assert_same(ref[1], fn())


@pytest.mark.parametrize(
    "kind, dtype", [("conj", torch.complex64), ("neg", torch.float32)]
)
def test_insert_into_lazy_image_falls_back(kind, dtype):
    """In-place insertion through a lazy view: torch writes through the flag."""
    coords = _coords(2)
    values = _image(1, dtype)[: coords.shape[0]]

    def fn():
        image = _lazy(kind, _image(2, dtype, seed=3))
        return insert_into_image_2d(values, coords, image)

    ref = _assert_falls_back(fn, match="lazy conjugate / negative view")
    assert ref[0] == "ok"


def test_insert_with_lazy_weights_falls_back():
    coords = _coords(2)

    def fn():
        weights = _lazy("neg", torch.ones(SHAPES[2]))
        return insert_into_image_2d(
            torch.ones(coords.shape[0]), coords, torch.zeros(SHAPES[2]), weights
        )

    ref = _assert_falls_back(fn, match="lazy negative view")
    assert ref[0] == "ok"


def test_sample_conjugated_image_raises_like_torch():
    """torch cannot sample an unresolved conjugate; Mojo returned un-conjugated
    samples."""
    image = _lazy("conj", _image(2, torch.complex64))
    ref = _assert_falls_back(
        lambda: sample_image_2d(image, _coords(2)), match="lazy conjugate"
    )
    assert ref == ("raised", RuntimeError)


def test_sample_lazy_negative_image_matches_torch():
    image = _lazy("neg", _image(2))
    ref = _assert_falls_back(
        lambda: sample_image_2d(image, _coords(2)), match="negative view"
    )
    assert ref[0] == "ok"


@pytest.mark.parametrize("device", DEVICES)
def test_conjugated_cotangent_matches_torch(device):
    """A loss through `out.conj()` hands backward a lazily conjugated gradient."""
    coords = _coords(2).to(device)
    target = _image(1, torch.complex64, seed=5)[: coords.shape[0]].to(device)
    weight = _image(2, torch.complex64, seed=6).to(device)

    def sample_grad():
        image = _image(2, torch.complex64).to(device).requires_grad_(True)
        out = sample_image_2d(image, coords)
        (out.conj() * target).sum().real.backward()
        return image.grad

    def insert_grad():
        values = target.clone().requires_grad_(True)
        image = torch.zeros(SHAPES[2], dtype=torch.complex64, device=device)
        out, _ = insert_into_image_2d(values, coords, image)
        (out.conj() * weight).sum().real.backward()
        return values.grad

    for fn in (sample_grad, insert_grad):
        ref = _assert_auto_matches_torch(fn)
        assert ref[0] == "ok" and ref[1].imag.abs().sum() > 0
        with use_backend("mojo"):
            _assert_same(ref[1], fn())


# ---------------------------------------------------------------------------
# coordinate dtypes
# ---------------------------------------------------------------------------

_COORDINATE_DTYPES = [
    torch.float64,
    torch.float16,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.uint8,
    torch.bool,
]


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", _COORDINATE_DTYPES)
def test_sample_coordinate_dtypes_match_torch(ndim, dtype):
    """float64 coordinates raise in torch ("expected scalar type Float but found
    Double"); Mojo used to downcast them silently."""
    image = _image(ndim)
    coords = _coords(ndim).floor().to(dtype)  # integers: exact in every dtype

    for mode in SAMPLE_MODES[ndim]:

        def fn(mode=mode):
            return SAMPLE[ndim](image, coords, interpolation=mode)

        if dtype in (torch.int64, torch.int32):
            ref = _assert_auto_matches_torch(fn)
            assert ref[0] == "ok"
            with use_backend("mojo"):
                _assert_same(ref[1], fn())
        else:
            ref = _assert_falls_back(fn, match="coordinates dtype")
            if dtype.is_floating_point:
                assert ref == ("raised", RuntimeError)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", _COORDINATE_DTYPES)
def test_insert_coordinate_dtypes_match_torch(ndim, dtype):
    """Insertion casts coordinates to float32 on both paths: no fallback needed."""
    coords = (_coords(ndim) if dtype.is_floating_point else _coords(ndim).floor()).to(
        dtype
    )
    values = torch.ones(coords.shape[0])
    for mode in INSERT_MODES[ndim]:

        def fn(mode=mode):
            image = torch.zeros(SHAPES[ndim])
            return INSERT[ndim](values, coords, image, interpolation=mode)

        ref = _assert_auto_matches_torch(fn)
        assert ref[0] == "ok"
        with use_backend("mojo"):
            _assert_same(ref[1], fn())


# ---------------------------------------------------------------------------
# NaN / inf coordinates are outside the image: nothing is read or written for
# them. (`x < 0 or x > d - 1` is false for NaN, so they used to pass as inside
# and `Int(floor(NaN))` went into the index math.)
# ---------------------------------------------------------------------------

_NONFINITE = [float("nan"), float("inf"), float("-inf")]
_N_SERIAL = (40,)
_N_PARALLEL = (300, 250)  # enough samples for the partitioned CPU scatter


def _spoil(coords, ndim, bad):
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


def _ramp(t):
    return torch.linspace(-1, 1, t.numel(), device=t.device).reshape(t.shape)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", _NONFINITE)
def test_sample_nonfinite_coordinates(device, ndim, bad):
    image = _image(ndim, channels=2).to(device)
    coords, outside, mask = (
        t.to(device) for t in _spoil(_coords(ndim, n=_N_SERIAL), ndim, bad)
    )
    for mode in SAMPLE_MODES[ndim]:
        with use_backend("mojo"):
            out = SAMPLE[ndim](image, coords, interpolation=mode)
            expected = SAMPLE[ndim](image, outside, interpolation=mode)
        # exactly as if the coordinate were anywhere else outside the image
        assert torch.equal(out, expected), mode
        assert torch.count_nonzero(out[mask]) == 0
        with use_backend("torch"):
            ref = SAMPLE[ndim](image, coords, interpolation=mode)
        if mode in ("cubic", "bicubic"):
            # Known difference: grid_sample's bicubic propagates the NaN (and
            # turns inf into NaN), and the torch path's `samples *= 0` mask
            # cannot clear it. Mojo masks these samples to 0 like any other
            # outside coordinate; the valid samples agree.
            assert ref[mask].isnan().all()
            _assert_same(ref[~mask], out[~mask])
        elif (
            sys.platform == "darwin"
            and device == "cpu"
            and math.isnan(bad)
            and mode in ("linear", "bilinear")
        ):
            # The same for a NaN coordinate in macOS's CPU grid_sample, linear
            # and bilinear; elsewhere it returns 0.
            assert ref[mask].isnan().all()
            _assert_same(ref[~mask], out[~mask])
        else:
            _assert_same(ref, out)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", _NONFINITE)
@pytest.mark.parametrize("n", [_N_SERIAL, _N_PARALLEL])
def test_insert_nonfinite_coordinates_are_dropped(device, ndim, bad, n):
    """torch drops them; Mojo used to deposit the value at index 0 (nearest) or
    write NaN into image and weights (linear)."""
    coords, _, mask = (t.to(device) for t in _spoil(_coords(ndim, n=n), ndim, bad))
    values = torch.randn((*n, 2), generator=torch.Generator().manual_seed(2))
    values = values.to(device)
    for mode in INSERT_MODES[ndim]:
        results = {}
        for backend in ("torch", "mojo"):
            image = torch.zeros((2, *SHAPES[ndim]), device=device)
            with use_backend(backend):
                results[backend] = INSERT[ndim](
                    values, coords, image, interpolation=mode
                )
        for ref, out in zip(results["torch"], results["mojo"], strict=True):
            assert torch.isfinite(out).all()
            assert torch.allclose(ref, out, rtol=1e-3, atol=1e-3 * ref.abs().max())
        # the weights hold exactly the samples that were kept
        kept = torch.tensor(float((~mask).sum()))
        assert torch.isclose(results["mojo"][1].sum().cpu(), kept, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", _NONFINITE)
@pytest.mark.parametrize("n", [_N_SERIAL, _N_PARALLEL])
def test_sample_backward_nonfinite_coordinates(device, ndim, bad, n):
    """Gradients are those of a plainly-outside coordinate: none.

    Bicubic backward over a few thousand samples with one NaN used to abort
    the process on the CPU (the slab index of `Int(floor(NaN)) - 1` wrapped).
    The reference is the torch path at the same coordinates with -1 in place of
    the bad values: at the bad values themselves torch's gradient is NaN for
    bicubic, and its CPU grid_sample backward segfaults for 1D / 2D linear.
    """
    image = _image(ndim, channels=2).to(device)
    coords, outside, mask = (
        t.to(device) for t in _spoil(_coords(ndim, n=n), ndim, bad)
    )

    def grads(backend, crd, mode):
        img = image.clone().requires_grad_(True)
        crd = crd.clone().requires_grad_(True)
        with use_backend(backend):
            out = SAMPLE[ndim](img, crd, interpolation=mode)
        (out * _ramp(out)).sum().backward()
        return img.grad, crd.grad

    for mode in SAMPLE_MODES[ndim]:
        g_image, g_coords = grads("mojo", coords, mode)
        ref_image, ref_coords = grads("torch", outside, mode)
        assert torch.isfinite(g_image).all() and torch.isfinite(g_coords).all()
        assert torch.count_nonzero(g_coords[mask]) == 0
        scale = ref_image.abs().max()
        assert torch.allclose(g_image, ref_image, rtol=1e-3, atol=1e-3 * scale), mode
        if mode != "nearest":
            scale = ref_coords.abs().max()
            assert torch.allclose(g_coords, ref_coords, rtol=1e-3, atol=1e-3 * scale)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", _NONFINITE)
def test_insert_backward_nonfinite_coordinates(device, ndim, bad):
    """Dropped samples get zero gradient, as on the torch path."""
    coords, _, mask = (
        t.to(device) for t in _spoil(_coords(ndim, n=_N_SERIAL), ndim, bad)
    )
    target = _image(ndim, channels=2, seed=4).to(device)

    def grads(backend, mode):
        values = torch.ones((*_N_SERIAL, 2), device=device, requires_grad=True)
        crd = coords.clone().requires_grad_(True)
        image = torch.zeros((2, *SHAPES[ndim]), device=device)
        with use_backend(backend):
            out, weights = INSERT[ndim](values, crd, image, interpolation=mode)
        ((out * target).sum() + (weights * target[0]).sum()).backward()
        return values.grad, crd.grad

    for mode in INSERT_MODES[ndim]:
        ref_values, ref_coords = grads("torch", mode)
        g_values, g_coords = grads("mojo", mode)
        assert torch.count_nonzero(g_values[mask]) == 0
        _assert_same(ref_values, g_values)
        if mode != "nearest":
            assert torch.count_nonzero(g_coords[mask]) == 0
            assert torch.allclose(ref_coords, g_coords, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# nearest: round half to even, exactly, over the whole float32 range
# ---------------------------------------------------------------------------


def _rounding_probes(size):
    """Coordinates around every kind of rounding boundary below `size`."""
    probes = []
    for k in (0, 1, 2, 3, 6, 7, 2**20, 2**22 - 2, 2**22 - 1, 2**23 - 6, 2**23 - 5):
        centre = torch.tensor(k + 0.5)  # a tie: to k if k is even, else to k + 1
        probes += [centre, torch.nextafter(centre, centre - 1)]
        probes += [torch.nextafter(centre, centre + 1), torch.tensor(float(k))]
    # float32 holds only integers from 2**23 on; `floor(x + 0.5)` used to send
    # the odd ones to x + 1
    probes += [torch.tensor(float(2**23 + i)) for i in range(6)]
    coords = torch.stack(probes)
    assert coords.max() <= size - 1
    return coords


@pytest.mark.parametrize("device", DEVICES)
def test_nearest_rounds_half_to_even_like_torch_round(device):
    size = 2**23 + 8  # 32 MB: the smallest image with odd integer indices >= 2**23
    coords = _rounding_probes(size).to(device)
    expected = torch.round(coords).long()

    # sampling: an image holding its own indices (exact up to 2**24); no torch
    # reference, grid_sample's normalised coordinates are off by voxels out here
    image = torch.arange(size, dtype=torch.float32, device=device)
    with use_backend("mojo"):
        samples = sample_image_1d(image, coords, interpolation="nearest")
    assert torch.equal(samples.long(), expected)

    # insertion: the torch path rounds with torch.round and indexes exactly
    results = {}
    for backend in ("torch", "mojo"):
        with use_backend(backend):
            _, weights = insert_into_image_1d(
                torch.ones_like(coords),
                coords,
                torch.zeros(size, device=device),
                interpolation="nearest",
            )
        results[backend] = weights
    assert torch.equal(results["torch"], results["mojo"])
    assert torch.equal(
        results["mojo"].nonzero().flatten(), torch.unique(expected, sorted=True)
    )


# ---------------------------------------------------------------------------
# autograd bookkeeping of the in-place insertion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("given_weights", [True, False])
@pytest.mark.parametrize("grad_mode", [torch.enable_grad, torch.no_grad])
def test_untracked_insert_bumps_version_counters_like_torch(
    device, ndim, given_weights, grad_mode
):
    """The kernel writes through raw pointers; autograd must still be told."""
    coords = _coords(ndim).to(device)
    values = torch.ones(coords.shape[0], device=device)
    for mode in INSERT_MODES[ndim]:
        versions = {}
        for backend in ("torch", "mojo"):
            image = torch.zeros(SHAPES[ndim], device=device)
            weights = (
                torch.zeros(SHAPES[ndim], device=device) if given_weights else None
            )
            with use_backend(backend), grad_mode():
                out, out_weights = INSERT[ndim](
                    values, coords, image, weights, interpolation=mode
                )
            versions[backend] = (image._version, out._version, out_weights._version)
            if given_weights:
                assert weights._version == out_weights._version
        assert versions["mojo"] == versions["torch"] == (1, 1, 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stale", ["image", "weights"])
def test_insert_invalidates_graphs_that_saved_its_targets(device, stale):
    """A graph holding the image from before the insertion must not silently
    backpropagate through the inserted values."""
    coords = _coords(2).to(device)
    values = torch.ones(coords.shape[0], device=device)

    def fn():
        scale = torch.tensor(2.0, device=device, requires_grad=True)
        image = torch.ones(SHAPES[2], device=device)
        weights = torch.ones(SHAPES[2], device=device)
        loss = ((image if stale == "image" else weights) * scale).sum()
        insert_into_image_2d(values, coords, image, weights)
        loss.backward()
        return scale.grad

    match = "modified by an inplace operation"
    for backend in ("torch", "auto", "mojo"):
        with use_backend(backend), pytest.raises(RuntimeError, match=match):
            fn()


def test_insert_under_inference_mode():
    """Inference tensors have no version counter to bump."""
    coords = _coords(2)
    with torch.inference_mode(), use_backend("mojo"):
        image, weights = insert_into_image_2d(
            torch.ones(coords.shape[0]), coords, torch.zeros(SHAPES[2])
        )
    assert torch.isclose(weights.sum(), torch.tensor(float(coords.shape[0])))
    assert torch.isclose(image.sum(), weights.sum())


# ---------------------------------------------------------------------------
# torch.func transforms and forward-mode AD: left to the torch path
# ---------------------------------------------------------------------------


# torch's first `make_dual` loads its jvp decompositions through torch.jit.script,
# which torch >= 2.10 deprecates (and, on Python 3.14, warns is unsupported): not
# ours to fix, and an error under this package's `filterwarnings = error`
_ignore_jit_deprecation = pytest.mark.filterwarnings(
    "ignore:.torch.jit.script. is (deprecated|not supported):DeprecationWarning"
)


def _func_grad_sample_image():
    image, coords = _image(2), _coords(2)
    return torch.func.grad(lambda i: sample_image_2d(i, coords).sum())(image)


def _func_grad_sample_coordinates():
    image, coords = _image(2), _coords(2)
    return torch.func.grad(lambda c: sample_image_2d(image, c).sum())(coords)


def _func_grad_insert_values():
    target, coords = _image(2), _coords(2)

    def loss(values):
        image, _ = insert_into_image_2d(values, coords, torch.zeros(SHAPES[2]))
        return (image * target).sum()

    return torch.func.grad(loss)(torch.ones(coords.shape[0]))


def _vmap_sample_over_coordinates():
    image, coords = _image(2), _coords(2)
    batch = torch.stack([coords, coords + 0.25])
    return torch.func.vmap(lambda c: sample_image_2d(image, c))(batch)


def _vmap_with_unbatched_sample():
    image, coords = _image(2), _coords(2)
    return torch.func.vmap(lambda s: sample_image_2d(image, coords) * s)(torch.ones(3))


def _func_jvp_sample():
    image, coords = _image(2), _coords(2)
    return torch.func.jvp(
        lambda i: sample_image_2d(i, coords), (image,), (torch.ones_like(image),)
    )


@_ignore_jit_deprecation
@pytest.mark.parametrize(
    "fn",
    [
        _func_grad_sample_image,  # Mojo: "must override the setup_context ..."
        _func_grad_sample_coordinates,
        _func_grad_insert_values,
        _vmap_sample_over_coordinates,  # Mojo: "Cannot access data pointer ..."
        _vmap_with_unbatched_sample,
        _func_jvp_sample,
    ],
)
def test_torch_func_transforms_fall_back(fn):
    _assert_falls_back(fn, match="torch.func transform")


def _forward_ad_sample():
    image, coords = _image(2), _coords(2)
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(image, torch.ones_like(image))
        return forward_ad.unpack_dual(sample_image_2d(dual, coords)).tangent


def _forward_ad_insert(tangent_on):
    coords = _coords(2)
    values = torch.ones(coords.shape[0])
    with forward_ad.dual_level():
        if tangent_on == "values":
            values = forward_ad.make_dual(values, torch.ones_like(values))
        else:
            coords = forward_ad.make_dual(coords, torch.ones_like(coords))
        image, _ = insert_into_image_2d(values, coords, torch.zeros(SHAPES[2]))
        return forward_ad.unpack_dual(image).tangent


@_ignore_jit_deprecation
@pytest.mark.parametrize(
    "fn",
    [
        _forward_ad_sample,  # torch: NotImplementedError (grid_sampler)
        lambda: _forward_ad_insert("values"),
        lambda: _forward_ad_insert("coordinates"),
    ],
)
def test_forward_mode_tangents_fall_back(fn):
    """Mojo used to return the primal with tangent None."""
    ref = _assert_falls_back(fn, match="forward-mode AD tangent")
    assert ref[0] == "raised" or ref[1] is not None


def test_dual_level_without_tangents_stays_on_mojo():
    image, coords = _image(2), _coords(2)
    with forward_ad.dual_level(), use_backend("mojo"):
        out = sample_image_2d(image, coords)
    with use_backend("torch"):
        _assert_same(sample_image_2d(image, coords), out)


# ---------------------------------------------------------------------------
# what requires grad after an insertion, and which gradients exist
# ---------------------------------------------------------------------------

_REQUIRES_GRAD = [
    dict(zip(("values", "coords", "image", "weights"), flags, strict=True))
    for flags in itertools.product([False, True], repeat=4)
]


def _insert_graph(backend, device, ndim, mode, requires_grad, as_views):
    """Insert with the given inputs in the graph; returns what autograd made of it."""
    n = 12
    coords = _coords(ndim, n=(n,)).to(device).requires_grad_(requires_grad["coords"])
    values = torch.linspace(1, 2, n, device=device)
    values = values.requires_grad_(requires_grad["values"])
    shape = (2, *SHAPES[ndim]) if as_views else SHAPES[ndim]
    # non-leaf targets, so that the in-place insertion is legal
    image_leaf = torch.zeros(shape, device=device, requires_grad=requires_grad["image"])
    weights_leaf = torch.zeros(
        shape, device=device, requires_grad=requires_grad["weights"]
    )
    image, weights = image_leaf * 1.0, weights_leaf * 1.0
    if as_views:
        image, weights = image[1], weights[1]
    with use_backend(backend):
        out, out_weights = INSERT[ndim](values, coords, image, weights, mode)
    flags = (out.requires_grad, out_weights.requires_grad)
    versions = (image._version, weights._version)
    loss = (out * _ramp(out)).sum() + (out_weights * _ramp(out_weights) ** 2).sum()
    if loss.requires_grad:
        loss.backward()
    grads = (values.grad, coords.grad, image_leaf.grad, weights_leaf.grad)
    return flags, versions, grads


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    "requires_grad",
    _REQUIRES_GRAD,
    ids=lambda d: "".join(k[0] if v else "-" for k, v in d.items()),
)
@pytest.mark.parametrize("as_views", [False, True])
def test_insert_autograd_matches_torch(device, ndim, requires_grad, as_views):
    """Same `requires_grad` on the outputs and the same gradients -- or None.

    Mojo used to return zeros for `coordinates.grad` after a nearest insertion
    (torch: None), and weights that require grad whenever any input did.
    """
    for mode in INSERT_MODES[ndim]:
        ref = _insert_graph("torch", device, ndim, mode, requires_grad, as_views)
        out = _insert_graph("mojo", device, ndim, mode, requires_grad, as_views)
        assert out[0] == ref[0], (mode, "requires_grad of (image, weights)")
        assert out[1] == ref[1], (mode, "versions of (image, weights)")
        for name, g_ref, g in zip(
            ("values", "coords", "image", "weights"), ref[2], out[2], strict=True
        ):
            assert (g is None) == (g_ref is None), (mode, name)
            if g is not None:
                scale = g_ref.abs().max().clamp(min=1.0)
                assert torch.allclose(g, g_ref, rtol=1e-3, atol=1e-3 * scale), name


@pytest.mark.parametrize("leaf", ["image", "weights"])
def test_insert_into_leaf_that_requires_grad_raises_before_writing(leaf):
    """torch refuses the in-place update up front; Mojo used to run the kernel
    first and let autograd object afterwards, leaving the leaf modified."""
    coords = _coords(2)
    values = torch.ones(coords.shape[0])
    for backend in ("torch", "auto"):
        image = torch.zeros(SHAPES[2], requires_grad=leaf == "image")
        weights = torch.zeros(SHAPES[2], requires_grad=leaf == "weights")
        with use_backend(backend), pytest.raises(RuntimeError, match="leaf Variable"):
            insert_into_image_2d(values, coords, image, weights)
        assert torch.count_nonzero(weights) == 0
        if leaf == "image":
            assert torch.count_nonzero(image) == 0
    with use_backend("mojo"), pytest.raises(RuntimeError, match="leaf that requires"):
        insert_into_image_2d(values, coords, image, weights)


# ---------------------------------------------------------------------------
# higher-order gradients: the Mojo kernels are differentiable once, and say so
# ---------------------------------------------------------------------------

_ONLY_ONCE = "differentiable only once"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("wrt", ["coords", "image"])
def test_sample_double_backward_raises(device, wrt):
    """Second-order terms used to be dropped without a word (the backward
    kernels' outputs entered the graph as constants). torch raises here too:
    grid_sample's backward has no derivative."""
    for backend, match in (("torch", "not implemented"), ("mojo", _ONLY_ONCE)):
        image = _image(2).to(device).requires_grad_(True)
        coords = _coords(2).to(device).requires_grad_(True)
        with use_backend(backend):
            out = sample_image_2d(image, coords)
        target = coords if wrt == "coords" else image
        (g,) = torch.autograd.grad((out**2).sum(), target, create_graph=True)
        assert g.requires_grad
        # mixed with a term that does have a graph, the missing one would go
        # unnoticed -- unless backpropagating through `g` raises
        loss = (g**2).sum() + (image**2).sum()
        with pytest.raises(RuntimeError, match=match):
            loss.backward()


@pytest.mark.parametrize("device", DEVICES)
def test_insert_double_backward_raises_on_mojo(device):
    """The torch insertion is twice differentiable; Mojo must not pretend to be."""
    target = _image(2, seed=3).to(device)

    def penalty(backend):
        values = torch.ones(8, device=device, requires_grad=True)
        coords = _coords(2).to(device).requires_grad_(True)
        with use_backend(backend):
            image, _ = insert_into_image_2d(
                values, coords, torch.zeros(SHAPES[2], device=device)
            )
        (g,) = torch.autograd.grad((image * target).sum(), coords, create_graph=True)
        (g**2).sum().backward()
        return values.grad

    assert penalty("torch").abs().sum() > 0  # a real second-order term exists
    with pytest.raises(RuntimeError, match=_ONLY_ONCE):
        penalty("mojo")


@pytest.mark.parametrize("device", DEVICES)
def test_create_graph_first_order_gradients_are_unchanged(device):
    """`create_graph=True` by itself is fine: only a second pass through raises."""
    image = _image(2).to(device).requires_grad_(True)
    coords = _coords(2).to(device).requires_grad_(True)
    with use_backend("mojo"):
        out = sample_image_2d(image, coords)
    plain = torch.autograd.grad(out.sum(), (image, coords), retain_graph=True)
    graphed = torch.autograd.grad(out.sum(), (image, coords), create_graph=True)
    for a, b in zip(plain, graphed, strict=True):
        assert torch.equal(a, b.detach())


@pytest.mark.parametrize("device", DEVICES)
def test_second_order_through_the_insertion_output_matches_torch(device):
    """An insertion is linear in its image: a higher-order gradient that only
    passes through that identity (and through the forward output) is exact,
    and is not caught by the guard."""
    coords = _coords(2).to(device)

    def second_order(backend):
        base = _image(2, seed=8).to(device).requires_grad_(True)
        values = torch.linspace(1, 2, 8, device=device).requires_grad_(True)
        with use_backend(backend):
            out, _ = insert_into_image_2d(values, coords, base * 1.0)
        (g,) = torch.autograd.grad((out**3).sum(), base, create_graph=True)
        g.sum().backward()
        return base.grad, values.grad

    for ref, out in zip(second_order("torch"), second_order("mojo"), strict=True):
        assert torch.allclose(ref, out, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# The multi-threaded CPU scatter. It is only used for targets too large to
# stay in cache (image + weights > 16 MiB) -- into a small image the serial
# loop is faster -- so these tests need big images to reach it.
# ---------------------------------------------------------------------------

_BIG = {1: (2_300_000,), 2: (1500, 1500), 3: (130, 130, 130)}  # > 2**21 voxels
_N_BIG = 75_000  # several workers' worth of samples


def _big_coords(ndim, n=_N_BIG, seed=1):
    """Random coordinates over a `_BIG` image, a few outside, none on a .5 tie."""
    g = torch.Generator().manual_seed(seed)
    extents = torch.tensor(_BIG[ndim], dtype=torch.float32) - 1
    c = torch.rand((n, ndim), generator=g) * (extents * 1.1) - extents * 0.05
    c = c.floor() + 0.1 + 0.3 * (c - c.floor())
    return c.squeeze(-1) if ndim == 1 else c


needs_two_threads = pytest.mark.skipif(
    torch.get_num_threads() < 2, reason="needs two torch threads"
)


@needs_two_threads
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", [None, *_NONFINITE])
def test_partitioned_insert_matches_torch(ndim, bad):
    """... also with NaN / inf coordinates, which used to index the slab
    histogram out of bounds."""
    coords = _big_coords(ndim)
    if bad is not None:
        coords, _, _ = _spoil(coords, ndim, bad)
    values = torch.randn(_N_BIG, generator=torch.Generator().manual_seed(2))
    for mode in INSERT_MODES[ndim]:
        results = {}
        for backend in ("torch", "mojo"):
            with use_backend(backend):
                results[backend] = INSERT[ndim](
                    values, coords, torch.zeros(_BIG[ndim]), interpolation=mode
                )
        for ref, out in zip(results["torch"], results["mojo"], strict=True):
            assert torch.allclose(ref, out, rtol=1e-4, atol=1e-5), mode


@needs_two_threads
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("bad", [None, *_NONFINITE])
def test_partitioned_image_gradient_matches_serial(num_threads, ndim, bad):
    """The scatter of a sample's backward (complex: 2 floats per voxel written).

    With a NaN coordinate this aborted the process for bicubic. The reference
    is the single-threaded kernel (itself compared with torch on small images
    elsewhere) at the same coordinates with -1 in place of the bad values:
    torch's grid_sample is no reference on images this large, its normalised
    float32 coordinates are off by a good fraction of a voxel.
    """
    coords = outside = _big_coords(ndim)
    if bad is not None:
        coords, outside, _ = _spoil(coords, ndim, bad)
    weight = torch.randn(_N_BIG, generator=torch.Generator().manual_seed(2))
    g = torch.Generator().manual_seed(3)
    image = torch.complex(torch.randn(_BIG[ndim], generator=g), torch.zeros(_BIG[ndim]))

    def grads(crd, mode):
        img = image.clone().requires_grad_(True)
        crd = crd.clone().requires_grad_(True)
        with use_backend("mojo"):
            out = SAMPLE[ndim](img, crd, interpolation=mode)
        (out.real * weight + 2 * out.imag).sum().backward()
        return img.grad, crd.grad

    all_threads = torch.get_num_threads()
    for mode in SAMPLE_MODES[ndim]:
        g_image, g_coords = grads(coords, mode)
        num_threads(1)
        ref_image, ref_coords = grads(outside, mode)
        num_threads(all_threads)
        assert ref_image.abs().sum() > 0
        assert torch.allclose(g_image, ref_image, rtol=1e-4, atol=1e-5), mode
        assert torch.allclose(g_coords, ref_coords, rtol=1e-4, atol=1e-5), mode


# ---------------------------------------------------------------------------
# torch.use_deterministic_algorithms: GPU scatters (atomic adds) are not
# ---------------------------------------------------------------------------

_MOJO_CUDA = pytest.mark.skipif("cuda" not in DEVICES, reason="needs Mojo on CUDA")
_N_SCATTER = 200_000  # enough collisions per voxel for the add order to matter


@contextlib.contextmanager
def _deterministic_algorithms(warn_only=False):
    enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=was_warn_only)


def _scatter_inputs(device):
    g = torch.Generator().manual_seed(0)
    coords = torch.rand(_N_SCATTER, 3, generator=g) * (torch.tensor(SHAPES[3]) - 1)
    values = torch.randn(_N_SCATTER, generator=g)
    return coords.to(device), values.to(device)


def _bitwise_repeatable(fn, repeats=5):
    first = fn()
    return all(torch.equal(first, fn()) for _ in range(repeats - 1))


def test_cpu_scatter_is_bitwise_repeatable():
    """The claim the dispatch relies on: the CPU scatter adds in a fixed order,
    so it needs no fallback under the deterministic flag. Checked on the
    multi-threaded (slab-partitioned) path, see `_BIG`."""
    coords = _big_coords(3, n=300_000)  # ~1 sample per voxel: sums of several terms
    values = torch.randn(coords.shape[0], generator=torch.Generator().manual_seed(1))

    def insert(mode):
        image = torch.zeros(_BIG[3])
        return insert_into_image_3d(values, coords, image, interpolation=mode)[0]

    def image_gradient():
        image = torch.zeros(_BIG[3], dtype=torch.complex64, requires_grad=True)
        (sample_image_3d(image, coords).real * values).sum().backward()
        return image.grad

    with use_backend("mojo"), _deterministic_algorithms():
        assert _bitwise_repeatable(lambda: insert("nearest"))
        assert _bitwise_repeatable(lambda: insert("trilinear"))
        assert _bitwise_repeatable(image_gradient)


@_MOJO_CUDA
def test_deterministic_flag_sends_gpu_insertion_to_torch():
    """Mojo's GPU insertion differs in the low bits from run to run and used to
    ignore the flag; torch's index_put_ honours it."""
    coords, values = _scatter_inputs("cuda")

    def fn():
        image = torch.zeros(SHAPES[3], device="cuda")
        return insert_into_image_3d(values, coords, image)[0]

    with _deterministic_algorithms():
        _assert_falls_back(fn, match="GPU insertion is not deterministic")
        with use_backend("auto"):
            assert _bitwise_repeatable(fn)
    with use_backend("mojo"):  # flag off: Mojo again
        fn()


@_MOJO_CUDA
def test_deterministic_flag_sends_gpu_image_gradient_to_torch():
    coords, values = _scatter_inputs("cuda")

    def forward():
        image = _image(3).cuda().requires_grad_(True)
        return (sample_image_3d(image, coords) * values).sum()

    with _deterministic_algorithms():
        with use_backend("mojo"), pytest.raises(RuntimeError, match="not determinis"):
            forward()
        # torch has no deterministic grid_sample backward on CUDA: it raises,
        # and so does "auto" now, with the same error
        for backend in ("torch", "auto"):
            with use_backend(backend):
                loss = forward()
            with pytest.raises(RuntimeError, match="grid_sampler_3d_backward_cuda"):
                loss.backward()
        # nothing scatters without an image gradient: still Mojo
        with use_backend("mojo"):
            sample_image_3d(_image(3).cuda(), coords)
            crd = coords.clone().requires_grad_(True)
            sample_image_3d(_image(3).cuda(), crd).sum().backward()
            assert crd.grad is not None


@_MOJO_CUDA
@pytest.mark.parametrize("warn_only", [False, True])
def test_deterministic_flag_set_between_forward_and_backward(warn_only):
    coords, values = _scatter_inputs("cuda")
    image = _image(3).cuda().requires_grad_(True)
    with use_backend("mojo"):
        loss = (sample_image_3d(image, coords) * values).sum()
    expected = pytest.warns if warn_only else pytest.raises
    error = UserWarning if warn_only else RuntimeError
    with _deterministic_algorithms(warn_only), expected(error, match="determinis"):
        loss.backward()


# ---------------------------------------------------------------------------
# CPU threading: torch.set_num_threads() governs the Mojo kernels, and small
# launches stay on the calling thread
# ---------------------------------------------------------------------------


@pytest.fixture
def num_threads():
    """Set torch's intra-op thread count for one test."""
    before = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(before)


def _cpu_time_split(fn, seconds=0.25):
    """CPU seconds spent in `fn()` calls: (by the calling thread, by all others)."""
    fn()
    time.sleep(0.05)  # let pool workers woken by earlier launches go back to sleep
    process, thread = time.process_time(), time.thread_time()
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        fn()
    thread = time.thread_time() - thread
    return thread, time.process_time() - process - thread


def _threading_workloads(n, shape=_BIG[3]):
    g = torch.Generator().manual_seed(0)
    volume = torch.rand(shape, generator=g)
    coords = torch.rand(n, 3, generator=g) * (shape[0] - 1)
    values = torch.rand(n, generator=g)
    target, weights = torch.zeros(shape), torch.zeros(shape)
    complex_volume = torch.complex(volume, volume)
    cotangent = torch.complex(values, values)

    def image_gradient():
        # the backward kernel itself: through autograd, torch's own (threaded)
        # operators around it would be measured too
        _ops.sample_backward(
            complex_volume,
            coords,
            cotangent,
            ndim=3,
            interp=1,  # linear
            need_grad_image=True,
            need_grad_coords=False,
        )

    return {
        "sample": lambda: sample_image_3d(volume, coords),
        "insert": lambda: insert_into_image_3d(values, coords, target, weights),
        "image_gradient": image_gradient,
    }


_WORKLOADS = ["sample", "insert", "image_gradient"]
# small enough that torch's own operators on it (zero fills) stay single-threaded
_SMALL_VOLUME = (24, 24, 24)


@pytest.mark.parametrize("workload", _WORKLOADS)
def test_one_torch_thread_means_one_thread(num_threads, workload):
    """With torch.set_num_threads(1) the kernels used to keep ~4 cores busy."""
    num_threads(1)
    fn = _threading_workloads(400_000)[workload]
    with use_backend("mojo"):
        own, others = _cpu_time_split(fn)
    assert others < 0.2 * own, (own, others)


@pytest.mark.parametrize("workload", _WORKLOADS)
def test_small_launches_stay_on_the_calling_thread(workload):
    """A few thousand samples are not worth waking the thread pool for: 12
    processes doing so on 12 cores ran ~9x slower than serial ones."""
    fn = _threading_workloads(3000, shape=_SMALL_VOLUME)[workload]
    with use_backend("mojo"):
        own, others = _cpu_time_split(fn)
    assert others < 0.2 * own, (own, others)


@needs_two_threads
@pytest.mark.parametrize("workload", ["sample", "insert"])
def test_large_launches_use_the_thread_pool(workload):
    # (not the image gradient: it allocates a zero-filled volume, which torch
    # itself does on many threads -- the check could pass without Mojo's pool)
    fn = _threading_workloads(400_000)[workload]
    with use_backend("mojo"):
        own, others = _cpu_time_split(fn)
    assert others > own, (own, others)


@pytest.mark.parametrize("workload", ["insert", "image_gradient"])
def test_scatter_into_a_cached_image_stays_serial(workload):
    """Into an image that fits in cache the serial loop beats the partitioned
    scatter (measured 1.3-2x for 2-8 workers), so it is used for this `n`."""
    fn = _threading_workloads(400_000, shape=_SMALL_VOLUME)[workload]
    with use_backend("mojo"):
        own, others = _cpu_time_split(fn)
    assert others < 0.2 * own, (own, others)


def test_kernel_params_carry_torch_thread_count(num_threads):
    image, coords = torch.zeros(4, 4), torch.zeros(3, 2)
    for threads in (1, 2, 3):
        num_threads(threads)
        assert _ops._params(image, coords, 2, 1).threads == threads


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("threads", [1, 2, 5])
def test_results_do_not_depend_on_thread_count(num_threads, ndim, threads):
    """Serial, two-worker and several-worker launches of the same problem."""
    coords = _big_coords(ndim)
    values = torch.randn(_N_BIG, generator=torch.Generator().manual_seed(3))
    g = torch.Generator().manual_seed(4)
    image = torch.complex(torch.randn(_BIG[ndim], generator=g), torch.zeros(_BIG[ndim]))

    def run():
        results = []
        for mode in SAMPLE_MODES[ndim]:
            img = image.clone().requires_grad_(True)
            out = SAMPLE[ndim](img, coords, interpolation=mode)
            (out.real * values).sum().backward()
            results += [out.detach(), img.grad]
        for mode in INSERT_MODES[ndim]:
            target = torch.zeros(_BIG[ndim])
            results += INSERT[ndim](values, coords, target, interpolation=mode)
        return results

    with use_backend("mojo"):
        reference = run()  # at the default thread count
        num_threads(threads)
        for ref, out in zip(reference, run(), strict=True):
            assert torch.allclose(ref, out, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# known numerical differences between the backends, pinned so that a change
# is noticed (the comparisons above steer clear of both)
#
# - Nearest sampling at an exact .5 tie (not pinned): Mojo rounds half to even
#   exactly, while grid_sample rounds a normalised float32 coordinate, which
#   need not land on the tie any more. The tests here avoid .5 fractions.
# - The coordinate gradient of a linear insertion at an exactly-integer
#   coordinate, below.
# ---------------------------------------------------------------------------


def test_known_difference_insert_coordinate_gradient_at_integer_coordinates():
    """At an integer coordinate torch's floor and ceil corners coincide and their
    weight derivatives (-1 and +1) cancel: gradient 0. Mojo's corners are floor
    and floor + 1, which gives the one-sided (right) derivative there -- the
    limit of the gradient from above. Off the integers the two agree."""
    ramp = torch.arange(8.0) ** 2
    values = torch.tensor([1.0, 2.0, 1.0])
    grads = {}
    for backend in ("torch", "mojo"):
        coords = torch.tensor([3.0, 5.0, 2.5], requires_grad=True)
        with use_backend(backend):
            image, _ = insert_into_image_1d(values, coords, torch.zeros(8))
        (image * ramp).sum().backward()
        grads[backend] = coords.grad
    assert grads["torch"].tolist() == [0.0, 0.0, 5.0]
    # value * (ramp[i + 1] - ramp[i]) at the integers
    assert grads["mojo"].tolist() == [7.0, 22.0, 5.0]
