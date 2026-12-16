"""When the auto backend runs torch, and the mojo backend raises instead.

The Mojo path must be a drop-in for the torch path -- or step aside. Each
test runs the public function under ``use_backend("reference")`` and under
``"auto"`` and requires the same outcome: the same values, or the same
exception type. Where ``"auto"`` gets there by falling back to torch,
``use_backend("mojo")`` must raise a ``RuntimeError`` naming the reason.
"""

import pytest
import torch
from _interpolation_cases import (
    INSERT,
    INSERT_MODES,
    MOJO,
    SAMPLE,
    SAMPLE_MODES,
    SHAPES,
    TORCH_DEVICES,
    assert_auto_matches_torch,
    assert_falls_back,
    assert_same,
    bitwise_repeatable,
    close,
    deterministic_algorithms,
    inside_coords,
    random_image,
    requires_mojo,
    spilling_coords,
)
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

pytestmark = requires_mojo


ALL_NAMES = ["nearest", "linear", "bilinear", "trilinear", "cubic", "bicubic", "foo"]


# ---------------------------------------------------------------------------
# interpolation names: each function takes exactly the names it documents
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("name", ALL_NAMES)
def test_sample_interpolation_names_match_torch(ndim, name):
    """Names of another rank used to be accepted by Mojo where torch raises."""
    image, coords = random_image(ndim), inside_coords(ndim)

    def fn():
        return SAMPLE[ndim](image, coords, interpolation=name)

    if name in SAMPLE_MODES[ndim]:
        ref = assert_auto_matches_torch(fn)
        assert ref[0] == "ok"
        with use_backend("mojo"):
            assert_same(ref[1], fn())
    else:
        # most raise in torch; a few undocumented aliases work there (e.g.
        # "bilinear" for a 3D sample) and must keep working through the fallback
        assert_falls_back(fn, match="interpolation")


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("name", ALL_NAMES)
@pytest.mark.parametrize("backend", ["reference", "auto", "mojo"])
def test_insert_interpolation_names(ndim, name, backend):
    """Unknown names raise: torch used to return the image untouched, Mojo to
    insert with whatever kind the name meant for another rank."""
    coords = inside_coords(ndim)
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
# dtypes the kernels don't take
# ---------------------------------------------------------------------------


def test_unsupported_dtype_falls_back_in_auto_and_raises_in_mojo():
    image = torch.rand(19, 23, dtype=torch.float64)
    coords = spilling_coords(2).double()
    warns = pytest.warns(tii.MojoSlowCallWarning, match=r"image\.float\(\)")
    with use_backend("auto"), warns as warned:
        out = sample_image_2d(image, coords)
        sample_image_2d(image, coords)
    assert len(warned) == 1  # once per reason
    assert "torch-image-interpolation ran a call" in str(warned[0].message)
    assert warned[0].filename == __file__  # points at the user's call
    with use_backend("reference"):
        ref = sample_image_2d(image, coords)
    assert torch.equal(out, ref) and out.dtype == torch.float64
    with use_backend("mojo"), pytest.raises(RuntimeError, match="float32"):
        sample_image_2d(image, coords)


def test_strict_raises_for_an_unsupported_dtype(monkeypatch):
    monkeypatch.setenv("TEAMTOMO_MOJO_STRICT", "1")
    image = torch.rand(19, 23, dtype=torch.float64)
    with pytest.raises(tii.MojoFallbackError, match="float64"):
        sample_image_2d(image, spilling_coords(2).double())


def test_float64_weights_fall_back_to_torch():
    image = torch.rand(4, 4)
    coords = spilling_coords(2, n=(3,), spill=0.0)
    weights = torch.zeros(4, 4, dtype=torch.float64)
    with use_backend("auto"):
        _, w = insert_into_image_2d(torch.ones(3), coords, image, weights=weights)
    assert w.dtype == torch.float64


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
    image = random_image(ndim)
    coords = inside_coords(ndim).floor().to(dtype)  # integers: exact in every dtype

    for mode in SAMPLE_MODES[ndim]:

        def fn(mode=mode):
            return SAMPLE[ndim](image, coords, interpolation=mode)

        if dtype in (torch.int64, torch.int32):
            ref = assert_auto_matches_torch(fn)
            assert ref[0] == "ok"
            with use_backend("mojo"):
                assert_same(ref[1], fn())
        else:
            ref = assert_falls_back(fn, match="coordinates dtype")
            if dtype.is_floating_point:
                assert ref == ("raised", RuntimeError)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", _COORDINATE_DTYPES)
def test_insert_coordinate_dtypes_match_torch(ndim, dtype):
    """Insertion casts coordinates to float32 on both paths: no fallback needed."""
    coords = (
        inside_coords(ndim) if dtype.is_floating_point else inside_coords(ndim).floor()
    ).to(dtype)
    values = torch.ones(coords.shape[0])
    for mode in INSERT_MODES[ndim]:

        def fn(mode=mode):
            image = torch.zeros(SHAPES[ndim])
            return INSERT[ndim](values, coords, image, interpolation=mode)

        ref = assert_auto_matches_torch(fn)
        assert ref[0] == "ok"
        with use_backend("mojo"):
            assert_same(ref[1], fn())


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
    coords = inside_coords(2, n=(6,))
    return insert(torch.ones(6, 1), coords, torch.zeros(4, *SHAPES[2]))


def _too_few_value_channels():
    coords = inside_coords(3, n=(6,))
    return insert_into_image_3d(torch.ones(6, 2), coords, torch.zeros(4, *SHAPES[3]))


def _single_channel_values_into_multichannel_image_1d():
    coords = inside_coords(1, n=(6,))
    return insert_into_image_1d(torch.ones(6, 1), coords, torch.zeros(4, *SHAPES[1]))


def _insert_into_image_with_batch_dimension():
    # torch: einops error. Mojo used to treat it as a single (h, w) image.
    coords = inside_coords(2, n=(6,))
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
    assert_falls_back(fn, match=match)


def test_scalar_coordinate_samples_a_1d_image():
    """A 0-d coordinate is a valid 1D batch: `(...)` is `()`."""
    image = random_image(1)
    ref = assert_auto_matches_torch(lambda: sample_image_1d(image, torch.tensor(2.3)))
    assert ref[0] == "ok" and ref[1].shape == ()
    with use_backend("mojo"):
        assert_same(ref[1], sample_image_1d(image, torch.tensor(2.3)))


@_CUDA
@pytest.mark.parametrize("stray", ["values", "weights", "coordinates"])
def test_insert_tensor_on_another_device_falls_back(stray):
    """torch raises a device-mismatch error; Mojo dereferenced the CPU pointer
    on the GPU (SIGSEGV for values) or "worked" by accident (weights)."""
    tensors = {
        "values": torch.ones(6, device="cuda"),
        "coordinates": inside_coords(2, n=(6,)).cuda(),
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

    ref = assert_falls_back(fn, match="same device")
    assert ref[0] == "raised"


@_CUDA
def test_sample_coordinates_on_another_device_fall_back():
    image = random_image(2).cuda()
    ref = assert_falls_back(
        lambda: sample_image_2d(image, inside_coords(2)), match="same device"
    )
    assert ref[0] == "raised"


@MOJO.requires("mps")
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_mps_runs_the_mojo_kernels(ndim):
    """``auto`` takes the Metal kernels, as ``mojo`` does (which would raise if
    it couldn't), and matches the reference backend on the CPU.

    In 1D and 2D that is also what lets ``auto`` sample on MPS at all: torch's
    own path (grid_sample's border padding) doesn't run there.
    """
    image = random_image(ndim, torch.float32, 2)
    coords = spilling_coords(ndim, n=(40, 30))
    assert tii.mojo_available("mps")
    with use_backend("mojo"):
        out = SAMPLE[ndim](image.to("mps"), coords.to("mps"))
    with use_backend("auto"):
        auto = SAMPLE[ndim](image.to("mps"), coords.to("mps"))
    with use_backend("reference"):
        ref = SAMPLE[ndim](image, coords)
    assert out.device.type == "mps"
    assert torch.equal(auto.cpu(), out.cpu())
    close(ref, out.cpu())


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


@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    "kind, dtype", [("conj", torch.complex64), ("neg", torch.float32)]
)
def test_insert_lazy_values_match_torch(device, ndim, kind, dtype):
    """`insert(values.conj(), ...)` used to insert the un-conjugated values."""
    coords = inside_coords(ndim).to(device)
    values = _lazy(kind, random_image(1, dtype)[: coords.shape[0]].to(device))
    for mode in INSERT_MODES[ndim]:

        def fn(mode=mode):
            image = torch.zeros(SHAPES[ndim], dtype=dtype, device=device)
            return INSERT[ndim](values, coords, image, interpolation=mode)

        ref = assert_auto_matches_torch(fn)
        assert ref[0] == "ok" and ref[1][0].abs().sum() > 0
        with use_backend("mojo"):  # served by the kernels, not by a fallback
            assert_same(ref[1], fn())


@pytest.mark.parametrize("device", TORCH_DEVICES)
@pytest.mark.parametrize("ndim", [2, 3])
def test_lazy_negative_coordinates_match_torch(device, ndim):
    image = random_image(ndim).to(device)
    coords = _lazy("neg", inside_coords(ndim).to(device))
    values = torch.ones(coords.shape[0], device=device)

    def sample():
        return SAMPLE[ndim](image, coords, interpolation="nearest")

    def insert():
        return INSERT[ndim](values, coords, torch.zeros_like(image))

    for fn in (sample, insert):
        ref = assert_auto_matches_torch(fn)
        assert ref[0] == "ok"
        with use_backend("mojo"):
            assert_same(ref[1], fn())


@pytest.mark.parametrize(
    "kind, dtype", [("conj", torch.complex64), ("neg", torch.float32)]
)
def test_insert_into_lazy_image_falls_back(kind, dtype):
    """In-place insertion through a lazy view: torch writes through the flag."""
    coords = inside_coords(2)
    values = random_image(1, dtype)[: coords.shape[0]]

    def fn():
        image = _lazy(kind, random_image(2, dtype, seed=3))
        return insert_into_image_2d(values, coords, image)

    ref = assert_falls_back(fn, match="lazy conjugate / negative view")
    assert ref[0] == "ok"


def test_insert_with_lazy_weights_falls_back():
    coords = inside_coords(2)

    def fn():
        weights = _lazy("neg", torch.ones(SHAPES[2]))
        return insert_into_image_2d(
            torch.ones(coords.shape[0]), coords, torch.zeros(SHAPES[2]), weights
        )

    ref = assert_falls_back(fn, match="lazy negative view")
    assert ref[0] == "ok"


def test_sample_conjugated_image_raises_like_torch():
    """torch cannot sample an unresolved conjugate; Mojo returned un-conjugated
    samples."""
    image = _lazy("conj", random_image(2, torch.complex64))
    ref = assert_falls_back(
        lambda: sample_image_2d(image, inside_coords(2)), match="lazy conjugate"
    )
    assert ref == ("raised", RuntimeError)


def test_sample_lazy_negative_image_matches_torch():
    image = _lazy("neg", random_image(2))
    ref = assert_falls_back(
        lambda: sample_image_2d(image, inside_coords(2)), match="negative view"
    )
    assert ref[0] == "ok"


@pytest.mark.parametrize("device", TORCH_DEVICES)
def test_conjugated_cotangent_matches_torch(device):
    """A loss through `out.conj()` hands backward a lazily conjugated gradient."""
    coords = inside_coords(2).to(device)
    target = random_image(1, torch.complex64, seed=5)[: coords.shape[0]].to(device)
    weight = random_image(2, torch.complex64, seed=6).to(device)

    def sample_grad():
        image = random_image(2, torch.complex64).to(device).requires_grad_(True)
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
        ref = assert_auto_matches_torch(fn)
        assert ref[0] == "ok" and ref[1].imag.abs().sum() > 0
        with use_backend("mojo"):
            assert_same(ref[1], fn())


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
    image, coords = random_image(2), inside_coords(2)
    return torch.func.grad(lambda i: sample_image_2d(i, coords).sum())(image)


def _func_grad_sample_coordinates():
    image, coords = random_image(2), inside_coords(2)
    return torch.func.grad(lambda c: sample_image_2d(image, c).sum())(coords)


def _func_grad_insert_values():
    target, coords = random_image(2), inside_coords(2)

    def loss(values):
        image, _ = insert_into_image_2d(values, coords, torch.zeros(SHAPES[2]))
        return (image * target).sum()

    return torch.func.grad(loss)(torch.ones(coords.shape[0]))


def _vmap_sample_over_coordinates():
    image, coords = random_image(2), inside_coords(2)
    batch = torch.stack([coords, coords + 0.25])
    return torch.func.vmap(lambda c: sample_image_2d(image, c))(batch)


def _vmap_with_unbatched_sample():
    image, coords = random_image(2), inside_coords(2)
    return torch.func.vmap(lambda s: sample_image_2d(image, coords) * s)(torch.ones(3))


def _func_jvp_sample():
    image, coords = random_image(2), inside_coords(2)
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
    assert_falls_back(fn, match="torch.func transform")


def _forward_ad_sample():
    image, coords = random_image(2), inside_coords(2)
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(image, torch.ones_like(image))
        return forward_ad.unpack_dual(sample_image_2d(dual, coords)).tangent


def _forward_ad_insert(tangent_on):
    coords = inside_coords(2)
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
    ref = assert_falls_back(fn, match="forward-mode AD tangent")
    assert ref[0] == "raised" or ref[1] is not None


def test_dual_level_without_tangents_stays_on_mojo():
    image, coords = random_image(2), inside_coords(2)
    with forward_ad.dual_level(), use_backend("mojo"):
        out = sample_image_2d(image, coords)
    with use_backend("reference"):
        assert_same(sample_image_2d(image, coords), out)


# ---------------------------------------------------------------------------
# torch.use_deterministic_algorithms: GPU scatters (atomic adds) are not
# ---------------------------------------------------------------------------


_MOJO_CUDA = MOJO.requires("cuda")


_N_SCATTER = 200_000  # enough collisions per voxel for the add order to matter


def _scatter_inputs(device):
    g = torch.Generator().manual_seed(0)
    coords = torch.rand(_N_SCATTER, 3, generator=g) * (torch.tensor(SHAPES[3]) - 1)
    values = torch.randn(_N_SCATTER, generator=g)
    return coords.to(device), values.to(device)


@_MOJO_CUDA
def test_deterministic_flag_sends_gpu_insertion_to_torch():
    """Mojo's GPU insertion differs in the low bits from run to run and used to
    ignore the flag; torch's index_put_ honours it."""
    coords, values = _scatter_inputs("cuda")

    def fn():
        image = torch.zeros(SHAPES[3], device="cuda")
        return insert_into_image_3d(values, coords, image)[0]

    with deterministic_algorithms():
        assert_falls_back(fn, match="GPU insertion is not deterministic")
        with use_backend("auto"):
            assert bitwise_repeatable(fn)
    with use_backend("mojo"):  # flag off: Mojo again
        fn()


@_MOJO_CUDA
def test_deterministic_flag_sends_gpu_image_gradient_to_torch():
    coords, values = _scatter_inputs("cuda")

    def forward():
        image = random_image(3).cuda().requires_grad_(True)
        return (sample_image_3d(image, coords) * values).sum()

    with deterministic_algorithms():
        with use_backend("mojo"), pytest.raises(RuntimeError, match="not determinis"):
            forward()
        # torch has no deterministic grid_sample backward on CUDA: it raises,
        # and so does "auto" now, with the same error
        for backend in ("reference", "auto"):
            with use_backend(backend):
                loss = forward()
            with pytest.raises(RuntimeError, match="grid_sampler_3d_backward_cuda"):
                loss.backward()
        # nothing scatters without an image gradient: still Mojo
        with use_backend("mojo"):
            sample_image_3d(random_image(3).cuda(), coords)
            crd = coords.clone().requires_grad_(True)
            sample_image_3d(random_image(3).cuda(), crd).sum().backward()
            assert crd.grad is not None


@_MOJO_CUDA
@pytest.mark.parametrize("warn_only", [False, True])
def test_deterministic_flag_set_between_forward_and_backward(warn_only):
    coords, values = _scatter_inputs("cuda")
    image = random_image(3).cuda().requires_grad_(True)
    with use_backend("mojo"):
        loss = (sample_image_3d(image, coords) * values).sum()
    expected = pytest.warns if warn_only else pytest.raises
    error = UserWarning if warn_only else RuntimeError
    with deterministic_algorithms(warn_only), expected(error, match="determinis"):
        loss.backward()
