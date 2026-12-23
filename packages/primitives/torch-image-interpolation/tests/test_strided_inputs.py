"""What a kernel launch is handed: non-contiguous inputs as they lie, no copies.

The image a sample reads, the coordinates, the values an insertion adds and the
gradient of the samples reach the kernels where they lie, described by their
strides (``_mojo_backend/_layouts.py``, which makes every such decision). The
exceptions are copied first: a sparse image, one no axis of which steps one
voxel; on CUDA a channels-last image sampled bicubically at enough points; an
image whose gradient can't share its strides. Contiguous inputs are not
described at all. That the kernels read every layout correctly, on every
device, is tested in ``test_backend_agreement.py``.

The kernels index the coordinates and the samples with ONE batch axis: a
``(..., ndim)`` batch is flattened with ``reshape``, a view whenever its axes
merge (a channel-first grid ``(ndim, h, w)`` permuted to ``(h, w, ndim)`` does)
and a copy otherwise (e.g. a batch with its axes swapped).
"""

import math

import pytest
import torch
from _interpolation_cases import (
    INSERT,
    MOJO_DEVICES,
    SAMPLE,
    STRIDED_LAYOUTS,
    close,
    grid_first,
    grid_last,
    laid_out,
    on_device,
    random_image,
    requires_mojo,
    spilling_coords,
)
from torch.utils._python_dispatch import TorchDispatchMode

from torch_image_interpolation import use_backend
from torch_image_interpolation._mojo_backend import _layouts, _ops

pytestmark = requires_mojo

SHAPES = {1: (37,), 2: (19, 23), 3: (11, 13, 17)}
N = (40, 30)


def _tolerance(device):
    tol = 1e-4 if device == "cpu" else 1e-3
    return {"rtol": tol, "atol": tol}


def _spy_launches(monkeypatch):
    """Record the tensors and parameters every kernel launch is handed."""
    launches = []
    launch = _ops._launch

    def spy(name, bufs, params):
        launches.append((name, bufs, params))
        return launch(name, bufs, params)

    monkeypatch.setattr(_ops, "_launch", spy)
    return launches


def _same_memory(a, b):
    return (a.data_ptr(), a.stride()) == (b.data_ptr(), b.stride())


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("layout", STRIDED_LAYOUTS)
def test_sample_reads_strided_inputs_in_place(monkeypatch, device, layout):
    """The kernel is handed the caller's memory: same address, same strides."""
    image, _ = laid_out(random_image(3, torch.complex64, 2, shape=SHAPES[3]), layout)
    flat = spilling_coords(3, N, 1, 0.15, shape=SHAPES[3]).reshape(-1, 3)
    coords, _ = laid_out(flat, layout)
    image, coords = on_device(image, device), on_device(coords, device)
    launches = _spy_launches(monkeypatch)
    with use_backend("mojo"):
        SAMPLE[3](image, coords, interpolation="trilinear")
    ((name, bufs, params),) = launches
    assert name == "sample_forward"
    assert _same_memory(bufs[0], image) != (layout == "stepped")  # packed
    assert _same_memory(bufs[1], coords)
    if layout == "offset":  # contiguous: nothing to describe
        assert (params.layout, params.strided) == (_layouts.DENSE, _layouts.CONTIGUOUS)
    else:
        assert params.strided.coords == coords.stride()
        if layout == "stepped":  # packed
            assert params.strided.image is None
        else:
            assert params.strided.image == image.stride()
        assert params.strided.samples is None


def _sparse_images():
    """2D images in which no two voxels are adjacent in memory."""
    x = random_image(2, torch.float32, 4, shape=(20, 24))
    return {
        "stepped": x[..., ::2],
        "one of channels-last": x.movedim(0, -1).contiguous()[..., 1],
        "one of channels-last, kept": x.movedim(0, -1)
        .contiguous()[..., 1:2]
        .movedim(-1, 0),
        "real part": torch.complex(x, -x).real,
    }


def _adjacent_images():
    """2D images not contiguous, but with one axis stepping one voxel."""
    x = random_image(2, torch.float32, 4, shape=(20, 24))
    return {
        "channels-last": x.movedim(0, -1).contiguous().movedim(-1, 0),
        "transposed": x.mT,
        "stepped rows": x[:, ::2],
        "cropped": x[:, 2:-2, 3:-3],
        "expanded": x[:1].expand(4, -1, -1),
    }


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("n", [10, 500])
@pytest.mark.parametrize(
    ("name", "sparse"),
    [(name, True) for name in _sparse_images()]
    + [(name, False) for name in _adjacent_images()],
)
def test_only_sparse_images_are_packed(monkeypatch, device, n, name, sparse):
    """At many points (500, not 10, for 240-480 pixels), once for both launches."""
    image = (_sparse_images() if sparse else _adjacent_images())[name]
    packed = sparse and n == 500
    coords = spilling_coords(2, (n,), 1, 0.0, shape=image.shape[-2:])
    results = {}
    launches = _spy_launches(monkeypatch)
    for backend, dev in (("reference", "cpu"), ("mojo", device)):
        img = on_device(image, dev)
        crd = coords.detach().to(dev).requires_grad_(True)
        with use_backend(backend):
            out = SAMPLE[2](img, crd, interpolation="bilinear")
        out.sum().backward()
        results[backend] = (out.detach().cpu(), crd.grad.cpu())
    close(results["reference"][0], results["mojo"][0], **_tolerance(device))
    close(results["reference"][1], results["mojo"][1], rtol=1e-3, atol=1e-3)
    assert [launch[0] for launch in launches] == ["sample_forward", "sample_backward"]
    (_, fwd, _), (_, bwd, _) = launches
    assert _same_memory(fwd[0], img) != packed
    assert fwd[0].is_contiguous() == packed
    assert _same_memory(fwd[0], bwd[0])


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize(
    ("image_grad", "coords_grad"), [(False, True), (True, True), (True, False)]
)
@pytest.mark.parametrize(("n", "packed"), [(10, False), (500, True)])
def test_bicubic_gather_packs_channels_last(
    monkeypatch, device, image_grad, coords_grad, n, packed
):
    """The forward at enough points; the backward if only the image needs a gradient.

    With the coordinates' gradient too, the backward scatters the image gradient
    in place. Only CUDA packs; here every device is made to.
    """
    monkeypatch.setattr(_layouts, "PACK_BICUBIC_DEVICES", (device,))
    image = _adjacent_images()["channels-last"]
    coords = spilling_coords(2, (n,), 1, 0.0, shape=image.shape[-2:])
    results = {}
    launches = _spy_launches(monkeypatch)
    for backend, dev in (("reference", "cpu"), ("mojo", device)):
        img = on_device(image.detach(), dev).requires_grad_(image_grad)
        crd = coords.detach().to(dev).requires_grad_(coords_grad)
        with use_backend(backend):
            out = SAMPLE[2](img, crd, interpolation="bicubic")
        out.sum().backward()
        results[backend] = [out.detach().cpu()]
        results[backend] += [t.grad.cpu() for t in (img, crd) if t.requires_grad]
    for expected, actual in zip(results["reference"], results["mojo"], strict=True):
        close(expected, actual, rtol=1e-3, atol=1e-3)
    (_, fwd, _), (_, bwd, _) = launches
    assert fwd[0].is_contiguous() == packed
    if image_grad and coords_grad:
        assert _same_memory(bwd[0], img)
        assert img.grad.stride() == img.stride()
    elif image_grad:
        assert bwd[0].is_contiguous()
        # the kernel's gradient is the copy's; autograd restrides it to the leaf's
        assert bwd[3].is_contiguous()
        assert img.grad.stride() == img.stride()
        if packed:  # one copy for both
            assert _same_memory(fwd[0], bwd[0])
    else:  # one copy for both
        assert _same_memory(fwd[0], bwd[0])


@pytest.mark.parametrize("device", MOJO_DEVICES)
def test_sample_backward_reads_strided_inputs_in_place(monkeypatch, device):
    """Channels-last image, permuted coordinates, expanded grad: no copies."""
    image = random_image(3, torch.float32, 2, shape=SHAPES[3])
    image = image.permute(1, 2, 3, 0).contiguous().permute(3, 0, 1, 2).to(device)
    coords = grid_last(grid_first(spilling_coords(3, N, 1, 0.15, shape=SHAPES[3])))
    coords = on_device(coords, device)
    image.requires_grad_(True)
    coords.requires_grad_(True)
    launches = _spy_launches(monkeypatch)
    with use_backend("mojo"):
        out = SAMPLE[3](image, coords, interpolation="trilinear")
    out.sum().backward()
    (_, (name, bwd, _)) = launches
    assert name == "sample_backward"
    assert _same_memory(bwd[0], image)
    assert bwd[1].data_ptr() == coords.data_ptr()
    assert bwd[2].stride() == (0,) * bwd[2].dim()  # the sum's gradient, expanded
    assert bwd[3].stride() == image.stride()  # the image gradient, laid out alike
    assert image.grad.stride() == image.stride()


@pytest.mark.parametrize("device", MOJO_DEVICES)
def test_reshaped_samples_gradient_outlives_the_launch(monkeypatch, device):
    """A gradient that only a copy flattens is held by the launch that reads it."""
    image = random_image(2, torch.float32, 2, shape=SHAPES[2]).to(device)
    coords = spilling_coords(2, N, 1, 0.15, shape=SHAPES[2]).to(device)
    image.requires_grad_(True)
    launches = _spy_launches(monkeypatch)
    with use_backend("mojo"):
        out = SAMPLE[2](image, coords, interpolation="bilinear")
    grad = torch.rand((N[1], N[0], 2), device=device).transpose(0, 1)
    out.backward(grad)
    _, (_, bufs, params) = launches
    samples = bufs[2]
    assert samples.is_contiguous()  # the copy
    assert params.layout == _layouts.DENSE
    torch.testing.assert_close(samples, grad.reshape(-1, 2), rtol=0, atol=0)
    with use_backend("reference"):
        leaf = image.detach().cpu().requires_grad_(True)
        out = SAMPLE[2](leaf, coords.cpu(), interpolation="bilinear")
    (expected,) = torch.autograd.grad(out, leaf, grad.cpu())
    close(expected, image.grad.cpu(), **_tolerance(device))


class _RecordOps(TorchDispatchMode):
    """Record the name of every aten operator that runs."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


_COPIES = {"copy_", "clone", "_to_copy", "contiguous"}


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("layout", [x for x in STRIDED_LAYOUTS if x != "stepped"])
def test_sample_runs_no_copy(device, layout):
    """No copying operator (``contiguous``, ``clone``, ``to``) runs in a sample."""
    image, _ = laid_out(random_image(3, torch.complex64, 2, shape=SHAPES[3]), layout)
    flat = spilling_coords(3, N, 1, 0.15, shape=SHAPES[3]).reshape(-1, 3)
    coords, _ = laid_out(flat, layout)
    image, coords = on_device(image, device), on_device(coords, device)
    with use_backend("mojo"):
        SAMPLE[3](image, coords, interpolation="trilinear")  # build / warm up
        with _RecordOps() as recorded:
            SAMPLE[3](image, coords, interpolation="trilinear")
    assert not _COPIES & set(recorded.ops), recorded.ops


def _dense_images():
    """Non-contiguous images whose gradient can share their strides."""
    x = random_image(3, torch.complex64, 2, shape=SHAPES[3])
    wide = random_image(3, torch.complex64, 4, shape=SHAPES[3])
    big = torch.zeros(x.numel() + 7, dtype=x.dtype)
    big[7:] = x.flatten()
    return {
        "channels-last": x.movedim(0, -1).contiguous().movedim(-1, 0),
        # 8 floats per voxel: more than one vector add (see `_scatter_pixels`)
        "channels-last, 4 channels": wide.movedim(0, -1).contiguous().movedim(-1, 0),
        "axes reversed": x.permute(3, 2, 1, 0).contiguous().permute(3, 2, 1, 0),
        "spatial axes swapped": x.transpose(1, 3).contiguous().transpose(1, 3),
        "at an offset, channels-last": big[7:]
        .view(*x.shape[1:], x.shape[0])
        .movedim(-1, 0),
    }


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("name", list(_dense_images()))
def test_image_gradient_has_the_image_strides(monkeypatch, device, name):
    """The image gradient is scattered with the image's stencil, in its layout.

    ``empty_like`` / ``zeros_like`` keep a dense layout's strides: if they
    didn't, the kernel would write the gradient at the image's offsets into a
    buffer laid out otherwise.
    """
    image = _dense_images()[name]
    coords = spilling_coords(3, N, 1, 0.15, shape=SHAPES[3])
    grads = {}
    launches = _spy_launches(monkeypatch)
    for backend, dev in (("reference", "cpu"), ("mojo", device)):
        img = on_device(image, dev).detach().requires_grad_(True)
        with use_backend(backend):
            out = SAMPLE[3](img, coords.to(dev), interpolation="trilinear")
        w = torch.linspace(-1, 1, out.numel(), device=dev).reshape(out.shape)
        (out * w).real.sum().backward()
        grads[backend] = img.grad
    (name, bwd, _) = launches[-1]
    assert name == "sample_backward"
    assert bwd[0].stride() == image.stride()  # read in place
    assert bwd[3].stride() == image.stride()
    assert grads["mojo"].stride() == image.stride()
    close(grads["reference"], grads["mojo"].cpu(), **_tolerance(device))


# ---------------------------------------------------------------------------
# insertion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", MOJO_DEVICES)
def test_insert_reads_strided_inputs_in_place(monkeypatch, device):
    """Values given channel-first and axis-first coordinates are not copied."""
    values_cf = random_image(1, torch.complex64, None, shape=(2, N[0] * N[1]))
    coords = grid_last(grid_first(spilling_coords(2, N, 1, 0.15, shape=SHAPES[2])))
    values = on_device(values_cf, device).T.reshape(*N, 2)
    coords = on_device(coords, device)
    image = torch.zeros((2, *SHAPES[2]), dtype=torch.complex64, device=device)
    launches = _spy_launches(monkeypatch)
    with use_backend("mojo"):
        INSERT[2](values, coords, image, interpolation="bilinear")
    ((name, bufs, params),) = launches
    assert name == "insert_forward"
    assert bufs[0].data_ptr() == values.data_ptr()
    assert bufs[1].data_ptr() == coords.data_ptr()
    assert params.layout == _layouts.UNIT_X
    assert params.strided == (bufs[1].stride(), None, bufs[0].stride())


# ---------------------------------------------------------------------------
# the decisions of `_layouts`, on their own
# ---------------------------------------------------------------------------


def _image_2d(layout, c=4, shape=(20, 24)):
    x = torch.zeros(c, *shape)
    return {
        "contiguous": x,
        "channels-last": x.movedim(0, -1).contiguous().movedim(-1, 0),
        "transposed": x.mT,
        "cropped": x[:, 2:-2, 3:-3],
        "expanded": x[:1].expand(c, -1, -1),
        "stepped": x[..., ::2],
    }[layout]


@pytest.mark.parametrize(
    ("layout", "code"),
    [
        ("contiguous", _layouts.DENSE),
        ("channels-last", _layouts.STRIDED),
        ("transposed", _layouts.STRIDED),
        ("cropped", _layouts.UNIT_X),
        ("expanded", _layouts.UNIT_X),
        ("stepped", _layouts.STRIDED),
    ],
)
def test_layout_of_an_image(layout, code):
    """DENSE only if contiguous; UNIT_X if the x axis steps one voxel."""
    image = _image_2d(layout)
    coords = torch.zeros(10, 2)
    got, strided = _layouts.layout_of(2, coords, image)
    assert got == code
    if code == _layouts.DENSE:
        assert strided is _layouts.CONTIGUOUS
    else:
        assert strided == (None, (image.stride(0), 0, *image.stride()[1:]), None)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_image_strides_are_right_aligned(ndim):
    """``(c, s0, s1, s2)``: extent-1 axes, of stride 0, fill in front."""
    multi = torch.zeros(3, *(5,) * ndim).transpose(0, -1)
    single = torch.zeros((5,) * ndim).mT if ndim > 1 else torch.zeros(10)[::2]
    coords = torch.zeros(4, ndim)
    pad = (0,) * (3 - ndim)
    _, strided = _layouts.layout_of(ndim, coords, multi)
    assert strided.image == (multi.stride(0), *pad, *multi.stride()[1:])
    _, strided = _layouts.layout_of(ndim, coords, single)
    assert strided.image == (0, *pad, *single.stride())


def test_strided_coordinates_or_samples_alone_are_unit_x():
    coords = torch.zeros(2, 10).T
    samples = torch.zeros(4, 10).T
    image = torch.zeros(4, 6, 7)
    assert _layouts.layout_of(2, coords, image) == (
        _layouts.UNIT_X,
        (coords.stride(), None, None),
    )
    assert _layouts.layout_of(2, torch.zeros(10, 2), image, samples) == (
        _layouts.UNIT_X,
        (None, None, samples.stride()),
    )


@pytest.mark.parametrize(
    ("layout", "gather", "scatter"),
    [
        ("contiguous", False, False),
        ("channels-last", False, False),
        ("transposed", False, False),
        ("cropped", False, True),  # its gradient can't share its strides
        ("expanded", False, True),
        ("stepped", True, True),  # sparse
    ],
)
def test_what_is_copied(layout, gather, scatter):
    """At many points; ``scatter``: the backward writing both gradients."""
    image = _image_2d(layout)
    for interp in (0, 1, 2):
        for grads, expected in (((False, False), gather), ((True, True), scatter)):
            got = _layouts.copies(
                image, 10**6, 2, interp, grad_image=grads[0], grad_coords=grads[1]
            )
            assert got == expected


def _fewest_points_that_copy(pixels, per_point):
    return math.ceil(pixels / per_point)


@pytest.mark.parametrize("interp", [0, 1, 2])
@pytest.mark.parametrize("grad_coords", [False, True])
def test_sparse_copy_threshold(interp, grad_coords):
    """A sparse 2D image is read in place at few points, copied at many.

    Unless the launch writes its gradient, which must be computed on a copy.
    """
    image = _image_2d("stepped", shape=(22, 50))
    at = _fewest_points_that_copy(22 * 25, _layouts.SPARSE_PIXELS_PER_POINT[interp])

    def copies(n, grad_image=False):
        return _layouts.copies(
            image, n, 2, interp, grad_image=grad_image, grad_coords=grad_coords
        )

    assert copies(at) and not copies(at - 1)
    assert copies(1, grad_image=True)
    volume = torch.zeros(2, 8, 8, 16)[..., ::2]
    assert _layouts.copies(volume, 1, 3, interp, grad_image=False, grad_coords=False)


def test_bicubic_copy_threshold(monkeypatch):
    """A channels-last 2D image, bicubic, on a listed device.

    The forward from enough points; the backward at any number if it writes the
    image gradient but not the coordinates'.
    """
    image = _image_2d("channels-last", shape=(22, 25))
    at = _fewest_points_that_copy(22 * 25, _layouts.PACK_BICUBIC_PIXELS_PER_POINT)

    def copies(n, interp=2, grad_image=False, grad_coords=False):
        return _layouts.copies(
            image, n, 2, interp, grad_image=grad_image, grad_coords=grad_coords
        )

    assert not copies(10**6)  # not a listed device
    assert not copies(1, grad_image=True)
    monkeypatch.setattr(_layouts, "PACK_BICUBIC_DEVICES", ("cpu",))
    assert copies(at) and not copies(at - 1)
    assert not copies(10**6, interp=1)  # bilinear
    # the gradient is scattered in place, unless only the image needs one
    assert not copies(10**6, grad_image=True, grad_coords=True)
    assert copies(1, grad_image=True)
    assert not copies(1, interp=1, grad_image=True)
    transposed = _image_2d("transposed")
    assert not _layouts.copies(
        transposed, 10**6, 2, 2, grad_image=True, grad_coords=False
    )


@pytest.mark.parametrize(
    ("shape", "strides", "dense"),
    [
        ((3, 4), (4, 1), True),  # contiguous
        ((3, 4), (1, 3), True),  # transposed
        ((2, 3, 4), (1, 8, 2), True),  # channels-last
        ((3, 4), (8, 2), False),  # stepped
        ((3, 4), (0, 1), False),  # expanded
        ((3, 1, 4), (4, 99, 1), True),  # an extent-1 axis may have any stride
        ((3, 4), (5, 1), False),  # cropped
    ],
)
def test_is_dense(shape, strides, dense):
    assert _layouts.is_dense(shape, strides) == dense


def test_resolved_keeps_a_plain_view_and_applies_lazy_bits():
    x = torch.randn(4, 6, dtype=torch.complex64)
    view = x.T
    assert _layouts.resolved(view) is view
    conj = _layouts.resolved(x.conj())
    assert not conj.is_conj()
    torch.testing.assert_close(conj, x.conj().resolve_conj())
    neg = _layouts.resolved(x.conj().imag)
    assert not neg.is_neg()
    torch.testing.assert_close(neg, -x.imag)
