"""Non-contiguous inputs reach the Mojo kernels as they lie, without a copy.

The image a sample reads, the coordinates, the values an insertion adds and the
gradient of the samples are handed to the kernels as strided descriptions
(``teamtomo_mojo_utils.strided``). Each layout a caller commonly passes --
permuted (channels-last), stepped slices with a storage offset, expanded
(stride 0) -- must give the values and gradients of the torch backend, and must
not be copied on the way in. The exception is a sparse image, one no axis of which
steps one voxel: it is packed before it is sampled (``_ops.pack_sparse``). On
CUDA so is a channels-last image sampled bicubically (``_ops.pack_for_bicubic``).
Contiguous inputs are not described at all.

The kernels index the coordinates and the samples with ONE batch axis: a
``(..., ndim)`` batch is flattened with ``reshape``, a view whenever its axes
merge (a channel-first grid ``(ndim, h, w)`` permuted to ``(h, w, ndim)`` does)
and a copy otherwise (e.g. a batch with its axes swapped). The layouts below
are applied to ``(n, ndim)`` coordinates and ``(n, c)`` values accordingly.
"""

import pytest
import torch
from _interpolation_cases import (
    INSERT,
    INSERT_MODES,
    MOJO,
    SAMPLE,
    SAMPLE_MODES,
    close,
    random_image,
    requires_mojo,
    spilling_coords,
)
from torch.utils._python_dispatch import TorchDispatchMode

from torch_image_interpolation import use_backend
from torch_image_interpolation._mojo_backend import _ops

pytestmark = requires_mojo

DEVICES = ["cpu", MOJO.param("cuda"), MOJO.param("mps")]
SHAPES = {1: (37,), 2: (19, 23), 3: (11, 13, 17)}
N = (40, 30)
LAYOUTS = ["permuted", "stepped", "offset", "expanded"]


def _tolerance(device):
    tol = 1e-4 if device == "cpu" else 1e-3
    return {"rtol": tol, "atol": tol}


def _laid_out(x, layout):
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


def _on(t, device):
    """``t`` on ``device`` with its strides and storage offset kept."""
    if device == "cpu":
        return t
    base = t.as_strided((t.untyped_storage().nbytes() // t.element_size(),), (1,), 0)
    return base.to(device).as_strided(t.shape, t.stride(), t.storage_offset())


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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_strided_image_sample_matches_torch(device, layout, ndim, dtype):
    image, dense = _laid_out(random_image(ndim, dtype, 2, shape=SHAPES[ndim]), layout)
    coords = spilling_coords(ndim, N, 1, 0.15, shape=SHAPES[ndim])
    for mode in SAMPLE_MODES[ndim]:
        with use_backend("reference"):
            ref = SAMPLE[ndim](dense, coords, interpolation=mode)
        with use_backend("mojo"):
            out = SAMPLE[ndim](
                _on(image, device), coords.to(device), interpolation=mode
            )
        close(ref, out.cpu(), **_tolerance(device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("ndim", [2, 3])
def test_strided_coordinates_sample_matches_torch(device, layout, ndim):
    image = random_image(ndim, torch.float32, None, shape=SHAPES[ndim])
    flat = spilling_coords(ndim, N, 1, 0.15, shape=SHAPES[ndim]).reshape(-1, ndim)
    coords, dense = _laid_out(flat, layout)
    for mode in SAMPLE_MODES[ndim]:
        with use_backend("reference"):
            ref = SAMPLE[ndim](image, dense, interpolation=mode)
        with use_backend("mojo"):
            out = SAMPLE[ndim](
                image.to(device), _on(coords, device), interpolation=mode
            )
        close(ref, out.cpu(), **_tolerance(device))


def _grid_first(coords):
    """``(..., ndim)`` coordinates stored axis-first, as ``(ndim, ...)``."""
    return coords.movedim(-1, 0).contiguous() if coords.dim() == 3 else coords


def _grid_last(coords_first):
    """The ``(..., ndim)`` view of axis-first coordinates."""
    return coords_first.movedim(0, -1) if coords_first.dim() == 3 else coords_first


def _sample_gradients(backend, device, image, coords, ndim, mode, conj_loss):
    """Gradients of a loss on the samples w.r.t. the BASE tensors of the views.

    ``image`` and ``coords`` are stored permuted; the functions get the views.
    """
    image_base = image.detach().to(device).requires_grad_(True)
    coords_base = coords.detach().to(device).requires_grad_(True)
    img = image_base.permute(tuple(reversed(range(image.dim()))))
    crd = _grid_last(coords_base)
    with use_backend(backend):
        out = SAMPLE[ndim](img, crd, interpolation=mode)
    if conj_loss:  # a lazy-conjugate gradient of the samples
        weight = torch.linspace(-1, 1, out.numel(), device=device).reshape(out.shape)
        loss = (out.conj() * weight).imag.sum()
    else:  # an expanded (stride 0) gradient of the samples
        loss = out.real.sum() + 2 * out.imag.sum() if out.is_complex() else out.sum()
    loss.backward()
    return (
        image_base.grad.cpu(),
        None if coords_base.grad is None else coords_base.grad.cpu(),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    ("dtype", "conj_loss"),
    [(torch.float32, False), (torch.complex64, False), (torch.complex64, True)],
)
def test_strided_sample_gradients_match_torch(device, ndim, dtype, conj_loss):
    """Permuted image and coordinates; an expanded or a conjugated grad_samples."""
    # stored permuted: the views the functions get are channels-last-like
    shape = SHAPES[ndim]
    image = random_image(ndim, dtype, 2, shape=shape).permute(
        tuple(reversed(range(ndim + 1)))
    )
    coords = _grid_first(spilling_coords(ndim, N, 1, 0.15, shape=shape))
    for mode in SAMPLE_MODES[ndim]:
        expected = _sample_gradients(
            "reference", "cpu", image, coords, ndim, mode, conj_loss
        )
        actual = _sample_gradients("mojo", device, image, coords, ndim, mode, conj_loss)
        close(expected[0], actual[0], **_tolerance(device))
        if mode != "nearest":
            close(expected[1], actual[1], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", ["stepped", "expanded"])
def test_non_dense_image_gradient_matches_torch(device, layout):
    """An image whose gradient can't share its strides (copied in the backward)."""
    base = random_image(2, torch.float32, 2, shape=SHAPES[2])
    coords = spilling_coords(2, N, 1, 0.15, shape=SHAPES[2])
    grads = {}
    for backend, dev in (("reference", "cpu"), ("mojo", device)):
        leaf = base.detach().to(dev).requires_grad_(True)
        if layout == "stepped":
            image = leaf[:, ::2, 1::2]
        else:
            image = leaf[:1].expand(base.shape)
        with use_backend(backend):
            out = SAMPLE[2](image, coords.to(dev), interpolation="bicubic")
        (
            out * torch.linspace(-1, 1, out.numel(), device=dev).reshape(out.shape)
        ).sum().backward()
        grads[backend] = leaf.grad.cpu()
    close(grads["reference"], grads["mojo"], **_tolerance(device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_sample_reads_strided_inputs_in_place(monkeypatch, device, layout):
    """The kernel is handed the caller's memory: same address, same strides."""
    image, _ = _laid_out(random_image(3, torch.complex64, 2, shape=SHAPES[3]), layout)
    flat = spilling_coords(3, N, 1, 0.15, shape=SHAPES[3]).reshape(-1, 3)
    coords, _ = _laid_out(flat, layout)
    image, coords = _on(image, device), _on(coords, device)
    launches = _spy_launches(monkeypatch)
    with use_backend("mojo"):
        SAMPLE[3](image, coords, interpolation="trilinear")
    ((name, bufs, params),) = launches
    assert name == "sample_forward"
    assert _same_memory(bufs[0], image) != (layout == "stepped")  # packed
    assert _same_memory(bufs[1], coords)
    if layout == "offset":  # contiguous: nothing to describe
        assert params.strided is None
    else:
        described = [arg is not None for arg in params.strided]
        assert described == [True, layout != "stepped", False]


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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [10, 500])
@pytest.mark.parametrize(
    ("name", "sparse"),
    [(name, True) for name in _sparse_images()]
    + [(name, False) for name in _adjacent_images()],
)
def test_only_sparse_images_are_packed(monkeypatch, device, n, name, sparse):
    """At any number of points, once for the forward and the backward launch."""
    image = (_sparse_images() if sparse else _adjacent_images())[name]
    coords = spilling_coords(2, (n,), 1, 0.0, shape=image.shape[-2:])
    results = {}
    launches = _spy_launches(monkeypatch)
    for backend, dev in (("reference", "cpu"), ("mojo", device)):
        img = _on(image, dev)
        crd = coords.detach().to(dev).requires_grad_(True)
        with use_backend(backend):
            out = SAMPLE[2](img, crd, interpolation="bilinear")
        out.sum().backward()
        results[backend] = (out.detach().cpu(), crd.grad.cpu())
    close(results["reference"][0], results["mojo"][0], **_tolerance(device))
    close(results["reference"][1], results["mojo"][1], rtol=1e-3, atol=1e-3)
    assert [launch[0] for launch in launches] == ["sample_forward", "sample_backward"]
    (_, fwd, _), (_, bwd, _) = launches
    assert _same_memory(fwd[0], img) != sparse
    assert fwd[0].is_contiguous() == sparse
    assert _same_memory(fwd[0], bwd[0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("image_grad", [False, True])
@pytest.mark.parametrize(("n", "packed"), [(10, False), (500, True)])
def test_bicubic_gather_packs_channels_last(monkeypatch, device, image_grad, n, packed):
    """At enough points, and not for the launch that scatters an image gradient.

    Only CUDA does so; here every device is made to.
    """
    monkeypatch.setattr(_ops, "_PACK_BICUBIC_DEVICES", (device,))
    image = _adjacent_images()["channels-last"]
    coords = spilling_coords(2, (n,), 1, 0.0, shape=image.shape[-2:])
    results = {}
    launches = _spy_launches(monkeypatch)
    for backend, dev in (("reference", "cpu"), ("mojo", device)):
        img = _on(image.detach(), dev).requires_grad_(image_grad)
        crd = coords.detach().to(dev).requires_grad_(True)
        with use_backend(backend):
            out = SAMPLE[2](img, crd, interpolation="bicubic")
        out.sum().backward()
        results[backend] = [out.detach().cpu(), crd.grad.cpu()]
        if image_grad:
            results[backend].append(img.grad.cpu())
    for expected, actual in zip(results["reference"], results["mojo"], strict=True):
        close(expected, actual, rtol=1e-3, atol=1e-3)
    (_, fwd, _), (_, bwd, _) = launches
    assert fwd[0].is_contiguous() == packed
    if image_grad:
        assert _same_memory(bwd[0], img)
        assert img.grad.stride() == img.stride()
    else:  # one copy for both
        assert _same_memory(fwd[0], bwd[0])


@pytest.mark.parametrize("device", DEVICES)
def test_sample_backward_reads_strided_inputs_in_place(monkeypatch, device):
    """Channels-last image, permuted coordinates, expanded grad: no copies."""
    image = random_image(3, torch.float32, 2, shape=SHAPES[3])
    image = image.permute(1, 2, 3, 0).contiguous().permute(3, 0, 1, 2).to(device)
    coords = _grid_last(_grid_first(spilling_coords(3, N, 1, 0.15, shape=SHAPES[3])))
    coords = _on(coords, device)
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


@pytest.mark.parametrize("device", DEVICES)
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
    assert params.strided is None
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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", [x for x in LAYOUTS if x != "stepped"])
def test_sample_runs_no_copy(device, layout):
    """No copying operator (``contiguous``, ``clone``, ``to``) runs in a sample."""
    image, _ = _laid_out(random_image(3, torch.complex64, 2, shape=SHAPES[3]), layout)
    flat = spilling_coords(3, N, 1, 0.15, shape=SHAPES[3]).reshape(-1, 3)
    coords, _ = _laid_out(flat, layout)
    image, coords = _on(image, device), _on(coords, device)
    with use_backend("mojo"):
        SAMPLE[3](image, coords, interpolation="trilinear")  # build / warm up
        with _RecordOps() as recorded:
            SAMPLE[3](image, coords, interpolation="trilinear")
    assert not _COPIES & set(recorded.ops), recorded.ops


# ---------------------------------------------------------------------------
# insertion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_strided_values_and_coordinates_insert_matches_torch(
    device, layout, ndim, dtype
):
    flat = spilling_coords(ndim, N, 1, 0.15, shape=SHAPES[ndim])
    coords, dense_coords = _laid_out(
        flat.reshape(-1, ndim) if ndim > 1 else flat.flatten(), layout
    )
    values, dense_values = _laid_out(
        random_image(1, dtype, None, shape=(N[0] * N[1], 2)), layout
    )
    for mode in INSERT_MODES[ndim]:
        results = {}
        for backend, dev, v, c in (
            ("reference", "cpu", dense_values, dense_coords),
            ("mojo", device, _on(values, device), _on(coords, device)),
        ):
            image = torch.zeros((2, *SHAPES[ndim]), dtype=dtype, device=dev)
            with use_backend(backend):
                out, weights = INSERT[ndim](v, c, image, interpolation=mode)
            results[backend] = (out.cpu(), weights.cpu())
        close(results["reference"][0], results["mojo"][0], **_tolerance(device))
        close(results["reference"][1], results["mojo"][1], **_tolerance(device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_strided_insert_gradients_match_torch(device, dtype):
    """Values given channel-first (transposed), permuted coordinates."""
    ndim = 2
    values_cf = random_image(1, dtype, None, shape=(2, N[0] * N[1]))  # (c, n)
    coords = _grid_first(spilling_coords(ndim, N, 1, 0.15, shape=SHAPES[ndim]))
    grads = {}
    for backend, dev in (("reference", "cpu"), ("mojo", device)):
        v_leaf = values_cf.detach().to(dev).requires_grad_(True)
        c_leaf = coords.detach().to(dev).requires_grad_(True)
        crd = _grid_last(c_leaf)  # (n0, n1, 2) view of axis-first coordinates
        values = v_leaf.T.reshape(*crd.shape[:-1], 2)  # a view: (n0, n1, c)
        image = torch.zeros((2, *SHAPES[ndim]), dtype=dtype, device=dev)
        with use_backend(backend):
            out, weights = INSERT[ndim](values, crd, image, interpolation="bilinear")
        w = torch.linspace(-1, 1, out.numel(), device=dev).reshape(out.shape)
        loss = (out * w).real.sum() + (weights * w[0].real).sum()
        loss.backward()
        grads[backend] = (v_leaf.grad.cpu(), c_leaf.grad.cpu())
    close(grads["reference"][0], grads["mojo"][0], **_tolerance(device))
    close(grads["reference"][1], grads["mojo"][1], rtol=1e-3, atol=1e-3)
