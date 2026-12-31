"""Every implementation on every device against the reference backend on the CPU.

Values and first-order gradients of every operation, mode and dtype, from the
Mojo kernels on the CPU, CUDA and MPS, and from the reference backend on CUDA, which
``auto`` falls back to there (for the deterministic flag, inputs the kernels
don't take, or GPU kernels that failed to build). Not the reference backend on MPS,
where torch's own sampling doesn't run. About 15% of the coordinates are out of
bounds, so that the masking is exercised too.

Non-contiguous inputs too (permuted, stepped with a storage offset, offset,
expanded), which the kernels read in place: what each launch is handed is
tested in ``test_strided_inputs.py``. The kernels index the coordinates and the
samples with ONE batch axis, so these layouts are applied to ``(n, ndim)``
coordinates and ``(n, c)`` values.
"""

import pytest
import torch
from _interpolation_cases import (
    INSERT,
    INSERT_MODES,
    MOJO,
    SAMPLE,
    SAMPLE_MODES,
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

from torch_image_interpolation import use_backend

# (backend, device) under test, each skipped with the reason where it can't run
IMPLEMENTATIONS = [
    pytest.param(("mojo", "cpu"), marks=requires_mojo, id="mojo-cpu"),
    pytest.param(("mojo", "cuda"), marks=MOJO.requires("cuda"), id="mojo-cuda"),
    pytest.param(("mojo", "mps"), marks=MOJO.requires("mps"), id="mojo-mps"),
    pytest.param(
        ("reference", "cuda"),
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="no CUDA device"
        ),
        id="torch-cuda",
    ),
]


def _runs(implementation):
    """The runs to compare: the reference backend on the CPU, then
    ``implementation``."""
    return (("expected", ("reference", "cpu")), ("actual", implementation))


# larger than the shared shapes: a few hundred pixels for the 1200 samples
SHAPES = {1: (37,), 2: (19, 23), 3: (11, 13, 17)}
N = (40, 30)


def _image(ndim, dtype=torch.float32, channels=None, seed=0):
    return random_image(ndim, dtype, channels, seed, shape=SHAPES[ndim])


def _coords(ndim, n=N, seed=1, spill=0.15):
    return spilling_coords(ndim, n, seed, spill, shape=SHAPES[ndim])


def _cpu(g):
    """Move a gradient to the CPU; `nearest` yields no coordinate gradient in torch."""
    return None if g is None else g.cpu()


def _tolerance(implementation):
    """How closely ``implementation`` matches the reference backend on the CPU.

    On the CPU the Mojo kernels add up their terms in a fixed order. On a GPU the
    atomic adds happen in a random order, so the rounding differs more.
    """
    tol = 1e-4 if implementation[1] == "cpu" else 1e-3
    return {"rtol": tol, "atol": tol}


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("channels", [None, 2])
def test_sample_matches_torch(implementation, ndim, dtype, channels):
    backend, device = implementation
    image = _image(ndim, dtype, channels)
    coords = _coords(ndim)
    for mode in SAMPLE_MODES[ndim]:
        with use_backend("reference"):
            ref = SAMPLE[ndim](image, coords, interpolation=mode)
        with use_backend(backend):
            out = SAMPLE[ndim](image.to(device), coords.to(device), interpolation=mode)
        assert out.device.type == device
        close(ref, out.cpu(), **_tolerance(implementation))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_sample_gradients_match_torch(implementation, ndim, dtype):
    image = _image(ndim, dtype, 2)
    coords = _coords(ndim)
    for mode in SAMPLE_MODES[ndim]:
        grads = {}
        for key, (backend, dev) in _runs(implementation):
            img = image.detach().to(dev).requires_grad_(True)
            crd = coords.detach().to(dev).requires_grad_(True)
            with use_backend(backend):
                out = SAMPLE[ndim](img, crd, interpolation=mode)
            (
                out.real.sum() + 2 * out.imag.sum() if out.is_complex() else out.sum()
            ).backward()
            grads[key] = (_cpu(img.grad), _cpu(crd.grad))
        close(grads["expected"][0], grads["actual"][0], **_tolerance(implementation))
        if mode == "nearest":
            # zero on Mojo, None on the reference backend: rounding has no gradient
            assert grads["actual"][1] is None or not grads["actual"][1].any()
        else:
            close(grads["expected"][1], grads["actual"][1], rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# insertion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("channels", [None, 2])
@pytest.mark.parametrize("given_weights", [False, True])
def test_insert_matches_torch(implementation, ndim, dtype, channels, given_weights):
    coords = _coords(ndim)
    values = torch.randn(N + (() if channels is None else (channels,)), dtype=dtype)
    for mode in INSERT_MODES[ndim]:
        results = {}
        for key, (backend, dev) in _runs(implementation):
            image = (_image(ndim, dtype, channels, seed=7) * 0.1).to(dev)
            weights = torch.ones(SHAPES[ndim], device=dev) if given_weights else None
            with use_backend(backend):
                img, w = INSERT[ndim](
                    values.to(dev), coords.to(dev), image, weights, interpolation=mode
                )
            results[key] = (img.cpu(), w.cpu())
        close(
            results["expected"][0], results["actual"][0], **_tolerance(implementation)
        )
        close(
            results["expected"][1], results["actual"][1], **_tolerance(implementation)
        )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_insert_gradients_match_torch(implementation, ndim, dtype):
    coords = _coords(ndim)
    values = torch.randn((*N, 2), dtype=dtype)
    for mode in INSERT_MODES[ndim]:
        grads = {}
        for key, (backend, dev) in _runs(implementation):
            base = (_image(ndim, dtype, 2, seed=9) * 0.1).to(dev).requires_grad_(True)
            image = base * 1.0  # non-leaf so the in-place insert is legal
            vals = values.detach().to(dev).requires_grad_(True)
            crd = coords.detach().to(dev).requires_grad_(True)
            with use_backend(backend):
                img, w = INSERT[ndim](vals, crd, image, interpolation=mode)
            loss = (
                img.real.sum() + 2 * img.imag.sum() if img.is_complex() else img.sum()
            )
            ramp = torch.linspace(0, 1, w.numel(), device=dev).reshape(w.shape)
            (loss + (w * ramp).sum()).backward()
            grads[key] = (_cpu(base.grad), _cpu(vals.grad), _cpu(crd.grad))
        close(grads["expected"][0], grads["actual"][0], **_tolerance(implementation))
        close(grads["expected"][1], grads["actual"][1], **_tolerance(implementation))
        if mode == "nearest":
            # rounding has no gradient: None on both paths, not zeros
            assert grads["expected"][2] is None and grads["actual"][2] is None
        else:
            close(grads["expected"][2], grads["actual"][2], rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# non-contiguous inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("layout", STRIDED_LAYOUTS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_strided_image_sample_matches_torch(implementation, layout, ndim, dtype):
    backend, device = implementation
    image, dense = laid_out(_image(ndim, dtype, 2), layout)
    coords = _coords(ndim)
    for mode in SAMPLE_MODES[ndim]:
        with use_backend("reference"):
            ref = SAMPLE[ndim](dense, coords, interpolation=mode)
        with use_backend(backend):
            out = SAMPLE[ndim](
                on_device(image, device), coords.to(device), interpolation=mode
            )
        close(ref, out.cpu(), **_tolerance(implementation))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("layout", STRIDED_LAYOUTS)
@pytest.mark.parametrize("ndim", [2, 3])
def test_strided_coordinates_sample_matches_torch(implementation, layout, ndim):
    backend, device = implementation
    image = _image(ndim)
    coords, dense = laid_out(_coords(ndim).reshape(-1, ndim), layout)
    for mode in SAMPLE_MODES[ndim]:
        with use_backend("reference"):
            ref = SAMPLE[ndim](image, dense, interpolation=mode)
        with use_backend(backend):
            out = SAMPLE[ndim](
                image.to(device), on_device(coords, device), interpolation=mode
            )
        close(ref, out.cpu(), **_tolerance(implementation))


def _strided_sample_gradients(backend, device, image, coords, ndim, mode, conj_loss):
    """The samples, and the gradients of a loss on them w.r.t. the BASE tensors.

    ``image`` and ``coords`` are stored permuted; the functions get the views.
    """
    image_base = image.detach().to(device).requires_grad_(True)
    coords_base = coords.detach().to(device).requires_grad_(True)
    img = image_base.permute(tuple(reversed(range(image.dim()))))
    crd = grid_last(coords_base)
    with use_backend(backend):
        out = SAMPLE[ndim](img, crd, interpolation=mode)
    if conj_loss:  # a lazy-conjugate gradient of the samples
        weight = torch.linspace(-1, 1, out.numel(), device=device).reshape(out.shape)
        loss = (out.conj() * weight).imag.sum()
    else:  # an expanded (stride 0) gradient of the samples
        loss = out.real.sum() + 2 * out.imag.sum() if out.is_complex() else out.sum()
    loss.backward()
    return out.detach().cpu(), image_base.grad.cpu(), _cpu(coords_base.grad)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    ("dtype", "conj_loss"),
    [(torch.float32, False), (torch.complex64, False), (torch.complex64, True)],
)
# a channels-last pixel is one run of `c * inner` floats, moved in chunks of
# four pieces of 4, 2 or 1 floats (`_interp.mojo`): runs of 2-24 floats, in
# pieces of each width, within one chunk and over two
@pytest.mark.parametrize("channels", [2, 3, 5, 12])
def test_strided_sample_gradients_match_torch(
    implementation, ndim, dtype, conj_loss, channels
):
    """Permuted image and coordinates; an expanded or a conjugated grad_samples."""
    # stored permuted: the views the functions get are channels-last
    order = tuple(reversed(range(ndim + 1)))
    image = _image(ndim, dtype, channels).permute(order).contiguous()
    coords = grid_first(_coords(ndim))
    for mode in SAMPLE_MODES[ndim]:
        grads = {
            key: _strided_sample_gradients(
                backend, dev, image, coords, ndim, mode, conj_loss
            )
            for key, (backend, dev) in _runs(implementation)
        }
        for i in (0, 1):  # the samples, the image gradient
            close(
                grads["expected"][i], grads["actual"][i], **_tolerance(implementation)
            )
        if mode != "nearest":
            close(grads["expected"][2], grads["actual"][2], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("layout", ["stepped", "expanded"])
def test_non_dense_image_gradient_matches_torch(implementation, layout):
    """An image whose gradient can't share its strides (copied for the backward)."""
    base = _image(2, torch.float32, 2)
    coords = _coords(2)
    grads = {}
    for key, (backend, dev) in _runs(implementation):
        leaf = base.detach().to(dev).requires_grad_(True)
        image = (
            leaf[:, ::2, 1::2] if layout == "stepped" else leaf[:1].expand(base.shape)
        )
        with use_backend(backend):
            out = SAMPLE[2](image, coords.to(dev), interpolation="bicubic")
        (
            out * torch.linspace(-1, 1, out.numel(), device=dev).reshape(out.shape)
        ).sum().backward()
        grads[key] = leaf.grad.cpu()
    close(grads["expected"], grads["actual"], **_tolerance(implementation))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("layout", STRIDED_LAYOUTS)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_strided_values_and_coordinates_insert_matches_torch(
    implementation, layout, ndim, dtype
):
    flat = _coords(ndim)
    coords, dense_coords = laid_out(
        flat.reshape(-1, ndim) if ndim > 1 else flat.flatten(), layout
    )
    values, dense_values = laid_out(
        random_image(1, dtype, None, shape=(N[0] * N[1], 2)), layout
    )
    for mode in INSERT_MODES[ndim]:
        results = {}
        for key, (backend, dev) in _runs(implementation):
            given = key == "actual"
            v = on_device(values, dev) if given else dense_values
            c = on_device(coords, dev) if given else dense_coords
            image = torch.zeros((2, *SHAPES[ndim]), dtype=dtype, device=dev)
            with use_backend(backend):
                out, weights = INSERT[ndim](v, c, image, interpolation=mode)
            results[key] = (out.cpu(), weights.cpu())
        close(
            results["expected"][0], results["actual"][0], **_tolerance(implementation)
        )
        close(
            results["expected"][1], results["actual"][1], **_tolerance(implementation)
        )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_strided_insert_gradients_match_torch(implementation, dtype):
    """Values given channel-first (transposed), permuted coordinates."""
    ndim = 2
    values_cf = random_image(1, dtype, None, shape=(2, N[0] * N[1]))  # (c, n)
    coords = grid_first(_coords(ndim))
    grads = {}
    for key, (backend, dev) in _runs(implementation):
        v_leaf = values_cf.detach().to(dev).requires_grad_(True)
        c_leaf = coords.detach().to(dev).requires_grad_(True)
        crd = grid_last(c_leaf)  # (n0, n1, 2) view of axis-first coordinates
        values = v_leaf.T.reshape(*crd.shape[:-1], 2)  # a view: (n0, n1, c)
        image = torch.zeros((2, *SHAPES[ndim]), dtype=dtype, device=dev)
        with use_backend(backend):
            out, weights = INSERT[ndim](values, crd, image, interpolation="bilinear")
        w = torch.linspace(-1, 1, out.numel(), device=dev).reshape(out.shape)
        loss = (out * w).real.sum() + (weights * w[0].real).sum()
        loss.backward()
        grads[key] = (v_leaf.grad.cpu(), c_leaf.grad.cpu())
    close(grads["expected"][0], grads["actual"][0], **_tolerance(implementation))
    close(grads["expected"][1], grads["actual"][1], rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# many samples: enough for the CPU gather kernels to run on several threads.
# (The scatter kernels stay serial for images this small; their partitioned
# multi-threaded path needs a cache-exceeding target, see test_mojo_cpu_threads.)
# ---------------------------------------------------------------------------

N_PARTITIONED = (300, 250)  # 75k samples


@requires_mojo
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_insert_many_samples_matches_torch(ndim, dtype):
    coords = _coords(ndim, n=N_PARTITIONED, seed=11)
    values = torch.randn((*N_PARTITIONED, 2), dtype=dtype)
    for mode in INSERT_MODES[ndim]:
        results = {}
        for key, backend in (("expected", "reference"), ("actual", "mojo")):
            image = torch.zeros((2, *SHAPES[ndim]), dtype=dtype)
            weights = torch.zeros(SHAPES[ndim])
            with use_backend(backend):
                img, w = INSERT[ndim](
                    values, coords, image, weights, interpolation=mode
                )
            results[key] = (img, w)
        # sums of ~thousands of terms per voxel: allow float32 accumulation error
        close(results["expected"][0], results["actual"][0], rtol=1e-3, atol=1e-3)
        close(results["expected"][1], results["actual"][1], rtol=1e-3, atol=1e-3)


@requires_mojo
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_sample_gradients_of_many_samples_match_torch(ndim):
    image = _image(ndim, torch.float32, 2)
    coords = _coords(ndim, n=N_PARTITIONED, seed=12)
    for mode in SAMPLE_MODES[ndim]:
        grads = {}
        for key, backend in (("expected", "reference"), ("actual", "mojo")):
            img = image.clone().requires_grad_(True)
            crd = coords.clone().requires_grad_(True)
            with use_backend(backend):
                out = SAMPLE[ndim](img, crd, interpolation=mode)
            (
                out * torch.linspace(-1, 1, out.numel()).reshape(out.shape)
            ).sum().backward()
            grads[key] = (img.grad, crd.grad)
        close(grads["expected"][0], grads["actual"][0], rtol=1e-3, atol=1e-3)
        if mode != "nearest":
            close(grads["expected"][1], grads["actual"][1], rtol=1e-3, atol=1e-3)
        # samples outside the image get exactly zero coordinate gradient
        outside = ~torch.all(
            (coords.reshape(-1, ndim) >= 0)
            & (coords.reshape(-1, ndim) <= torch.tensor(SHAPES[ndim]) - 1),
            dim=-1,
        )
        assert torch.count_nonzero(grads["actual"][1].reshape(-1, ndim)[outside]) == 0
