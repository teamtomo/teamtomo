"""The Mojo kernels against the torch backend, on random inputs.

Values and first-order gradients of every operation, mode, dtype and device.
The torch backend runs on the CPU (torch has no 3D grid_sample backward on
MPS); the Mojo kernels on each device. About 15% of the coordinates are out of
bounds, so that the masking is exercised too.
"""

import pytest
import torch
from _interpolation_cases import (
    INSERT,
    INSERT_MODES,
    MOJO_DEVICES,
    SAMPLE,
    SAMPLE_MODES,
    close,
    random_image,
    requires_mojo,
    spilling_coords,
)

from torch_image_interpolation import use_backend

pytestmark = requires_mojo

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


def _tolerance(device):
    """How closely the Mojo kernels match the torch backend on ``device``.

    On the CPU the kernels add up their terms in a fixed order. On a GPU the
    atomic adds happen in a random order, so the rounding differs more.
    """
    return (
        {"rtol": 1e-4, "atol": 1e-4}
        if device == "cpu"
        else {"rtol": 1e-3, "atol": 1e-3}
    )


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("channels", [None, 2])
def test_sample_matches_torch(device, ndim, dtype, channels):
    image = _image(ndim, dtype, channels)
    coords = _coords(ndim)
    for mode in SAMPLE_MODES[ndim]:
        with use_backend("torch"):
            ref = SAMPLE[ndim](image, coords, interpolation=mode)
        with use_backend("mojo"):
            out = SAMPLE[ndim](image.to(device), coords.to(device), interpolation=mode)
        close(ref, out.cpu(), **_tolerance(device))


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_sample_gradients_match_torch(device, ndim, dtype):
    image = _image(ndim, dtype, 2)
    coords = _coords(ndim)
    for mode in SAMPLE_MODES[ndim]:
        grads = {}
        for backend, dev in (("torch", "cpu"), ("mojo", device)):
            img = image.detach().to(dev).requires_grad_(True)
            crd = coords.detach().to(dev).requires_grad_(True)
            with use_backend(backend):
                out = SAMPLE[ndim](img, crd, interpolation=mode)
            (
                out.real.sum() + 2 * out.imag.sum() if out.is_complex() else out.sum()
            ).backward()
            grads[backend] = (_cpu(img.grad), _cpu(crd.grad))
        close(grads["torch"][0], grads["mojo"][0], **_tolerance(device))
        if mode == "nearest":
            assert torch.count_nonzero(grads["mojo"][1]) == 0
        else:
            close(grads["torch"][1], grads["mojo"][1], rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# insertion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("channels", [None, 2])
@pytest.mark.parametrize("given_weights", [False, True])
def test_insert_matches_torch(device, ndim, dtype, channels, given_weights):
    coords = _coords(ndim)
    values = torch.randn(N + (() if channels is None else (channels,)), dtype=dtype)
    for mode in INSERT_MODES[ndim]:
        results = {}
        for backend, dev in (("torch", "cpu"), ("mojo", device)):
            image = (_image(ndim, dtype, channels, seed=7) * 0.1).to(dev)
            weights = torch.ones(SHAPES[ndim], device=dev) if given_weights else None
            with use_backend(backend):
                img, w = INSERT[ndim](
                    values.to(dev), coords.to(dev), image, weights, interpolation=mode
                )
            results[backend] = (img.cpu(), w.cpu())
        close(results["torch"][0], results["mojo"][0], **_tolerance(device))
        close(results["torch"][1], results["mojo"][1], **_tolerance(device))


@pytest.mark.parametrize("device", MOJO_DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_insert_gradients_match_torch(device, ndim, dtype):
    coords = _coords(ndim)
    values = torch.randn((*N, 2), dtype=dtype)
    for mode in INSERT_MODES[ndim]:
        grads = {}
        for backend, dev in (("torch", "cpu"), ("mojo", device)):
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
            grads[backend] = (_cpu(base.grad), _cpu(vals.grad), _cpu(crd.grad))
        close(grads["torch"][0], grads["mojo"][0], **_tolerance(device))
        close(grads["torch"][1], grads["mojo"][1], **_tolerance(device))
        if mode == "nearest":
            # rounding has no gradient: None on both paths, not zeros
            assert grads["torch"][2] is None and grads["mojo"][2] is None
        else:
            close(grads["torch"][2], grads["mojo"][2], rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# many samples: enough for the CPU gather kernels to run on several threads.
# (The scatter kernels stay serial for images this small; their partitioned
# multi-threaded path needs a cache-exceeding target, see test_mojo_cpu_threads.)
# ---------------------------------------------------------------------------

N_PARTITIONED = (300, 250)  # 75k samples


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_insert_many_samples_matches_torch(ndim, dtype):
    coords = _coords(ndim, n=N_PARTITIONED, seed=11)
    values = torch.randn((*N_PARTITIONED, 2), dtype=dtype)
    for mode in INSERT_MODES[ndim]:
        results = {}
        for backend in ("torch", "mojo"):
            image = torch.zeros((2, *SHAPES[ndim]), dtype=dtype)
            weights = torch.zeros(SHAPES[ndim])
            with use_backend(backend):
                img, w = INSERT[ndim](
                    values, coords, image, weights, interpolation=mode
                )
            results[backend] = (img, w)
        # sums of ~thousands of terms per voxel: allow float32 accumulation error
        close(results["torch"][0], results["mojo"][0], rtol=1e-3, atol=1e-3)
        close(results["torch"][1], results["mojo"][1], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_sample_gradients_of_many_samples_match_torch(ndim):
    image = _image(ndim, torch.float32, 2)
    coords = _coords(ndim, n=N_PARTITIONED, seed=12)
    for mode in SAMPLE_MODES[ndim]:
        grads = {}
        for backend in ("torch", "mojo"):
            img = image.clone().requires_grad_(True)
            crd = coords.clone().requires_grad_(True)
            with use_backend(backend):
                out = SAMPLE[ndim](img, crd, interpolation=mode)
            (
                out * torch.linspace(-1, 1, out.numel()).reshape(out.shape)
            ).sum().backward()
            grads[backend] = (img.grad, crd.grad)
        close(grads["torch"][0], grads["mojo"][0], rtol=1e-3, atol=1e-3)
        if mode != "nearest":
            close(grads["torch"][1], grads["mojo"][1], rtol=1e-3, atol=1e-3)
        # samples outside the image get exactly zero coordinate gradient
        outside = ~torch.all(
            (coords.reshape(-1, ndim) >= 0)
            & (coords.reshape(-1, ndim) <= torch.tensor(SHAPES[ndim]) - 1),
            dim=-1,
        )
        assert torch.count_nonzero(grads["mojo"][1].reshape(-1, ndim)[outside]) == 0
