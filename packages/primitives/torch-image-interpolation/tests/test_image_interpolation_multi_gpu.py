"""Each GPU gets its own Mojo ``DeviceSession``.

A GPU kernel receives raw device addresses and a stream handle, which are only
valid in the context of the device the tensors live on. The session selection
and the launch dispatch are tested with dummy devices (they run on any machine,
also without Mojo or a GPU); the kernels themselves on a second GPU where there
is one.
"""

import types

import pytest
import torch

from torch_image_interpolation import (
    insert_into_image_3d,
    sample_image_3d,
    use_backend,
)
from torch_image_interpolation._mojo_backend import _gpu, _kernels, _ops


class _DummySession:
    """Stands in for the Mojo ``DeviceSession``: records the device it is for."""

    def __init__(self, device_id=0):
        self.device_id = device_id


class _DummyBuffer:
    """Stands in for a tensor on a device this machine may not have."""

    def __init__(self, device):
        self.device = torch.device(device)


@pytest.fixture
def dummy_gpu(monkeypatch):
    """Fake the GPU kernels module: sessions and launches are only recorded."""
    launches = []

    def _record(session, bufs, params, addrs):
        launches.append((session, addrs))

    fake = types.SimpleNamespace(
        DeviceSession=_DummySession, sample_forward_gpu=_record
    )
    monkeypatch.setattr(_kernels, "gpu_kernels", lambda: fake)
    monkeypatch.setattr(_ops, "gpu_kernels", lambda: fake)
    monkeypatch.setattr(_ops, "prepare_launch", lambda device, bufs: (str(device),))
    monkeypatch.setattr(_kernels, "_sessions", {})
    return launches


def test_each_cuda_index_gets_its_own_session(dummy_gpu):
    sessions = {index: _kernels.device_session(index) for index in (0, 1, 3)}
    for index, session in sessions.items():
        assert session.device_id == index
        # cached: one session (one DeviceContext) per device for the process
        assert _kernels.device_session(index) is session
    assert len({id(session) for session in sessions.values()}) == 3


def test_bare_cuda_uses_torchs_current_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

    assert _gpu.device_index(torch.device("cuda")) == 2
    assert _gpu.device_index(torch.device("cuda:1")) == 1
    assert _gpu.device_index(torch.device("mps")) == 0


def test_launch_uses_the_session_of_the_buffers_device(dummy_gpu):
    """A launch for buffers on ``cuda:1`` must not go through device 0's session."""
    for device in ("cuda:1", "cuda:0", "cuda:1"):
        _ops._launch("sample_forward", (_DummyBuffer(device),), params=None)

    assert [session.device_id for session, _ in dummy_gpu] == [1, 0, 1]
    assert [addrs for _, addrs in dummy_gpu] == [("cuda:1",), ("cuda:0",), ("cuda:1",)]
    assert dummy_gpu[0][0] is dummy_gpu[2][0]  # the cached session, reused


# ---------------------------------------------------------------------------
# the real kernels on a second GPU
# ---------------------------------------------------------------------------

needs_two_gpus = pytest.mark.skipif(
    # `load_error`: a failed GPU build must skip, not warn while collecting
    torch.cuda.device_count() < 2 or _kernels.load_error("gpu") is not None,
    reason="needs the Mojo GPU kernels and two CUDA devices",
)


@needs_two_gpus
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_kernels_match_torch_on_every_gpu(dtype):
    """Alternating devices, so each launch must pick its own device's session."""
    g = torch.Generator().manual_seed(0)
    image_cpu = torch.randn(11, 13, 17, generator=g).to(dtype)
    coords_cpu = torch.rand(500, 3, generator=g) * torch.tensor([10.0, 12.0, 16.0])
    for index in (1, 0, 1):
        device = torch.device("cuda", index)
        image, coords = image_cpu.to(device), coords_cpu.to(device)
        results = {}
        for backend in ("torch", "mojo"):
            with use_backend(backend):
                samples = sample_image_3d(image, coords)
                inserted, weights = insert_into_image_3d(
                    samples, coords, torch.zeros_like(image)
                )
            results[backend] = (samples, inserted, weights)
        for mojo, expected in zip(results["mojo"], results["torch"], strict=True):
            assert mojo.device == device
            assert torch.allclose(mojo, expected, atol=1e-5)


@needs_two_gpus
def test_gradients_match_torch_on_the_second_gpu():
    device = torch.device("cuda", 1)
    g = torch.Generator().manual_seed(1)
    grads = {}
    for backend in ("torch", "mojo"):
        image = torch.randn(11, 13, 17, generator=g.manual_seed(1)).to(device)
        coords = (
            torch.rand(200, 3, generator=g) * torch.tensor([10.0, 12.0, 16.0])
        ).to(device)
        image.requires_grad_(True)
        coords.requires_grad_(True)
        with use_backend(backend):
            sample_image_3d(image, coords).pow(2).sum().backward()
        grads[backend] = (image.grad, coords.grad)
    for mojo, expected in zip(grads["mojo"], grads["torch"], strict=True):
        assert mojo.device == device
        assert torch.allclose(mojo, expected, atol=1e-4)
