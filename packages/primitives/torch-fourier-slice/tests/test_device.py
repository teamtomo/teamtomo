"""The stream handed to the GPU kernels, and their ordering with torch's own ops."""

import pytest
import torch

import torch_fourier_slice as tfs
from torch_fourier_slice._backend import _device, _loader


def test_default_cuda_stream_is_passed_as_the_legacy_alias(monkeypatch):
    """torch reports its default stream as 0, which the kernels read as "Metal:
    use your own stream and synchronise the context" -- blocking every launch."""
    monkeypatch.setattr(_device, "_cuda_raw_stream", lambda device: 0)

    assert _device.stream_address(torch.device("cuda:0")) == _device._CU_STREAM_LEGACY
    assert _device._CU_STREAM_LEGACY != 0


def test_user_cuda_stream_is_passed_through(monkeypatch):
    monkeypatch.setattr(_device, "_cuda_raw_stream", lambda device: 0x7F00DEADBEEF)

    assert _device.stream_address(torch.device("cuda:1")) == 0x7F00DEADBEEF


def test_metal_has_no_stream_handoff():
    assert _device.stream_address(torch.device("mps")) == 0


needs_cuda_kernels = pytest.mark.skipif(
    not torch.cuda.is_available() or _loader.load_error("gpu") is not None,
    reason="needs the Mojo GPU kernels and a CUDA device",
)


@needs_cuda_kernels
@pytest.mark.parametrize("stream", ["default", "user"])
def test_launches_are_ordered_with_surrounding_torch_ops(stream):
    """A kernel must see the torch write queued just before it, and the torch
    read queued just after must see its output, without any synchronisation."""
    device = torch.device("cuda")
    volume_rfft = torch.zeros(96, 96, 49, dtype=torch.complex64, device=device)
    rotations = torch.eye(3, device=device)[None]

    def run():
        seen = []
        for value in range(1, 41):
            volume_rfft.fill_(float(value))  # queued on torch's stream
            slices = tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)
            seen.append(slices[0, 3, 3].real.clone())  # queued right after
        return torch.stack(seen).cpu()

    if stream == "user":
        with torch.cuda.stream(torch.cuda.Stream(device)):
            seen = run()
    else:
        assert torch.cuda.current_stream(device).cuda_stream == 0
        seen = run()
    assert torch.allclose(seen, torch.arange(1.0, 41.0), atol=1e-4)
