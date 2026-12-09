"""The stream handed to the GPU kernels, and their ordering with torch's own ops."""

import pytest
import torch
from _ops import GPU_DEVICES, MOJO

import torch_fourier_slice as tfs
from torch_fourier_slice._backend import _device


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


@MOJO.requires("cuda")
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


@pytest.mark.parametrize("gpu", GPU_DEVICES)
def test_gpu_kernels_read_the_tensor_in_place(gpu):
    """Zero-copy: repeated projection matches CPU and reflects in-place edits.

    The GPU kernel reads the volume's device memory in place (no upload/cache),
    so projecting the same tensor twice is consistent and an in-place ``mul_``
    is picked up on the next call with no invalidation step.
    """
    dev = gpu
    torch.manual_seed(0)
    d = 32
    volume = torch.randn(d, d, d, dtype=torch.float32)
    rfft = torch.fft.rfftn(volume)
    gpu_rfft = rfft.to(dev)
    rot = torch.eye(3).reshape(1, 3, 3)

    cpu = tfs.extract_central_slices_rfft_3d(
        rfft, zyx_matrices=True, rotation_matrices=rot
    )
    first = tfs.extract_central_slices_rfft_3d(
        gpu_rfft, zyx_matrices=True, rotation_matrices=rot
    )
    second = tfs.extract_central_slices_rfft_3d(
        gpu_rfft, zyx_matrices=True, rotation_matrices=rot
    )
    assert torch.allclose(first.cpu(), cpu, atol=1e-4)
    assert torch.allclose(second.cpu(), cpu, atol=1e-4)

    # in-place mutation is read live on the next call
    gpu_rfft.mul_(2.0)
    after = tfs.extract_central_slices_rfft_3d(
        gpu_rfft, zyx_matrices=True, rotation_matrices=rot
    )
    assert torch.allclose(after.cpu(), 2 * cpu, atol=1e-3)
