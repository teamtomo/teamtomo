"""An empty batch of poses: empty or zero outputs, on every device.

The GPU launchers once handed ``enqueue_function`` an empty grid, which it
rejects ("Dim value grid_dim.x must be a positive number"), while the CPU
kernels and the torch reference returned the empty result.

Only the rfft-level operators: in the real-space layer (``project_3d_to_2d``
...) torch's own FFT rejects an empty batch, on either backend.
"""

import pytest
import torch
from _ops import (
    DEVICES,
    OPS,
    gradients,
    op_inputs,
    record_kernel_calls,
    requires_mojo,
    run_op,
)

import torch_fourier_slice
from torch_fourier_slice import reference

pytestmark = requires_mojo

GPU_ENTRY_POINTS = {
    f"{name}_gpu"
    for family in (
        "central_slices_rfft_3d",
        "central_lines_rfft_3d",
        "central_lines_rfft_2d",
    )
    for name in (
        f"extract_{family}",
        f"insert_{family}",
        f"extract_{family}_pose_grad",
        f"insert_{family}_pose_grad",
        f"insert_{family}_weight_grad",
    )
}


def _loss(outputs) -> torch.Tensor:
    return sum(output.abs().pow(2).sum() + output.real.sum() for output in outputs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", OPS)
def test_no_poses(name, device):
    """Zero poses: the reference's (empty or zero) outputs and gradients."""
    tensors, static = op_inputs(name, device, bp=0)

    outputs = run_op(torch_fourier_slice, name, tensors, static)
    expected = run_op(reference, name, tensors, static)
    for out, exp in zip(outputs, expected, strict=True):
        assert out.shape == exp.shape
        assert out.dtype == exp.dtype
        assert out.device == exp.device
        assert torch.equal(out, exp)
        assert not out.any()

    actual_grads = gradients(torch_fourier_slice, name, tensors, static, _loss)
    expected_grads = gradients(reference, name, tensors, static, _loss)
    for key in tensors:
        assert actual_grads[key].shape == expected_grads[key].shape
        assert torch.equal(actual_grads[key], expected_grads[key])
        assert not actual_grads[key].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("user_stream", [False, True])
def test_no_poses_reaches_every_gpu_entry_point(monkeypatch, user_stream):
    """All 15 GPU entry points take an empty batch, on torch's default stream
    and on a user stream (two branches of each launcher)."""
    calls = record_kernel_calls(monkeypatch)

    def run_all():
        for name in OPS:
            tensors, static = op_inputs(name, "cuda", bp=0)
            grads = gradients(torch_fourier_slice, name, tensors, static, _loss)
            assert all(not grad.any() for grad in grads.values())

    if user_stream:
        with torch.cuda.stream(torch.cuda.Stream()):
            run_all()
    else:
        run_all()

    assert {call.name for call in calls} == GPU_ENTRY_POINTS
