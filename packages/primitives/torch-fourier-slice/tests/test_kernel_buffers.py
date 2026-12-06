"""The buffers the Python ops hand the kernels.

An unweighted insertion (every volume-gradient backward is one) once allocated
and zeroed a weight volume and a slice-sized block of weights that the kernel
never touches without weights: at n = 256 the allocation cost more than the
kernel. The kernels only need a valid address there.
"""

import pytest
import torch
from _ops import DEVICES, INSERTIONS, N, assert_close, op_inputs, requires_mojo, run_op

import torch_fourier_slice
from torch_fourier_slice import reference
from torch_fourier_slice._backend import _line_2d, _line_3d, _slice_3d

pytestmark = requires_mojo

# each family's backend module and raw scatter op
SCATTER = {
    "insert_central_slices_rfft_3d": (_slice_3d, "run_insert_slices_3d"),
    "insert_central_lines_rfft_3d": (_line_3d, "run_insert_lines_3d"),
    "insert_central_lines_rfft_2d": (_line_2d, "run_insert_lines_2d"),
}
EXTRACTION_OF = {
    "insert_central_slices_rfft_3d": "extract_central_slices_rfft_3d",
    "insert_central_lines_rfft_3d": "extract_central_lines_rfft_3d",
    "insert_central_lines_rfft_2d": "extract_central_lines_rfft_2d",
}


class _RecordingKernels:
    """The kernel module, recording the buffers of every entry point called."""

    def __init__(self, module, calls: list):
        self._module = module
        self._calls = calls

    def __getattr__(self, name: str):
        function = getattr(self._module, name)

        def call(*args):
            bufs = args[1] if name.endswith("_gpu") else args[0]
            self._calls.append((name, bufs))
            return function(*args)

        return call


@pytest.fixture
def kernel_calls(monkeypatch) -> list:
    """``(entry point, buffers)`` of every kernel call made during the test."""
    calls: list = []
    for backend_module in (_slice_3d, _line_3d, _line_2d):
        recording = _RecordingKernels(backend_module.kernels(), calls)
        monkeypatch.setattr(
            backend_module, "kernels", lambda recording=recording: recording
        )
    return calls


def _scatter_calls(kernel_calls: list) -> list:
    return [
        bufs
        for name, bufs in kernel_calls
        if name.startswith("insert_") and "grad" not in name
    ]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", INSERTIONS)
def test_unweighted_scatter_allocates_no_weight_buffers(name, device, kernel_calls):
    """The volume gradient of an extraction: a scatter with no weights."""
    extraction = EXTRACTION_OF[name]
    tensors, static = op_inputs(extraction, device)
    data = next(iter(tensors))  # the volume / image
    leaves = {**tensors, data: tensors[data].clone().requires_grad_(True)}
    (slices,) = run_op(torch_fourier_slice, extraction, leaves, static)
    slices.abs().pow(2).sum().backward()

    (bufs,) = _scatter_calls(kernel_calls)
    weights, weight_volume = bufs[1], bufs[-1]
    assert weights.numel() == 1
    assert weight_volume.numel() == 1
    assert str(weights.device).startswith(device)

    # and the gradient is the reference's
    reference_leaves = {**tensors, data: tensors[data].clone().requires_grad_(True)}
    (expected,) = run_op(reference, extraction, reference_leaves, static)
    expected.abs().pow(2).sum().backward()
    assert_close(leaves[data].grad, reference_leaves[data].grad, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", INSERTIONS)
def test_weighted_scatter_gets_full_weight_buffers(name, device, kernel_calls):
    """With weights the kernel reads them and fills a weight volume."""
    tensors, static = op_inputs(name, device)
    volume, weight_volume = run_op(torch_fourier_slice, name, tensors, static)

    (bufs,) = _scatter_calls(kernel_calls)
    assert bufs[1].shape[1:] == tensors["weights"].shape
    assert bufs[-1].shape[1:] == weight_volume.shape
    assert weight_volume.shape == volume.shape
    assert weight_volume.abs().sum() > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", INSERTIONS)
def test_raw_scatter_returns_no_weight_volume_without_weights(name, device):
    """The raw op: ``(volume, None)``, the volume that of the weighted call."""
    tensors, _ = op_inputs(name, device)
    module, op = SCATTER[name]
    data = next(iter(tensors.values())).unsqueeze(0)  # (bv = 1, bp, ...)
    poses = tensors["rotation_matrices" if "slices" in name else "directions"]
    shape = (N, N // 2 + 1) if name.endswith("2d") else (N, N, N // 2 + 1)

    volume, none = getattr(module, op)(data, poses, shape)
    weighted, weight_volume = getattr(module, op)(
        data, poses, shape, weights=tensors["weights"].unsqueeze(0)
    )

    assert none is None
    assert weight_volume.shape == volume.shape
    assert_close(volume, weighted, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_slice_weight_gradient_takes_three_buffers(device, kernel_calls):
    """The weight-gradient gather: volume gradient, rotations, output; no shifts."""
    name = "insert_central_slices_rfft_3d"
    tensors, static = op_inputs(name, device)
    leaves = {**tensors, "weights": tensors["weights"].clone().requires_grad_(True)}
    _, weight_volume = run_op(torch_fourier_slice, name, leaves, static)
    weight_volume.pow(2).sum().backward()

    calls = [bufs for entry, bufs in kernel_calls if "weight_grad" in entry]
    assert [len(bufs) for bufs in calls] == [3]

    reference_leaves = {
        **tensors,
        "weights": tensors["weights"].clone().requires_grad_(True),
    }
    _, expected = run_op(reference, name, reference_leaves, static)
    expected.pow(2).sum().backward()
    assert torch.any(leaves["weights"].grad != 0)
    assert_close(leaves["weights"].grad, reference_leaves["weights"].grad, rtol=1e-4)
