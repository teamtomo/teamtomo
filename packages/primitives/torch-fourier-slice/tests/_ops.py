"""The six rfft-level operators, each with one set of valid inputs (test helper).

For tests that check a property of every operator on every backend and device:
:func:`op_inputs` gives the tensors of a valid call (every one of them
differentiable) and its other arguments, :func:`run_op` calls it.
"""

from __future__ import annotations

from typing import NamedTuple

import pytest
import torch

import torch_fourier_slice

N = 12  # real-space side of every volume, image and line
W = N // 2 + 1  # its rfft width
BP = 3  # poses

EXTRACTIONS = (
    "extract_central_slices_rfft_3d",
    "extract_central_lines_rfft_3d",
    "extract_central_lines_rfft_2d",
)
INSERTIONS = (
    "insert_central_slices_rfft_3d",
    "insert_central_lines_rfft_3d",
    "insert_central_lines_rfft_2d",
)
OPS = EXTRACTIONS + INSERTIONS
# the complex data each operator reads: the volume / image, or the slices / lines
DATA_INPUT = {
    "extract_central_slices_rfft_3d": "volume_rfft",
    "extract_central_lines_rfft_3d": "volume_rfft",
    "extract_central_lines_rfft_2d": "image_rfft",
    "insert_central_slices_rfft_3d": "image_rfft",
    "insert_central_lines_rfft_3d": "lines",
    "insert_central_lines_rfft_2d": "lines",
}

requires_mojo = pytest.mark.skipif(
    not torch_fourier_slice.mojo_kernels_available(),
    reason="mojo package not installed / kernels failed to compile",
)


def _gpu_device() -> str | None:
    """The GPU device of this machine (``"mps"`` or ``"cuda"``), or None."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return None


def _kernels_unavailable_reason() -> str | None:
    """Why the Mojo CPU or GPU kernels can't be tested here, or None if they can."""
    from torch_fourier_slice._backend import _loader

    # `load_error` rather than `mojo_kernels_available`: a GPU build that fails
    # must skip these, not warn (an error under this package's pytest
    # configuration) while the module is collected
    for kind in ("cpu", "gpu"):
        error = _loader.load_error(kind)
        if error is not None:
            summary = str(error).strip().splitlines()[0]
            return (
                f"needs the Mojo {kind.upper()} kernels, which are unavailable: "
                f"{summary}"
            )
    return None


def mojo_gpu_device() -> str | None:
    """The GPU device (``"mps"`` or ``"cuda"``) the Mojo GPU kernels run on, or None.

    None also where the CPU or the GPU kernels didn't build or load (e.g. no
    Metal Toolchain): a GPU tensor then runs the torch reference, and a test of
    the GPU kernels would compare that instead.
    """
    device = _gpu_device()
    if device is None or _kernels_unavailable_reason() is not None:
        return None
    return device


def _gpu_skip_reason() -> str | None:
    if _gpu_device() is None:
        return "no GPU (CUDA or MPS) device"
    return _kernels_unavailable_reason()


def _cuda_skip_reason() -> str | None:
    if not torch.cuda.is_available():
        return "no CUDA device"
    return _kernels_unavailable_reason()


# skipped with the reason, so that the `-rs` summary shows what a run left out
_GPU_SKIP = _gpu_skip_reason()
requires_mojo_gpu = pytest.mark.skipif(_GPU_SKIP is not None, reason=_GPU_SKIP or "")
_CUDA_SKIP = _cuda_skip_reason()
requires_mojo_cuda = pytest.mark.skipif(_CUDA_SKIP is not None, reason=_CUDA_SKIP or "")
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=requires_mojo_cuda,
    ),
]


def _complex(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.complex64, generator=generator)


def _rotations(generator: torch.Generator, n: int) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(n, 3, 3, generator=generator))[0].contiguous()


def _directions(generator: torch.Generator, n: int, ndim: int) -> torch.Tensor:
    directions = torch.randn(n, ndim, generator=generator)
    return directions / directions.norm(dim=-1, keepdim=True)


def op_inputs(
    name: str, device: str = "cpu", bp: int = BP, seed: int = 0
) -> tuple[dict[str, torch.Tensor], dict]:
    """``(tensors, static)``: the tensor arguments of a valid call and the rest.

    Every tensor is differentiable. ``bp`` poses (``0`` gives an empty batch).
    """
    g = torch.Generator().manual_seed(seed)
    static: dict = {}
    if name == "extract_central_slices_rfft_3d":
        tensors = {
            "volume_rfft": _complex(g, N, N, W),
            "rotation_matrices": _rotations(g, bp),
            "shifts_2d": torch.randn(bp, 2, generator=g),
            "shifts_3d": torch.randn(bp, 3, generator=g),
        }
    elif name == "extract_central_lines_rfft_3d":
        tensors = {
            "volume_rfft": _complex(g, N, N, W),
            "directions": _directions(g, bp, 3),
            "shifts_3d": torch.randn(bp, 3, generator=g),
        }
    elif name == "extract_central_lines_rfft_2d":
        tensors = {
            "image_rfft": _complex(g, N, W),
            "directions": _directions(g, bp, 2),
            "shifts_2d": torch.randn(bp, 2, generator=g),
        }
    elif name == "insert_central_slices_rfft_3d":
        tensors = {
            "image_rfft": _complex(g, bp, N, W),
            "rotation_matrices": _rotations(g, bp),
            "shifts_2d": torch.randn(bp, 2, generator=g),
            "shifts_3d": torch.randn(bp, 3, generator=g),
            "weights": torch.rand(bp, N, W, generator=g) + 0.5,
        }
        static = {"volume_shape": (N, N, N)}
    elif name == "insert_central_lines_rfft_3d":
        tensors = {
            "lines": _complex(g, bp, W),
            "directions": _directions(g, bp, 3),
            "shifts_3d": torch.randn(bp, 3, generator=g),
            "weights": torch.rand(bp, W, generator=g) + 0.5,
        }
        static = {"volume_shape": (N, N, N)}
    elif name == "insert_central_lines_rfft_2d":
        tensors = {
            "lines": _complex(g, bp, W),
            "directions": _directions(g, bp, 2),
            "shifts_2d": torch.randn(bp, 2, generator=g),
            "weights": torch.rand(bp, W, generator=g) + 0.5,
        }
        static = {"image_shape": (N, N)}
    else:
        raise KeyError(name)
    return {key: value.to(device) for key, value in tensors.items()}, static


def run_op(backend, name: str, tensors: dict, static: dict) -> tuple[torch.Tensor, ...]:
    """The outputs of ``backend``'s ``name``, always as a tuple."""
    outputs = getattr(backend, name)(**tensors, **static)
    return outputs if isinstance(outputs, tuple) else (outputs,)


def targets_like(outputs: tuple[torch.Tensor, ...], seed: int = 1) -> list:
    """A fixed random tensor per output, to pair it with in a loss."""
    g = torch.Generator().manual_seed(seed)
    return [
        torch.randn(o.shape, dtype=o.dtype, generator=g).to(o.device) for o in outputs
    ]


def gradients(backend, name: str, tensors: dict, static: dict, loss_fn) -> dict:
    """The gradient of ``loss_fn(outputs)`` w.r.t. every tensor argument."""
    leaves = {
        key: value.detach().clone().requires_grad_(True)
        for key, value in tensors.items()
    }
    loss_fn(run_op(backend, name, leaves, static)).backward()
    return {key: leaf.grad for key, leaf in leaves.items()}


class KernelCall(NamedTuple):
    """One call of a Mojo kernel entry point, as the Python ops made it."""

    name: str
    bufs: tuple[torch.Tensor, ...]
    params: tuple  # the call's KernelParams


def record_kernel_calls(monkeypatch) -> list[KernelCall]:
    """Record every kernel call the backend makes for the rest of the test.

    Wraps the kernel module the three families' ops call (CPU entry points take
    ``(bufs, params)``, GPU ones ``(session, bufs, params, addrs)``); the calls
    still run.
    """
    from torch_fourier_slice._backend import _line_2d, _line_3d, _slice_3d

    calls: list[KernelCall] = []

    class Recording:
        def __init__(self, load):
            self._load = load  # the module is loaded on first use

        def __getattr__(self, name: str):
            function = getattr(self._load(), name)

            def call(*args):
                bufs, params = args[1:3] if name.endswith("_gpu") else args[:2]
                calls.append(KernelCall(name, bufs, params))
                return function(*args)

            return call

    for backend_module in (_slice_3d, _line_3d, _line_2d):
        for getter in ("cpu_kernels", "gpu_kernels"):
            recording = Recording(getattr(backend_module, getter))
            monkeypatch.setattr(
                backend_module, getter, lambda recording=recording: recording
            )
    return calls


def assert_close(actual: torch.Tensor, expected: torch.Tensor, rtol: float) -> None:
    """Agree to ``rtol`` of the largest magnitude (float32, different sum order)."""
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    if expected.numel() == 0:
        return
    scale = expected.abs().max().clamp(min=1e-12)
    assert ((actual - expected).abs().max() / scale).item() < rtol
