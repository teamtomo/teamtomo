"""The torch reference on MPS: the same results and gradients as on the CPU.

The reference is what an MPS tensor runs wherever the Mojo GPU kernels are
missing, so it must run there whatever ops MPS lacks (complex ``gather``, for
one). Each operator is compared with its CPU result, with the default cutoff
(only the pixels inside it are computed) and without one.
"""

import pytest
import torch
from _ops import (
    DATA_INPUT,
    OPS,
    assert_close,
    op_inputs,
    run_op,
    targets_like,
)

from torch_fourier_slice import reference

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="no MPS device"
)

RTOL = 1e-4


def _loss(outputs, targets) -> torch.Tensor:
    """``sum Re[conj(output) target]`` over the outputs (complex or real)."""
    return sum(
        (o.conj() * t).real.sum() if o.is_complex() else (o * t).sum()
        for o, t in zip(outputs, targets, strict=True)
    )


def _on(tensors: dict, device: str) -> dict:
    return {key: value.to(device) for key, value in tensors.items()}


def _assert_matches_cpu(call, tensors: dict) -> None:
    """``call(tensors)`` and its gradients on MPS against the CPU."""

    def outputs_and_grads(device):
        leaves = {
            key: value.detach().to(device).requires_grad_(True)
            for key, value in tensors.items()
        }
        outputs = call(leaves)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        _loss(outputs, targets_like(outputs)).backward()
        return outputs, {key: leaf.grad for key, leaf in leaves.items()}

    (cpu, cpu_grads), (mps, mps_grads) = (
        outputs_and_grads("cpu"),
        outputs_and_grads("mps"),
    )
    for actual, expected in zip(mps, cpu, strict=True):
        assert actual.device.type == "mps"
        assert_close(actual.detach().cpu(), expected.detach(), RTOL)
    for key, expected in cpu_grads.items():
        actual = mps_grads[key]
        assert (actual is None) == (expected is None), key
        if expected is not None:
            assert_close(actual.cpu(), expected, RTOL)


@pytest.mark.parametrize("fftfreq_max", [0.5, None])
@pytest.mark.parametrize("name", OPS)
def test_rfft_operators_match_cpu(name, fftfreq_max):
    tensors, static = op_inputs(name)
    static = {**static, "fftfreq_max": fftfreq_max}
    _assert_matches_cpu(lambda leaves: run_op(reference, name, leaves, static), tensors)


@pytest.mark.parametrize("name", OPS)
def test_lazily_conjugated_data_matches_cpu(name):
    tensors, static = op_inputs(name)
    data = DATA_INPUT[name]

    def call(leaves):
        leaves = {**leaves, data: leaves[data].conj()}
        assert leaves[data].is_conj()
        return run_op(reference, name, leaves, static)

    _assert_matches_cpu(call, tensors)


def _rotations(n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(2)
    return torch.linalg.qr(torch.randn(n, 3, 3, generator=g))[0].contiguous()


def _directions(n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(3)
    directions = torch.randn(n, 2, generator=g)
    return directions / directions.norm(dim=-1, keepdim=True)


def test_project_3d_to_2d_matches_cpu():
    g = torch.Generator().manual_seed(0)
    tensors = {
        "volume": torch.randn(16, 16, 16, generator=g),
        "rotation_matrices": _rotations(3),
    }
    _assert_matches_cpu(lambda t: reference.project_3d_to_2d(**t), tensors)


def test_backproject_2d_to_3d_matches_cpu():
    g = torch.Generator().manual_seed(0)
    tensors = {
        "images": torch.randn(3, 16, 16, generator=g),
        "rotation_matrices": _rotations(3),
    }
    _assert_matches_cpu(lambda t: reference.backproject_2d_to_3d(**t), tensors)


def test_project_2d_to_1d_matches_cpu():
    g = torch.Generator().manual_seed(0)
    tensors = {
        "image": torch.randn(16, 16, generator=g),
        "directions": _directions(3),
    }
    _assert_matches_cpu(lambda t: reference.project_2d_to_1d(**t), tensors)
