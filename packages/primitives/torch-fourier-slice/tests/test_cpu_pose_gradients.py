"""The CPU pose-gradient kernels' per-pose accumulation.

Every pixel of a pose adds to the same few gradient cells, and the cells of
neighbouring poses share cache lines. The CPU workers therefore sum a pose's
pixels locally and add the sum to its cells once (per-pixel adds made workers
on different poses fight over those lines). These pin what that must keep:
a pose's gradient does not depend on the poses it is batched with, and poses
broadcast over several volumes still sum over the volumes.
"""

import pytest
import torch
from _ops import assert_close, requires_mojo

from torch_fourier_slice._backend._line_2d import run_line_2d_pose_grad
from torch_fourier_slice._backend._line_3d import run_line_3d_pose_grad
from torch_fourier_slice._backend._slice_3d import run_slice_3d_pose_grad

pytestmark = requires_mojo

N = 20
W = N // 2 + 1
BV = 3  # volumes / images
BP = 37  # poses: more than cores on most machines, so workers take several


def _inputs(family: str, bv: int = 1, seed: int = 0) -> dict:
    """Arguments of the family's pose-gradient op, ``(bv, BP, ...)`` poses."""
    g = torch.Generator().manual_seed(seed)

    def unit(ndim: int) -> torch.Tensor:
        return torch.nn.functional.normalize(
            torch.randn(bv, BP, ndim, generator=g), dim=-1
        )

    volume = torch.randn(bv, N, N, W, dtype=torch.complex64, generator=g)
    lines = torch.randn(bv, BP, W, dtype=torch.complex64, generator=g)
    if family == "slice_3d":
        return {
            "field": volume,
            "poses": torch.linalg.qr(torch.randn(bv, BP, 3, 3, generator=g))[0],
            "pixels": torch.randn(bv, BP, N, W, dtype=torch.complex64, generator=g),
            "shifts_2d": torch.randn(bv, BP, 2, generator=g),
            "shifts_3d": torch.randn(bv, BP, 3, generator=g),
        }
    if family == "line_3d":
        return {
            "field": volume,
            "poses": unit(3),
            "pixels": lines,
            "shifts_3d": torch.randn(bv, BP, 3, generator=g),
        }
    return {
        "field": torch.randn(bv, N, W, dtype=torch.complex64, generator=g),
        "poses": unit(2),
        "pixels": lines,
        "shifts_2d": torch.randn(bv, BP, 2, generator=g),
    }


def _pose_grad(family: str, inputs: dict, insert: bool, interpolation: str) -> list:
    """The family's pose gradients (those it computes), as a list of tensors."""
    kwargs = {"fftfreq_max": 0.5, "interpolation": interpolation, "insert": insert}
    field, poses, pixels = inputs["field"], inputs["poses"], inputs["pixels"]
    if family == "slice_3d":
        grads = run_slice_3d_pose_grad(
            field,
            poses,
            inputs["shifts_2d"],
            pixels,
            shifts_3d=inputs["shifts_3d"],
            ewald_curvature=1e-3,
            **kwargs,
        )
    elif family == "line_3d":
        grads = run_line_3d_pose_grad(
            field, poses, pixels, shifts_3d=inputs["shifts_3d"], **kwargs
        )
    else:
        grads = run_line_2d_pose_grad(
            field, poses, pixels, shifts_2d=inputs["shifts_2d"], **kwargs
        )
    return [grad for grad in grads if grad is not None]


def _select(inputs: dict, volume: slice, pose: slice) -> dict:
    """The inputs of some volumes and some poses."""
    return {
        key: value[volume] if key == "field" else value[volume, pose].contiguous()
        for key, value in inputs.items()
    }


FAMILIES = ["slice_3d", "line_3d", "line_2d"]


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("insert", [False, True], ids=["extract", "insert"])
@pytest.mark.parametrize("family", FAMILIES)
def test_pose_gradient_is_independent_of_the_batch(family, insert, interpolation):
    """A pose's gradient in a batch is, bit for bit, the one it gets alone."""
    inputs = _inputs(family)
    batched = _pose_grad(family, inputs, insert, interpolation)
    assert all(torch.any(grad != 0) for grad in batched)

    for i_bp in (0, 1, BP // 2, BP - 1):
        alone = _pose_grad(
            family,
            _select(inputs, slice(None), slice(i_bp, i_bp + 1)),
            insert,
            interpolation,
        )
        for grad, grad_alone in zip(batched, alone, strict=True):
            assert torch.equal(grad[:, i_bp : i_bp + 1], grad_alone)


@pytest.mark.parametrize("insert", [False, True], ids=["extract", "insert"])
@pytest.mark.parametrize("family", FAMILIES)
def test_pose_gradient_is_repeatable(family, insert):
    """Per-volume poses: every cell is one worker's sum, so runs agree exactly."""
    inputs = _inputs(family, bv=BV)
    first = _pose_grad(family, inputs, insert, "linear")
    second = _pose_grad(family, inputs, insert, "linear")
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("insert", [False, True], ids=["extract", "insert"])
@pytest.mark.parametrize("family", FAMILIES)
def test_broadcast_pose_gradient_sums_over_the_volumes(family, insert):
    """Poses shared by several volumes: workers on different volumes add to
    the same cells, and the total is the sum of the volumes' gradients."""
    inputs = _inputs(family, bv=BV)
    shared = {
        key: value if key in ("field", "pixels") else value[:1].contiguous()
        for key, value in inputs.items()
    }
    broadcast = _pose_grad(family, shared, insert, "linear")

    per_volume = [
        _pose_grad(
            family,
            {
                key: value[i_bv : i_bv + 1] if key in ("field", "pixels") else value
                for key, value in shared.items()
            },
            insert,
            "linear",
        )
        for i_bv in range(BV)
    ]
    for i, grad in enumerate(broadcast):
        assert grad.shape[0] == 1
        expected = sum(grads[i] for grads in per_volume)
        assert_close(grad, expected, rtol=1e-5)
