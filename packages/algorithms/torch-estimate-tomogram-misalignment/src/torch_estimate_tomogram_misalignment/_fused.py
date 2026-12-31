"""The network's convolution blocks on fused Mojo GPU kernels.

`MisalignmentScorer.forward` hands over here when `use_fused_blocks` agrees. The
kernels (``_mojo/_blocks.mojo``) are built and cached on first use by
teamtomo-mojo-utils.
"""

from __future__ import annotations

import os
import pathlib
import warnings
from functools import cache
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from teamtomo_mojo_utils import KernelLoader
from teamtomo_mojo_utils.gpu import device_index, prepare_launch
from torch.autograd.function import once_differentiable

if TYPE_CHECKING:
    from torch import nn

KERNELS = KernelLoader(
    pathlib.Path(__file__).resolve().parent / "_mojo",
    {"gpu": "misalignment_gpu"},
    package="torch-estimate-tomogram-misalignment",
)

KERNELS_ENV = "TORCH_ESTIMATE_TOMOGRAM_MISALIGNMENT_KERNELS"  # "off": torch only
STORAGE = torch.float16  # `ST` in _blocks.mojo
WEIGHTS = torch.float16  # `WT` in _blocks.mojo
PATCH_SIZE = 96  # the size the kernels are compiled for
N_NORM_FIELDS = 7  # `FIELDS` in _blocks.mojo
# floats per patch for the sums of one level's threadgroups: at most 12^3
# threadgroups, two sums of 16 channels each (the second block's output)
N_PARTIALS = 12**3 * 2 * 16


@cache
def _warn_untested_on_cuda() -> None:
    warnings.warn(
        "torch-estimate-tomogram-misalignment runs its network on Mojo kernels that "
        "have not been tested on CUDA. If the scores look wrong or it fails, set the "
        f"environment variable {KERNELS_ENV}=off to run it in plain PyTorch, and "
        "please report it at https://github.com/teamtomo/teamtomo/issues",
        stacklevel=2,
    )


def use_fused_blocks(x: torch.Tensor, blocks: nn.ModuleList) -> bool:
    """Whether the kernels can run the blocks on ``x``.

    They run on GPUs, for float32 patches of the size they are compiled for, and give
    no weight gradients. The environment variable `KERNELS_ENV` set to "off" turns them
    off. Warns (once per process) if they could serve the input but failed to build or
    load, and if they run on CUDA, where they are untested.
    """
    weight = blocks[0].conv.weight
    trains = torch.is_grad_enabled() and any(
        p.requires_grad for p in blocks.parameters()
    )
    if (
        x.device.type not in ("cuda", "mps")
        or x.dtype != torch.float32
        or weight.dtype != torch.float32
        or x.shape[1:] != (1, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)
        or len(x) == 0
        or trains
        or os.environ.get(KERNELS_ENV, "").lower() == "off"
    ):
        return False
    error = KERNELS.load_error("gpu")
    if error is not None:
        KERNELS.report_fallback("gpu", error)
    elif x.device.type == "cuda":
        _warn_untested_on_cuda()
    return error is None


def _launch(name: str, n: int, *buffers: torch.Tensor) -> None:
    device = buffers[0].device
    # first, because it may compile for seconds: `prepare_launch` makes the buffers
    # resident on Metal, and idle ones are evicted (and read as zeros)
    kernel = getattr(KERNELS.kernels("gpu"), name)
    session = KERNELS.device_session(device_index(device))
    kernel(session, n, prepare_launch(device, buffers))


class _PooledBlocks(torch.autograd.Function):
    """``(n, 96, 96, 96)`` patches to the last block's mean over each patch."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, blocks: nn.ModuleList) -> torch.Tensor:
        n = len(x)
        weights, outputs, norms, buffers = [], [], [], []
        for level, block in enumerate(blocks):
            d, c = PATCH_SIZE >> level, block.conv.out_channels
            w = block.conv.weight.flatten(2).permute(2, 1, 0).to(WEIGHTS).contiguous()
            y = x.new_empty((n, d, d, d, c), dtype=STORAGE)
            norm = x.new_empty((n, N_NORM_FIELDS, c))
            gamma_beta = torch.stack([block.norm.weight, block.norm.bias])
            buffers += [w, block.conv.bias, gamma_beta, y, norm]
            weights.append(w)
            outputs.append(y)
            norms.append(norm)
        _launch("forward", n, x, x.new_empty(n * N_PARTIALS), *buffers)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(*weights, *outputs, *norms)
        scale, offset = norms[-1][:, 0], norms[-1][:, 1]
        z = (
            outputs[-1].float() * scale[:, None, None, None]
            + offset[:, None, None, None]
        )
        return F.silu(z).mean(dim=(1, 2, 3))

    @staticmethod
    @once_differentiable  # type: ignore[untyped-decorator]
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        n_blocks = len(ctx.saved_tensors) // 3
        weights = ctx.saved_tensors[:n_blocks]
        outputs = ctx.saved_tensors[n_blocks : 2 * n_blocks]
        norms = ctx.saved_tensors[2 * n_blocks :]
        n, d = outputs[-1].shape[:2]
        seed = (grad / d**3)[:, None, None, None].expand(-1, d, d, d, -1).contiguous()
        gx = grad.new_empty((n, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE))
        buffers = []
        for w, y, norm in zip(weights, outputs, norms, strict=True):
            buffers += [w.transpose(1, 2).contiguous(), y, norm, torch.empty_like(y)]
        # g is stored in STORAGE: scale the seed into its range, and gx back
        unit = seed.abs().amax().clamp(min=1e-30)
        seed = seed / unit
        _launch("backward", n, seed, gx, grad.new_empty(n * N_PARTIALS), *buffers)
        return gx * unit, None


def fused_blocks(x: torch.Tensor, blocks: nn.ModuleList) -> torch.Tensor:
    """The blocks and the global average pooling, on the Mojo kernels.

    Parameters
    ----------
    x: torch.Tensor
        ``(n, 1, 96, 96, 96)`` float32 patches on a GPU.
    blocks: nn.ModuleList
        The network's six blocks.

    Returns
    -------
    features: torch.Tensor
        ``(n, 64)`` features, differentiable (once) with respect to ``x``.
    """
    features: torch.Tensor = _PooledBlocks.apply(x[:, 0].contiguous(), blocks)
    return features
