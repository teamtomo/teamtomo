"""PyTorch port of easymode's ``unet-membrain-groupnorm`` network (sv3 models).

Reproduces the 3D residual U-Net behind easymode's ``*_sv3-3d.h5`` weights
(https://github.com/mgflast/easymode, weights from
https://huggingface.co/mgflast/easymode-v2), a MemBrain-seg-style U-Net with
GroupNorm, as described by its layer structure and the published weights:

- six levels with 32, 64, 128, 256, 512 and 1024 filters;
- below the top level, each encoder level downsamples with a stride-2 3x3x3
  convolution (TF 'same' padding) + GroupNorm + ReLU;
- every level has a residual block: conv 3x3x3 -> GN -> ReLU -> conv 3x3x3 -> GN,
  plus a 1x1x1 conv + GN shortcut when the channel count changes, then ReLU;
- each decoder level upsamples with a 2x2x2 stride-2 transposed convolution +
  GN + ReLU, concatenates the encoder skip and applies a residual block;
- a biased 1x1x1 convolution with sigmoid gives the output.

All other convolutions are bias-free; GroupNorm uses 8 groups and Keras's
epsilon of 1e-3. Input and output are ``(N, 1, Z, Y, X)``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from torch_segment_tomogram._keras import conv_kernel

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

KERAS_GN_EPSILON = 1e-3
GN_GROUPS = 8
FILTERS = (32, 64, 128, 256, 512, 1024)


def _group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(GN_GROUPS, channels, eps=KERAS_GN_EPSILON)


class _TFSameConv3d(nn.Conv3d):
    """Conv3d with TensorFlow 'same' padding (any extra padding goes at the end)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad: list[int] = []
        for n, k, s in zip(
            reversed(x.shape[2:]),
            reversed(self.kernel_size),
            reversed(self.stride),
            strict=True,
        ):
            total = max((-(-n // s) - 1) * s + k - n, 0)
            pad += [total // 2, total - total // 2]
        return super().forward(F.pad(x, pad))


class ResidualBlock(nn.Module):
    """conv-GN-ReLU-conv-GN plus (projected) shortcut, then ReLU."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = nn.Conv3d(c_in, c_out, 3, padding=1, bias=False)
        self.norm1 = _group_norm(c_out)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, padding=1, bias=False)
        self.norm2 = _group_norm(c_out)
        self.shortcut: nn.Module = nn.Identity()
        if c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv3d(c_in, c_out, 1, bias=False), _group_norm(c_out)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        y = self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x)))))
        return F.relu(y + self.shortcut(x))


class EncoderLevel(nn.Module):
    """Optional stride-2 downsampling followed by a residual block."""

    def __init__(self, c_in: int, c_out: int, downsample: bool):
        super().__init__()
        self.down: nn.Module = nn.Identity()
        if downsample:
            self.down = nn.Sequential(
                _TFSameConv3d(c_in, c_out, 3, stride=2, bias=False),
                _group_norm(c_out),
                nn.ReLU(),
            )
            c_in = c_out
        self.block = ResidualBlock(c_in, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Downsample (if needed) and apply the residual block."""
        return self.block(self.down(x))


class DecoderLevel(nn.Module):
    """Transposed-conv upsampling, concatenation with the skip, residual block."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose3d(c_in, c_out, 2, stride=2, bias=False),
            _group_norm(c_out),
            nn.ReLU(),
        )
        self.block = ResidualBlock(2 * c_out, c_out)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample ``x``, concatenate ``skip`` and apply the residual block."""
        return self.block(torch.cat([self.up(x), skip], dim=1))


class UNetGroupNorm(nn.Module):
    """easymode's ``unet-membrain-groupnorm`` 3D U-Net.

    Parameters
    ----------
    filters: Sequence[int]
        Filters per level from the top to the bottleneck.
    """

    def __init__(self, filters: Sequence[int] = FILTERS):
        super().__init__()
        self.encoder = nn.ModuleList(
            EncoderLevel(1 if i == 0 else filters[i - 1], f, downsample=i > 0)
            for i, f in enumerate(filters)
        )
        up = list(reversed(filters))
        self.decoder = nn.ModuleList(
            DecoderLevel(up[i], up[i + 1]) for i in range(len(up) - 1)
        )
        self.output = nn.Conv3d(filters[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict probabilities, ``(N, 1, Z, Y, X)`` -> ``(N, 1, Z, Y, X)``."""
        skips = []
        for level in self.encoder:
            x = level(x)
            skips.append(x)
        skips.pop()
        for level in self.decoder:
            x = level(x, skips.pop())
        return torch.sigmoid(self.output(x))


_GROUP = re.compile(r"(?:.*/)?(encoder|decoder)_(\d+)/(.*)$")


def _counter(layer_name: str) -> int:
    """Keras's global layer counter, e.g. ``conv3d_27`` -> 27, ``conv3d`` -> 0."""
    match = re.search(r"_(\d+)$", layer_name)
    return int(match.group(1)) if match else 0


def unet_groupnorm_state_dict(
    weights: dict[str, np.ndarray],
) -> dict[str, torch.Tensor]:
    """Map the datasets of an easymode sv3 ``.h5`` file to a torch state dict.

    The file holds weights only, grouped per ``encoder_<i>`` / ``decoder_<i>`` /
    ``output`` with Keras's global layer counters in the names. Within a level,
    the layer outside the residual block is the down/upsampling convolution; in
    the residual block the two 3x3x3 kernels are ``conv1``/``conv2`` in counter
    order and the 1x1x1 kernel is the shortcut. The shortcut's GroupNorm is
    created last (largest counter), after ``norm1`` and ``norm2``.

    Parameters
    ----------
    weights: dict[str, np.ndarray]
        Datasets from :func:`read_h5_weights`.

    Returns
    -------
    state_dict: dict[str, torch.Tensor]
        State dict for :class:`UNetGroupNorm`.
    """
    levels: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    sd: dict[str, torch.Tensor] = {}
    for path, value in weights.items():
        if path.split("/")[0] == "output" or "/output/" in path:
            key = "weight" if path.endswith("kernel:0") else "bias"
            sd[f"output.{key}"] = (
                conv_kernel(value) if key == "weight" else torch.from_numpy(value)
            )
            continue
        match = _GROUP.match(path.split("/", 1)[1] if "/" in path else path)
        if match is None:
            raise ValueError(f"unexpected dataset {path!r} in sv3 weights")
        kind, index, rest = match.group(1), int(match.group(2)), match.group(3)
        levels.setdefault((kind, index), {})[rest] = value

    for (kind, index), ws in levels.items():
        prefix = f"{kind}.{index}"
        in_block = {k: v for k, v in ws.items() if k.startswith("res_block3d")}
        outside = {k: v for k, v in ws.items() if not k.startswith("res_block3d")}
        if outside:
            sample = "down" if kind == "encoder" else "up"
            (kernel,) = [v for k, v in outside.items() if k.endswith("kernel:0")]
            sd[f"{prefix}.{sample}.0.weight"] = conv_kernel(kernel)
            for k, v in outside.items():
                if "group_normalization" in k:
                    sd[f"{prefix}.{sample}.1.{_gn_param(k)}"] = torch.from_numpy(v)

        def layer_of(key: str) -> str:
            return key.split("/")[-2]

        kernels = sorted(
            ((layer_of(k), v) for k, v in in_block.items() if k.endswith("kernel:0")),
            key=lambda t: _counter(t[0]),
        )
        k3 = [v for _, v in kernels if v.shape[0] == 3]
        k1 = [v for _, v in kernels if v.shape[0] == 1]
        if len(k3) != 2 or len(k1) > 1:
            raise ValueError(f"unexpected residual block in {prefix}")
        sd[f"{prefix}.block.conv1.weight"] = conv_kernel(k3[0])
        sd[f"{prefix}.block.conv2.weight"] = conv_kernel(k3[1])
        norms = sorted(
            {layer_of(k) for k in in_block if "group_normalization" in k}, key=_counter
        )
        targets = ["norm1", "norm2"] + (["shortcut.1"] if k1 else [])
        if len(norms) != len(targets):
            raise ValueError(f"unexpected GroupNorm count in {prefix}")
        for norm, target in zip(norms, targets, strict=True):
            for k, v in in_block.items():
                if layer_of(k) == norm:
                    sd[f"{prefix}.block.{target}.{_gn_param(k)}"] = torch.from_numpy(v)
        if k1:
            sd[f"{prefix}.block.shortcut.0.weight"] = conv_kernel(k1[0])
    return sd


def _gn_param(key: str) -> str:
    if key.endswith("gamma:0"):
        return "weight"
    if key.endswith("beta:0"):
        return "bias"
    raise ValueError(f"unexpected GroupNorm parameter {key!r}")


def load_unet_groupnorm(weights: dict[str, np.ndarray]) -> UNetGroupNorm:
    """Build :class:`UNetGroupNorm` and load easymode sv3 weights (strict).

    Parameters
    ----------
    weights: dict[str, np.ndarray]
        Datasets from :func:`read_h5_weights`.

    Returns
    -------
    model: UNetGroupNorm
        The network in eval mode.
    """
    model = UNetGroupNorm()
    model.load_state_dict(unet_groupnorm_state_dict(weights), strict=True)
    return model.eval()
