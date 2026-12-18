"""The MissAlignment patch-scoring network.

A port of MissAlignment's ``Compact3DConvNet``
(https://github.com/warpem/miss-alignment, ``models/_compact.py``, BSD-3-Clause),
the architecture of the pretrained networks easymode publishes for MissAlignment
and runs (as a Keras copy) in ``easymode score``.

It maps a normalised ``96^3`` reconstructed patch to two numbers:

- ``score``: an alignment penalty, trained with a triplet ranking loss to be
  lower for well-aligned reconstructions than for misaligned ones of the same
  region. Only differences are trained, so its absolute level is arbitrary.
- ``log_precision``: the network's confidence in that score (the log inverse
  variance), used to weight patches when scores are averaged, so featureless
  patches (empty ice, vacuum) count for little.

Architecture: six blocks of ``Conv3d(3x3x3) -> GroupNorm(8 groups) -> SiLU``
with 8, 16, 32, 64, 64 and 64 filters (the first with stride 1, the others
stride 2, all with padding 1), global average pooling, ``Linear(64, 16) ->
LayerNorm -> SiLU``, then a bias-free linear score head and a linear
log-precision head. Normalisation epsilons are torch's defaults (1e-5).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

FILTERS = (8, 16, 32, 64, 64, 64)
STRIDES = (1, 2, 2, 2, 2, 2)
N_FEATURES = 16
N_GROUPS = 8
PATCH_SIZE = 96


class _ConvBlock(nn.Module):
    """``Conv3d(3x3x3, padding=1) -> GroupNorm(8) -> SiLU``."""

    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, kernel_size=3, stride=stride, padding=1)
        self.norm = nn.GroupNorm(N_GROUPS, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.conv(x)))


class MisalignmentScorer(nn.Module):
    """MissAlignment's ``Compact3DConvNet`` patch scorer.

    Input is ``(N, 1, D, H, W)`` patches, each normalised to zero mean and unit
    standard deviation; the pretrained networks were trained on ``96^3``
    patches. Output is ``(score, log_precision)``, each of shape ``(N,)``.
    """

    def __init__(self) -> None:
        super().__init__()
        channels = (1, *FILTERS)
        self.blocks = nn.ModuleList(
            _ConvBlock(c_in, c_out, stride)
            for c_in, c_out, stride in zip(
                channels[:-1], channels[1:], STRIDES, strict=True
            )
        )
        self.fc = nn.Linear(FILTERS[-1], N_FEATURES)
        self.fc_norm = nn.LayerNorm(N_FEATURES)
        self.score_head = nn.Linear(N_FEATURES, 1, bias=False)
        self.log_precision_head = nn.Linear(N_FEATURES, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Score a batch of patches.

        Parameters
        ----------
        x: torch.Tensor
            ``(N, 1, D, H, W)`` normalised patches.

        Returns
        -------
        score: torch.Tensor
            ``(N,)`` alignment penalties (lower = better aligned).
        log_precision: torch.Tensor
            ``(N,)`` log precision (confidence) of each score.
        """
        for block in self.blocks:
            x = block(x)
        x = x.mean(dim=(-3, -2, -1))
        x = F.silu(self.fc_norm(self.fc(x)))
        return self.score_head(x)[:, 0], self.log_precision_head(x)[:, 0]
