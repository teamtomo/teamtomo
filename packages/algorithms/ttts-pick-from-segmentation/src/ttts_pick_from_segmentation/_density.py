"""Normals of the membrane around each pick, from the tomogram's own density.

The normal is the dominant eigenvector of a structure tensor (the summed outer products
of the smoothed density's gradient) in a shell around the pick. The cytoplasm is denser
than the medium, so the brighter half of a large ball is outside the cell.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from scipy.ndimage import gaussian_filter

if TYPE_CHECKING:
    from ._picks import Picks

SHELL = (78.0, 312.0)  # Angstroms, inner and outer radius of the structure tensor
SMOOTHING = 26.0  # Angstroms, sigma of the Gaussian before the gradient
OUTWARD_RADIUS = 2500.0  # Angstroms, ball that decides which side is outside
MEMBRANE_REACH = 150.0  # Angstroms, a segmented membrane this close is used


def orient_to_density(
    picks: Picks,
    tomogram: torch.Tensor,
    pixel_spacing: float,
    membrane: torch.Tensor | None = None,
) -> tuple[Picks, torch.Tensor]:
    """Give each pick the normal of the membrane it sits in, pointing out of the cell.

    For complexes in the membrane of a cell, such as flagellar motors. It needs no
    segmented membrane, and unlike `orient_to_surface` it knows which side is outside.

    Parameters
    ----------
    picks : Picks
        In the tomogram space of `tomogram`.
    tomogram : torch.Tensor
        `(d, h, w)`, protein dark.
    pixel_spacing : float
        Its Angstroms per voxel.
    membrane : torch.Tensor | None
        `(d, h, w)` probabilities of the membrane. Where they exceed 0.5 within 150
        Angstroms of a pick, the normal comes from them, and only its side from the
        density.

    Returns
    -------
    picks : Picks
        With axes.
    planarity : torch.Tensor
        `(n,)` values from 0 to 1: 1 for a single flat sheet, low where no membrane is
        resolved.
    """
    centre = torch.tensor([s // 2 for s in tomogram.shape])
    points = picks.positions.cpu().double() / pixel_spacing + centre
    axes = torch.zeros((len(points), 3), dtype=torch.float64)
    planarity = torch.zeros(len(points), dtype=torch.float64)
    for i, point in enumerate(points):
        source = tomogram
        if membrane is not None:
            near, _ = _ball(membrane, point, MEMBRANE_REACH / pixel_spacing)
            if near.numel() and near.max() > 0.5:
                source = membrane
        axis, planarity[i] = _sheet_axis(source, point, pixel_spacing)
        values, offsets = _ball(tomogram, point, OUTWARD_RADIUS / pixel_spacing)
        side = offsets @ axis
        inwards = values[side > 0].mean() < values[side < 0].mean()
        axes[i] = -axis if inwards else axis
    return replace(picks, axes=axes.float()), planarity.float()


def _sheet_axis(
    volume: torch.Tensor, point: torch.Tensor, pixel_spacing: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Axis of the sheet at a point, of either sign, and its planarity."""
    sigma = SMOOTHING / pixel_spacing
    inner, outer = (r / pixel_spacing for r in SHELL)
    centre = point.round().long()
    box, index = _box(volume, centre, math.ceil(outer + 3 * sigma))
    smooth = torch.from_numpy(gaussian_filter(box.numpy(), sigma, mode="mirror"))
    radius = (index - centre).float().norm(dim=-1)
    in_shell = (radius >= inner) & (radius <= outer)
    gradient = torch.stack([g[in_shell] for g in torch.gradient(smooth)], 1).double()
    values, vectors = torch.linalg.eigh(gradient.T @ gradient)
    planarity = (values[-1] - values[-2]) / (values[-1] + 1e-12)
    return vectors[:, -1], planarity


def _ball(
    volume: torch.Tensor, point: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Values and zyx offsets from the point of a regular subset of a ball."""
    step = max(1, int(radius / 24))
    box, index = _box(volume, point.round().long(), math.ceil(radius), step)
    offsets = (index - point).reshape(-1, 3)
    inside = offsets.norm(dim=1) <= radius
    return box.reshape(-1)[inside], offsets[inside]


def _box(
    volume: torch.Tensor, centre: torch.Tensor, reach: int, step: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every `step`-th value within `reach` of a voxel, and their zyx indices."""
    low = (centre - reach).clamp(min=0)
    box = volume[
        tuple(
            slice(int(a), int(b) + reach + 1, step)
            for a, b in zip(low, centre, strict=True)
        )
    ]
    # the rest is float64 on the CPU: MPS has no float64
    box = box.float().cpu()
    grid = torch.stack(
        torch.meshgrid(*(torch.arange(n) for n in box.shape), indexing="ij"), -1
    )
    return box, grid * step + low
