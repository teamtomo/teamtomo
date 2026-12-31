"""Compact particles of a known size."""

from __future__ import annotations

import math

import torch
from scipy.ndimage import gaussian_filter
from torch_find_peaks import find_peaks_3d

from ._picks import Picks

# A Gaussian of half a ball's radius, centred in the ball, has this much inside it
FULL = math.erf(2 / math.sqrt(2)) - 2 * math.sqrt(2 / math.pi) * math.exp(-2)


def pick_blobs(
    probabilities: torch.Tensor,
    pixel_spacing: float,
    diameter: float,
    min_distance: float | None = None,
    min_filled: float = 0.5,
) -> Picks:
    """Centres of compact particles, also where they touch.

    The segmentation is smoothed at the size of the particle, so a ball of the expected
    size gives one maximum in its middle, two that touch give two, and specks give
    little.

    Parameters
    ----------
    probabilities : torch.Tensor
        `(d, h, w)` probabilities or mask.
    pixel_spacing : float
        Angstroms per voxel.
    diameter : float
        Of the segmented particle, in Angstroms.
    min_distance : float | None
        Smallest distance between two picks in Angstroms, by default 0.8 diameters.
    min_filled : float
        Lowest score. A segmented ball of the expected size scores 1, and a smaller or
        fainter one less.

    Returns
    -------
    Picks
        Best first, without axes.
    """
    min_distance = 0.8 * diameter if min_distance is None else min_distance
    p = probabilities.detach().cpu().float()
    sigma = diameter / 4 / pixel_spacing
    filled = torch.from_numpy(gaussian_filter(p.numpy(), sigma, mode="constant")) / FULL
    voxels, scores = find_peaks_3d(
        filled,
        min_distance=min_distance / pixel_spacing,
        threshold_abs=min_filled,
        exclude_border=1,
        exclusion="sphere",
    )
    centre = torch.tensor([s // 2 for s in p.shape])
    return Picks(
        positions=(voxels + _subvoxel_offset(filled, voxels) - centre) * pixel_spacing,
        axes=None,
        scores=scores,
        groups=torch.arange(len(voxels)),
    )


def _subvoxel_offset(volume: torch.Tensor, voxels: torch.Tensor) -> torch.Tensor:
    """`(n, 3)` offset to the top of a parabola through each maximum, per axis."""
    middle, offsets = volume[tuple(voxels.T)], []
    for step in torch.eye(3, dtype=torch.long):
        before = volume[tuple((voxels - step).T)]
        after = volume[tuple((voxels + step).T)]
        curvature = (before - 2 * middle + after).clamp_max(-1e-9)
        offsets.append((before - after) / (2 * curvature))
    return torch.stack(offsets, dim=-1).clamp(-0.5, 0.5)
