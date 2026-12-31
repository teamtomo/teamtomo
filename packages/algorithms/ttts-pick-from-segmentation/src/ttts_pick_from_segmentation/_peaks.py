"""Particles whose probability peaks at their centre."""

from __future__ import annotations

import torch
from torch_find_peaks import find_peaks_3d

from ._blobs import _subvoxel_offset
from ._picks import Picks


def pick_peaks(
    probabilities: torch.Tensor,
    pixel_spacing: float,
    min_distance: float,
    min_probability: float = 0.02,
    max_picks: int | None = 50,
) -> Picks:
    """The highest peaks of a map that peaks at the centre of each particle.

    Such a network does not mark the particle's shape, and its peaks can be far below
    0.5, so the best few of a tomogram are candidates to check or classify.

    Parameters
    ----------
    probabilities : torch.Tensor
        `(d, h, w)` probabilities.
    pixel_spacing : float
        Angstroms per voxel.
    min_distance : float
        Smallest distance between two picks in Angstroms.
    min_probability : float
        Lowest peak.
    max_picks : int | None
        Keep this many of the highest, or all with None.

    Returns
    -------
    Picks
        Best first, without axes. Scores are the probabilities.
    """
    p = probabilities.detach().cpu().float()
    voxels, scores = find_peaks_3d(
        p,
        min_distance=min_distance / pixel_spacing,
        threshold_abs=min_probability,
        exclude_border=1,
        exclusion="sphere",
    )
    voxels, scores = voxels[:max_picks], scores[:max_picks]
    centre = torch.tensor([s // 2 for s in p.shape])
    return Picks(
        positions=(voxels + _subvoxel_offset(p, voxels) - centre) * pixel_spacing,
        axes=None,
        scores=scores,
        groups=torch.arange(len(voxels)),
    )
