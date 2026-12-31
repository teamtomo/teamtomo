"""Finding separate peaks in a volume of scores."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def find_peaks(
    scores: torch.Tensor, min_distance: float, n: int, threshold: float = -math.inf
) -> torch.Tensor:
    """Voxel indices of the highest local maxima, best first.

    Parameters
    ----------
    scores : torch.Tensor
        `(d, h, w)` scores, `-inf` where there can be no peak.
    min_distance : float
        Smallest distance in voxels between two peaks. The higher one is kept.
    n : int
        Most peaks to return.
    threshold : float
        Lowest score of a peak.

    Returns
    -------
    torch.Tensor
        `(m, 3)` zyx indices on the device of `scores`.
    """
    # a cube inside the sphere of min_distance: it only thins out the candidates
    reach = int(min_distance / math.sqrt(3))
    size = 2 * reach + 1
    highest = scores[None, None]
    for kernel in ((size, 1, 1), (1, size, 1), (1, 1, size)):  # far fewer comparisons
        padding = tuple(k // 2 for k in kernel)
        highest = F.max_pool3d(highest, kernel, stride=1, padding=padding)
    is_peak = (scores == highest[0, 0]) & (scores >= threshold) & scores.isfinite()
    index = is_peak.nonzero()
    index = index[scores[tuple(index.T)].argsort(descending=True)].cpu()

    position = index.float()
    free = torch.ones(len(index), dtype=torch.bool)
    keep: list[int] = []
    for i in range(len(index)):
        if len(keep) == n:
            break
        if free[i]:
            keep.append(i)
            free &= (position - position[i]).square().sum(dim=-1) >= min_distance**2
    return index[keep].to(scores.device)
