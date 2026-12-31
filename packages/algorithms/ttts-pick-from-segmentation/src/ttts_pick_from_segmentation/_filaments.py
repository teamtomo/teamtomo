"""Points along traced filaments, with their direction."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import make_splprep
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree

from ._picks import Picks
from ._ridge import derivatives, separate

if TYPE_CHECKING:
    from collections.abc import Sequence


# A Gaussian of half a tube's radius, centred on the tube, has this much inside it
FULL = 1 - math.exp(-2)


def pick_filaments(
    probabilities: torch.Tensor,
    pixel_spacing: float,
    distance: float,
    diameter: float,
    min_length: float = 500.0,
    max_gap: float = 300.0,
    min_filled: float = 0.5,
    max_bend: float = 25.0,
    voxels_per_diameter: float = 6.0,
) -> Picks:
    """Trace the filaments in a segmentation and place picks along them.

    Smoothed at its own size, a segmented tube becomes a ridge along its centreline,
    whose curvature gives the direction. Points on the ridge are joined end to end where
    their directions agree, which also bridges gaps and keeps filaments that cross
    apart. With curves from elsewhere, use `pick_along_curves`.

    Parameters
    ----------
    probabilities : torch.Tensor
        `(d, h, w)` probabilities or mask of filaments.
    pixel_spacing : float
        Angstroms per voxel.
    distance : float
        Between neighbouring picks of a filament, in Angstroms.
    diameter : float
        Of the segmented tube, in Angstroms.
    min_length : float
        Shorter filaments are left out, in Angstroms.
    max_gap : float
        Longest gap that is bridged, in Angstroms.
    min_filled : float
        Lowest score of a point on a filament. The middle of a segmented tube of the
        expected diameter scores 1, and a thinner or fainter one less.
    max_bend : float
        Largest angle in degrees between a filament and the step to its next point.
    voxels_per_diameter : float
        The segmentation is binned to about this many voxels across a filament. Thick
        filaments need no finer ones, and the time goes with the number of voxels.

    Returns
    -------
    Picks
        Ordered along each filament. Which end is which is not known. Scores are the
        mean over the filament. The last pick can be a diameter before the end.
    """
    factor = max(1, int(diameter / voxels_per_diameter / pixel_spacing))
    p = probabilities.detach().cpu().float()
    binned = F.avg_pool3d(p[None, None], factor)[0, 0].numpy()
    spacing = factor * pixel_spacing
    points, axes, scores = _centrelines(binned, diameter / spacing, min_filled)
    # the last point on a filament can be 3/4 of a diameter before its end
    chains = _join(points, axes, (max_gap + 1.5 * diameter) / spacing, max_bend)

    centre = np.array([s // 2 for s in probabilities.shape])
    curves, values = [], []
    for chain in chains:
        curve = ((points[chain] + 0.5) * factor - 0.5 - centre) * pixel_spacing
        length = np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
        if length >= min_length:
            curves.append(torch.from_numpy(curve))
            values.append(float(scores[chain].mean()))
    # a voxel of the binned segmentation is how well a centreline is known
    return pick_along_curves(curves, distance, values, tolerance=0.5 * spacing)


def _centrelines(
    volume: np.ndarray, diameter: float, min_filled: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points half a diameter apart on tubes, the tubes' directions, and scores."""
    smooth = gaussian_filter(volume, diameter / 4, mode="nearest") / FULL
    bright = smooth >= min_filled
    for axis in range(3):  # no derivatives on the border
        bright.swapaxes(0, axis)[[0, -1]] = False
    voxels = np.argwhere(bright)
    # in the logarithm, the profiles across and along a tube are independent
    gradient, hessian = derivatives(np.log(np.maximum(smooth, 1e-6)), voxels)
    # eigenvalues ascend: a tube curves down in two directions and is flat along itself
    curvatures, directions = np.linalg.eigh(hessian)
    slopes = np.einsum("ni,nij->nj", gradient, directions[:, :, :2])
    offsets = -slopes / np.minimum(curvatures[:, :2], -1e-6)
    points = voxels + np.einsum("nj,nij->ni", offsets, directions[:, :, :2])
    scores = smooth[bright]

    # half the diagonal of a voxel: the middle is within the voxel itself
    centred = np.linalg.norm(offsets, axis=1) <= 0.87
    # at the ends of a tube, and in round blobs, no direction stands out
    has_direction = curvatures[:, 1] < 1.5 * np.minimum(curvatures[:, 2], 0)
    order = np.flatnonzero(centred & has_direction)
    order = order[np.argsort(-scores[order], kind="stable")]
    chosen = order[separate(points[order], diameter / 2)]
    return points[chosen], directions[chosen, :, 2], scores[chosen]


def _join(
    points: np.ndarray, axes: np.ndarray, max_gap: float, max_bend: float
) -> list[list[int]]:
    """Chains of points, each point joined to at most one other on either side.

    The shortest and straightest steps are taken first.
    """
    if len(points) < 2:
        return []
    i, j = KDTree(points).query_pairs(max_gap, output_type="ndarray").T
    step = points[j] - points[i]
    length = np.linalg.norm(step, axis=1)
    along_i = (step * axes[i]).sum(axis=1) / length
    along_j = -(step * axes[j]).sum(axis=1) / length
    bend = np.degrees(np.arccos(np.minimum(np.abs([along_i, along_j]), 1))).max(axis=0)
    cost = length * (1 + (bend / max_bend) ** 2)

    neighbours: list[dict[bool, int]] = [{} for _ in points]
    chain_of = np.arange(len(points))
    for k in np.argsort(cost, kind="stable"):
        a, b = int(i[k]), int(j[k])
        side_a, side_b = bool(along_i[k] > 0), bool(along_j[k] > 0)
        taken = side_a in neighbours[a] or side_b in neighbours[b]
        # a chain that bites its tail has no ends
        if bend[k] > max_bend or taken or chain_of[a] == chain_of[b]:
            continue
        neighbours[a][side_a], neighbours[b][side_b] = b, a
        chain_of[chain_of == chain_of[b]] = chain_of[a]

    chains, seen = [], set()
    for start in range(len(points)):
        if len(neighbours[start]) != 1 or start in seen:
            continue
        chain, ahead = [start], list(neighbours[start].values())
        while ahead:
            chain.append(ahead[0])
            ahead = [n for n in neighbours[chain[-1]].values() if n != chain[-2]]
        seen.add(chain[-1])
        chains.append(chain)
    return chains


def pick_along_curves(
    curves: Sequence[torch.Tensor],
    distance: float,
    scores: Sequence[float] | None = None,
    tolerance: float = 5.0,
) -> Picks:
    """Evenly spaced picks along curves, each with the curve's direction.

    Parameters
    ----------
    curves : Sequence[torch.Tensor]
        `(n, 3)` zyx Angstroms from the tomogram's centre, end to end, per filament.
    distance : float
        Between neighbouring picks along the curve, in Angstroms.
    scores : Sequence[float] | None
        One per curve, 1 by default.
    tolerance : float
        How far the smoothed curve may be from the points, in Angstroms rms.

    Returns
    -------
    Picks
    """
    positions, axes, groups, values = [], [], [], []
    for i, curve in enumerate(curves):
        points = curve.cpu().double().numpy()
        spline, _ = make_splprep(
            points.T, k=min(3, len(points) - 1), s=len(points) * tolerance**2
        )
        # arc length along the spline, to invert at even steps
        u = np.linspace(0, 1, 50 * len(points))
        step = np.linalg.norm(np.diff(spline(u), axis=1), axis=0)
        travelled = np.concatenate([[0.0], step.cumsum()])
        n = int(travelled[-1] / distance) + 1
        start = (travelled[-1] - (n - 1) * distance) / 2
        at = np.interp(start + distance * np.arange(n), travelled, u)
        tangent = spline(at, nu=1)
        positions.append(spline(at).T)
        axes.append((tangent / np.linalg.norm(tangent, axis=0)).T)
        groups.append(np.full(n, i))
        values.append(np.full(n, 1.0 if scores is None else scores[i]))
    if not positions:
        empty = torch.zeros(0, 3)
        return Picks(empty, empty, torch.zeros(0), torch.zeros(0, dtype=torch.long))
    return Picks(
        torch.from_numpy(np.concatenate(positions)).float(),
        torch.from_numpy(np.concatenate(axes)).float(),
        torch.from_numpy(np.concatenate(values)).float(),
        torch.from_numpy(np.concatenate(groups)).long(),
    )
