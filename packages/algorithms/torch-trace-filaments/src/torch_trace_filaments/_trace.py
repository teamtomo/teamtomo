"""Trace filament centrelines through a cylinder correlation."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree


@dataclass
class Filament:
    """A traced centreline.

    Attributes
    ----------
    points: torch.Tensor
        ``(n, 3)`` zyx positions in voxels, end to end.
    score: torch.Tensor
        ``(n,)`` score of the step that reached each point.
    """

    points: torch.Tensor
    score: torch.Tensor

    @property
    def length(self) -> float:
        """Length along the centreline, in voxels."""
        return float(self.points.diff(dim=0).norm(dim=-1).sum())


def trace_filaments(
    correlation: torch.Tensor,
    axis_index: torch.Tensor,
    axes: torch.Tensor,
    pixel_spacing: float,
    *,
    min_seed: float,
    min_continuation: float,
    max_step: float,
    min_step: float | None = None,
    cone_angle: float = 37.0,
    direction_coefficient: float = 0.3,
    min_distance: float = 0.0,
    min_length: float = 0.0,
) -> list[Filament]:
    """Trace filaments from the strongest correlations outwards.

    From each seed, a line is grown both ways. Every step goes to the voxel in a
    cone ahead of the current point that maximises
    ``correlation * exp(-(a + b)**2 / (pi * direction_coefficient)**2)``, where
    ``a`` and ``b`` are the angles between the step and the cylinder axes at its
    two ends. Steps may cross voxels without signal, which joins fragments up to
    ``max_step`` apart.

    Parameters
    ----------
    correlation, axis_index, axes: torch.Tensor
        Output of `correlate_cylinder`.
    pixel_spacing: float
        Isotropic pixel spacing in Å.
    min_seed: float
        Correlation above which a voxel can start a filament.
    min_continuation: float
        Score above which a step is taken.
    max_step, min_step: float
        Range of step lengths in Å; ``min_step`` defaults to ``max_step / 10``.
    cone_angle: float
        Full opening angle of the search cone in degrees.
    direction_coefficient: float
        Tolerance for bends; larger follows curves more easily.
    min_distance: float
        Voxels within this distance in Å of a filament cannot join another one.
    min_length: float
        Shorter filaments, in Å, are dropped.

    Returns
    -------
    filaments: list[Filament]
        Filaments, strongest seed first.
    """
    min_step = max_step / 10 if min_step is None else min_step
    max_step, min_step = max_step / pixel_spacing, min_step / pixel_spacing
    min_distance, min_length = min_distance / pixel_spacing, min_length / pixel_spacing
    cos_half = math.cos(math.radians(cone_angle / 2)) - 1e-6
    k = 1 / (math.pi * direction_coefficient) ** 2

    # score <= correlation, so only voxels above min_continuation can be visited
    cc = correlation.cpu().numpy()
    voxels = np.argwhere(cc > min(min_continuation, min_seed))
    if len(voxels) == 0:
        return []
    value = cc[tuple(voxels.T)]
    axis = axes.cpu().numpy()[axis_index.cpu().numpy()[tuple(voxels.T)]]
    tree = cKDTree(voxels)
    free = np.ones(len(voxels), dtype=bool)

    def best_step(i: int, heading: np.ndarray) -> tuple[int, float] | None:
        near = np.asarray(tree.query_ball_point(voxels[i], max_step + 1e-6))
        near = near[free[near]]
        step = voxels[near] - voxels[i]
        distance = np.linalg.norm(step, axis=1)
        far = distance >= max(min_step - 1e-6, 0.5)
        near, step, distance = near[far], step[far], distance[far]
        step = step / distance[:, None]
        ahead = step @ heading >= cos_half
        near, step, distance = near[ahead], step[ahead], distance[ahead]
        if len(near) == 0:
            return None
        a = np.arccos(np.clip(np.abs(step @ heading), 0, 1))
        b = np.arccos(np.clip(np.abs((step * axis[near]).sum(1)), 0, 1))
        score = value[near] * np.exp(-k * (a + b) ** 2)
        top = np.lexsort((distance, -score))[0]
        if score[top] <= min_continuation:
            return None
        return int(near[top]), float(score[top])

    def grow(i: int, heading: np.ndarray) -> tuple[list[int], list[float]]:
        path, scores, visited = [], [], {i}
        while (step := best_step(i, heading)) is not None and step[0] not in visited:
            j = step[0]
            path.append(j)
            scores.append(step[1])
            visited.add(j)
            heading = axis[j] * np.sign(axis[j] @ (voxels[j] - voxels[i]) or 1)
            i = j
        return path, scores

    filaments = []
    order = np.argsort(-value, kind="stable")
    for seed in order[value[order] > min_seed]:
        if not free[seed]:
            continue
        ahead, ahead_score = grow(seed, axis[seed])
        behind, behind_score = grow(seed, -axis[seed])
        if not ahead and not behind:
            continue
        points = voxels[[*behind[::-1], seed, *ahead]].astype(np.float32)
        seed_score = float(np.mean(behind_score[:1] + ahead_score[:1]))
        _exclude(free, tree, points, min_distance)
        filament = Filament(
            torch.from_numpy(points),
            torch.tensor([*behind_score[::-1], seed_score, *ahead_score]),
        )
        if filament.length >= min_length:
            filaments.append(filament)
    return filaments


def _exclude(
    free: np.ndarray, tree: cKDTree, points: np.ndarray, distance: float
) -> None:
    """Mark voxels within a distance of a polyline as taken."""
    if distance <= 0:
        return
    for a, b in itertools.pairwise(points):
        ab = b - a
        reach = np.linalg.norm(ab) / 2 + distance
        near = np.asarray(tree.query_ball_point((a + b) / 2, reach))
        if len(near) == 0:
            continue
        p = tree.data[near] - a
        t = np.clip(p @ ab / max(ab @ ab, 1e-12), 0, 1)
        d = np.linalg.norm(p - t[:, None] * ab, axis=1)
        free[near[d <= distance + 1e-6]] = False
