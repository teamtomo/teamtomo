"""Points spread over a segmented surface, with its normals."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (
    breadth_first_order,
    connected_components,
    minimum_spanning_tree,
)
from scipy.spatial import KDTree

from ._picks import Picks
from ._ridge import find_ridge, separate


def pick_surface(
    probabilities: torch.Tensor,
    pixel_spacing: float,
    distance: float,
    height: float = 0.0,
    seed: int = 0,
    **options: Any,
) -> Picks:
    """Points at least `distance` apart on a surface, each with the normal.

    Pick closer than the particles are, by about half their spacing, so that every
    particle has a pick nearby. Refinement then moves the picks onto particles, and
    duplicates are removed.

    Parameters
    ----------
    probabilities : torch.Tensor
        `(d, h, w)` probabilities or mask of a sheet, such as a membrane.
    pixel_spacing : float
        Angstroms per voxel.
    distance : float
        Smallest distance between two picks in Angstroms. Each point of the surface has
        a pick within this distance.
    height : float
        Move the picks this far along the normal, in Angstroms. Negative moves inwards
        on a closed surface.
    seed : int
        Of the random order in which points are chosen.
    **options
        `smoothing` in Angstroms (30), `threshold` (0.5) and `min_area` in square
        Angstroms (1e5), below which a surface is left out.

    Returns
    -------
    Picks
        Normals agree within a group, which is one connected surface. They point
        outwards if it is closed or curves around something, but the side is arbitrary
        for a flat one. Scores are the probabilities.
    """
    on_ridge, normals = find_ridge(probabilities, pixel_spacing, **options)
    centre = np.array([s // 2 for s in probabilities.shape])
    points = (on_ridge - centre) * pixel_spacing
    if len(points) == 0:
        empty = torch.zeros(0, 3)
        return Picks(empty, empty, torch.zeros(0), torch.zeros(0, dtype=torch.long))

    order = np.random.default_rng(seed).permutation(len(points))
    # normals and groups come from a dense set, whatever the distance between picks
    dense = order[separate(points[order], 2 * pixel_spacing)]
    dense_normals, dense_groups = _agree(points[dense], normals[dense], pixel_spacing)
    chosen = separate(points[dense], distance)
    positions = points[dense][chosen]
    axes, groups = dense_normals[chosen], dense_groups[chosen]
    voxels = torch.from_numpy(on_ridge[dense][chosen]).round().long()
    scores = probabilities.cpu()[tuple(voxels.T)].float()
    return Picks(
        positions=torch.from_numpy(positions + height * axes).float(),
        axes=torch.from_numpy(axes).float(),
        scores=scores,
        groups=torch.from_numpy(groups).long(),
    )


def _agree(
    points: np.ndarray, normals: np.ndarray, pixel_spacing: float
) -> tuple[np.ndarray, np.ndarray]:
    """Flip normals so that neighbours agree, and number the connected surfaces.

    Signs spread along the tree of neighbours whose normals are the most parallel
    (Hoppe et al. 1992), which goes around sharp edges instead of across them.
    """
    n = len(points)
    pairs = KDTree(points).query_pairs(5 * pixel_spacing, output_type="ndarray")
    i, j = pairs.T
    # zero would mean no edge
    cost = 1.0 + 1e-6 - np.abs((normals[i] * normals[j]).sum(axis=1))
    graph = coo_matrix((cost, (i, j)), shape=(n, n)).tocsr()
    n_groups, groups = connected_components(graph, directed=False)
    tree = minimum_spanning_tree(graph)
    normals = normals.copy()
    first = np.unique(groups, return_index=True)[1]
    for group in range(n_groups):
        walk, parent = breadth_first_order(tree, first[group], directed=False)
        for k in walk[1:]:
            if normals[k] @ normals[parent[k]] < 0:
                normals[k] = -normals[k]
        member = groups == group
        outwards = points[member] - points[member].mean(axis=0)
        if (outwards * normals[member]).sum() < 0:
            normals[member] = -normals[member]
    return normals, groups
