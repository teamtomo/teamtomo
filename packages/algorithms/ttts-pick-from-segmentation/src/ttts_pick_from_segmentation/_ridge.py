"""The middle of segmented sheets and tubes, from the curvature of the segmentation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label
from scipy.spatial import KDTree

if TYPE_CHECKING:
    import torch

# a segmented bilayer is about this thick, in Angstroms
THICKNESS = 40.0


def find_ridge(
    probabilities: torch.Tensor,
    pixel_spacing: float,
    smoothing: float = 30.0,
    threshold: float = 0.5,
    min_area: float = 1e5,
) -> tuple[np.ndarray, np.ndarray]:
    """Points in the middle of a segmented sheet, each with the sheet's normal.

    A segmented sheet is a slab. Smoothed, it becomes a ridge, and the logarithm of a
    ridge is close to a parabola across it. Its curvature gives the normal and its slope
    the distance to the middle, at each voxel by itself.

    Parameters
    ----------
    probabilities : torch.Tensor
        `(d, h, w)` probabilities or mask of sheets, such as membranes.
    pixel_spacing : float
        Angstroms per voxel.
    smoothing : float
        Standard deviation in Angstroms of the smoothing.
    threshold : float
        Voxels above this probability are part of a sheet.
    min_area : float
        Connected sheets of a smaller area, in square Angstroms, are left out.

    Returns
    -------
    points, normals : np.ndarray
        `(n, 3)` zyx voxel coordinates, about one per voxel of the sheet's area, and
        `(n, 3)` zyx unit vectors. The side they point to is arbitrary.
    """
    p = probabilities.detach().cpu().float().numpy()
    everywhere = np.ones((3, 3, 3), dtype=bool)
    labels, _ = label(p > threshold, structure=everywhere)
    large = np.bincount(labels.ravel()) >= min_area * THICKNESS / pixel_spacing**3
    large[0] = False
    sheet = large[labels]
    del labels
    near = binary_dilation(sheet, everywhere)
    for axis in range(3):  # no derivatives on the border
        near.swapaxes(0, axis)[[0, -1]] = False
    voxels = np.argwhere(near)

    sigma = smoothing / pixel_spacing
    smooth = gaussian_filter(p, sigma, mode="nearest", truncate=3.0)
    np.log(np.maximum(smooth, 1e-6, out=smooth), out=smooth)
    gradient, hessian = derivatives(smooth, voxels)
    # eigenvalues ascend, and across a ridge the curvature is the most negative
    curvatures, directions = np.linalg.eigh(hessian)
    curvature, normals = curvatures[:, 0], directions[:, :, 0]
    offset = -(gradient * normals).sum(axis=1) / np.minimum(curvature, -1e-6)
    points = voxels + offset[:, None] * normals

    # 0.6 leaves no holes where the sheet is oblique to the voxels
    keep = (curvature < 0) & (np.abs(offset) <= 0.6)
    points, normals = points[keep], normals[keep]
    segmented = sheet[tuple(points.round().astype(int).T)]
    return points[segmented], normals[segmented]


def derivatives(
    volume: np.ndarray, voxels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient `(n, 3)` and Hessian `(n, 3, 3)` of a volume.

    By central differences at `(n, 3)` voxels, none of them on the border.
    """

    def at(step: np.ndarray) -> np.ndarray:
        return volume[tuple((voxels + step).T)].astype(float)

    n, steps = len(voxels), np.eye(3, dtype=int)
    gradient, hessian = np.empty((n, 3)), np.empty((n, 3, 3))
    middle = at(np.zeros(3, dtype=int))
    for i, a in enumerate(steps):
        ahead, behind = at(a), at(-a)
        gradient[:, i] = (ahead - behind) / 2
        hessian[:, i, i] = ahead - 2 * middle + behind
        for j, b in enumerate(steps[:i]):
            mixed = (at(a + b) - at(a - b) - at(b - a) + at(-a - b)) / 4
            hessian[:, i, j] = hessian[:, j, i] = mixed
    return gradient, hessian


def separate(points: np.ndarray, distance: float) -> np.ndarray:
    """Indices of points at least `distance` from all points kept before them."""
    tree, free, keep = KDTree(points), np.ones(len(points), dtype=bool), []
    for i in range(len(points)):
        if free[i]:
            keep.append(i)
            free[tree.query_ball_point(points[i], distance)] = False
    return np.array(keep, dtype=int)
