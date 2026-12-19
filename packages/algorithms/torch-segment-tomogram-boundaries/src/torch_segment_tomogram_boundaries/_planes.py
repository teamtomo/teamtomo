"""Fit planes to the top and bottom of a slab mask."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

Plane = tuple[float, float, float]


class SlabPlanes(NamedTuple):
    """Top and bottom planes ``z = a*x + b*y + c`` (voxels; x = w, y = h, z = d)."""

    top: Plane
    bottom: Plane


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _surface_zyx(mask: torch.Tensor) -> np.ndarray:
    """(N, 3) coordinates of mask voxels with a 6-neighbour outside the mask."""
    m = mask.bool()
    padded = torch.zeros(
        tuple(n + 2 for n in m.shape), dtype=torch.bool, device=m.device
    )
    padded[1:-1, 1:-1, 1:-1] = m
    interior = (
        m
        & padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )
    return torch.nonzero(m & ~interior).cpu().numpy()


def _downsample(points: np.ndarray, grid_size: int) -> np.ndarray:
    """Mean of the points in each cell of a ``grid_size`` voxel grid."""
    if len(points) == 0:
        return points
    keys = np.floor(points / grid_size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    sums = np.zeros((int(inverse.max()) + 1, 3))
    np.add.at(sums, inverse, points)
    return sums / np.bincount(inverse)[:, None]


def _lstsq_plane(points: np.ndarray) -> Plane:
    """Least-squares ``z = a*x + b*y + c`` through (N, 3) xyz points."""
    centre = points.mean(axis=0)
    p = points - centre
    design = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
    a, b, c0 = np.linalg.lstsq(design, p[:, 2], rcond=None)[0]
    return float(a), float(b), float(c0 + centre[2] - a * centre[0] - b * centre[1])


def _fit_plane(
    points: np.ndarray,
    device: torch.device,
    angle_res: int = 60,
    dist_res: int = 200,
    refine_iters: int = 5,
) -> Plane:
    """Hough vote over plane normals, then least squares on the winner's inliers."""
    if len(points) < 50:
        raise ValueError(f"not enough points ({len(points)}) to fit a plane")
    pts = np.asarray(points, dtype=np.float64)
    centre = pts.mean(axis=0)
    pc = pts - centre
    # centred float32 keeps precision and runs on every backend (MPS has no float64)
    p = torch.from_numpy(pc.astype(np.float32)).to(device)

    angles = torch.linspace(0, np.pi, angle_res, device=device)
    phi, theta = torch.meshgrid(angles, angles, indexing="xy")
    normals = torch.stack(
        [
            (torch.sin(phi) * torch.cos(theta)).ravel(),
            (torch.sin(phi) * torch.sin(theta)).ravel(),
            torch.cos(phi).ravel(),
        ],
        dim=1,
    )
    radius = float(p.norm(dim=1).max()) + 1e-6
    bin_width = 2 * radius / dist_res
    chunk = max(1, (1 << 26) // p.shape[0])  # bounds the (chunk, N) distance matrix
    best_votes, best_idx, best_bin = -1.0, 0, 0
    for start in range(0, len(normals), chunk):
        n_chunk = normals[start : start + chunk]
        bins = ((p @ n_chunk.T + radius) / bin_width).long().clamp_(0, dist_res - 1)
        votes = torch.zeros(
            (len(n_chunk), dist_res), dtype=torch.float32, device=device
        )
        votes.scatter_add_(
            1, bins.T.contiguous(), torch.ones_like(bins.T, dtype=torch.float32)
        )
        peak, flat = votes.view(-1).max(0)
        if float(peak) > best_votes:
            best_votes = float(peak)
            best_idx, best_bin = start + int(flat) // dist_res, int(flat) % dist_res

    nx, ny, nz = (float(v) for v in normals[best_idx])
    if abs(nz) < 1e-6:
        raise ValueError("the best plane is parallel to z; cannot fit z = ax + by + c")
    offset = (best_bin + 0.5) * bin_width - radius
    a, b, c = -nx / nz, -ny / nz, offset / nz
    for _ in range(refine_iters):
        resid = np.abs(pc[:, 2] - (a * pc[:, 0] + b * pc[:, 1] + c))
        inliers = resid / np.sqrt(a * a + b * b + 1) <= bin_width
        if inliers.sum() < 3:
            break
        a_new, b_new, c_new = _lstsq_plane(pc[inliers])
        converged = max(abs(a_new - a), abs(b_new - b)) < 1e-6 and abs(c_new - c) < 1e-4
        a, b, c = a_new, b_new, c_new
        if converged:
            break
    return a, b, c + centre[2] - a * centre[0] - b * centre[1]


def fit_slab_planes(
    mask: torch.Tensor,
    *,
    downsample_grid_size: int = 8,
    device: str | torch.device | None = None,
) -> SlabPlanes:
    """Fit a plane to the top surface and one to the bottom surface of a slab mask.

    Surface voxels are split into top and bottom at their median height along the
    slab normal (so tilted slabs split correctly), averaged on a coarse grid, and
    each set is fitted by a Hough vote over plane orientations followed by least
    squares on the inliers, which ignores stray blobs.

    Parameters
    ----------
    mask: torch.Tensor
        ``(d, h, w)`` slab mask; nonzero is inside.
    downsample_grid_size: int
        Grid spacing (voxels) for averaging surface points before the fit.
    device: str | torch.device | None
        Device for surface extraction and voting. ``None`` uses CUDA if available,
        otherwise the CPU.

    Returns
    -------
    planes: SlabPlanes
        Top and bottom planes, each ``(a, b, c)`` with ``z = a*x + b*y + c``.
    """
    if mask.ndim != 3:
        raise ValueError(f"expected a (d, h, w) mask, got shape {tuple(mask.shape)}")
    run_on = _default_device() if device is None else torch.device(device)
    coords = _surface_zyx(mask.to(run_on))
    if len(coords) < 1000:
        raise ValueError(f"not enough surface voxels ({len(coords)}) to fit planes")
    xyz = coords[:, ::-1].astype(np.float32)
    centred = xyz - xyz.mean(axis=0)
    normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    height = centred @ normal
    is_top = height >= np.median(height)
    top = _fit_plane(_downsample(xyz[is_top], downsample_grid_size), run_on)
    bottom = _fit_plane(_downsample(xyz[~is_top], downsample_grid_size), run_on)
    return SlabPlanes(top=top, bottom=bottom)


def mask_from_planes(
    planes: SlabPlanes,
    shape: tuple[int, int, int],
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Boolean ``(d, h, w)`` mask of the voxels between the two planes.

    Parameters
    ----------
    planes: SlabPlanes
        Planes from :func:`fit_slab_planes`.
    shape: tuple[int, int, int]
        Shape ``(d, h, w)`` of the mask.
    device: str | torch.device | None
        Device of the mask (default CPU).

    Returns
    -------
    mask: torch.Tensor
        True between the planes, ends included.
    """
    d, h, w = shape
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float64, device=device),
        torch.arange(w, dtype=torch.float64, device=device),
        indexing="ij",
    )
    z_top = planes.top[0] * xx + planes.top[1] * yy + planes.top[2]
    z_bottom = planes.bottom[0] * xx + planes.bottom[1] * yy + planes.bottom[2]
    lo, hi = torch.minimum(z_top, z_bottom), torch.maximum(z_top, z_bottom)
    zz = torch.arange(d, dtype=torch.float64, device=device).view(-1, 1, 1)
    return (zz >= lo) & (zz <= hi)


def slab_thickness(planes: SlabPlanes, shape: tuple[int, int, int]) -> torch.Tensor:
    """Perpendicular distance between the planes at every (y, x) column, in voxels.

    For each column the vertical gap is projected onto each plane's normal and the
    two projections are averaged, so the result does not depend on which plane is
    the reference.

    Parameters
    ----------
    planes: SlabPlanes
        Planes from :func:`fit_slab_planes`.
    shape: tuple[int, int, int]
        Shape ``(d, h, w)`` of the volume.

    Returns
    -------
    thickness: torch.Tensor
        ``(h, w)`` float64 thickness map.
    """
    _, h, w = shape
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float64),
        torch.arange(w, dtype=torch.float64),
        indexing="ij",
    )
    (at, bt, ct), (ab, bb, cb) = planes.top, planes.bottom
    dz = ((at - ab) * xx + (bt - bb) * yy + (ct - cb)).abs()
    scale = 0.5 * (1 / math.sqrt(at**2 + bt**2 + 1) + 1 / math.sqrt(ab**2 + bb**2 + 1))
    return dz * scale
