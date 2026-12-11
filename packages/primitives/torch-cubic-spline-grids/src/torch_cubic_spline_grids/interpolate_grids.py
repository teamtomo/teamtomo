from typing import Optional

import einops
import torch

from torch_cubic_spline_grids.pad_grids import (
    pad_grid_1d,
    pad_grid_2d,
    pad_grid_3d,
    pad_grid_4d,
)
from torch_cubic_spline_grids.utils import (
    MonotonicityType,
    interpolants_to_interpolation_data_1d,
    transform_to_monotonic_nd,
)


def interpolate_grid_1d(
    grid: torch.Tensor,
    u: torch.Tensor,
    matrix: torch.Tensor,
    monotonicity: Optional[MonotonicityType] = None,
) -> torch.Tensor:
    """Uniform cubic spline interpolation on a 1D grid.

    The range [0, 1] covers all data points in the 1D grid.

    Parameters
    ----------
    grid: torch.Tensor
        `(c, w)` array of `w` values in `c` channels to be interpolated.
    u: torch.Tensor
        `(b, 1)` array of query points in the range `[0, 1]` covering the `w`
        dimension of `grid`.
    matrix: torch.Tensor
        `(4, 4)` characteristic matrix for the spline.
    monotonicity: str
        when either 'increasing' or 'decreasing' is specified, ensures
        that control points of spline are monotonic.

    Returns
    -------
    interpolated: torch.Tensor
        `(b, c)` array of interpolated values in each channel.
    """
    if grid.ndim == 1:
        grid = einops.rearrange(grid, 'w -> 1 w')
    _, w = grid.shape

    # handle interpolation at edges by extending grid of control points according to
    # local gradients
    grid = pad_grid_1d(grid)

    if monotonicity:
        grid = transform_to_monotonic_nd(grid, ndims=1, monotonicity=monotonicity)
    return _interpolate_padded_grid_nd(grid, u, matrix=matrix, resolution=(w,))


def interpolate_grid_2d(
    grid: torch.Tensor,
    u: torch.Tensor,
    matrix: torch.Tensor,
    monotonicity: Optional[MonotonicityType] = None,
) -> torch.Tensor:
    """Uniform cubic B-spline interpolation on a 2D grid.

    Parameters
    ----------
    grid: torch.Tensor
        `(c, h, w)` multichannel 2D grid.
    u: torch.Tensor
        `(b, 2)` array of values in the range `[0, 1]`.
        `[0, 1]` in `u[:, 0]` covers dim -2 (h) of `grid`
        `[0, 1]` in `u[:, 1]` covers dim -1 (w) of `grid`
    matrix: torch.Tensor
        `(4, 4)` characteristic matrix for the spline.
    monotonicity: str
        when either 'increasing' or 'decreasing' is specified, ensures
        that control points of spline are monotonic.

    Returns
    -------
    `(b, c)` array of interpolated values in each channel.
    """
    if grid.ndim == 2:
        grid = einops.rearrange(grid, 'h w -> 1 h w')
    _, h, w = grid.shape

    # pad grid to handle interpolation at edges.
    grid = pad_grid_2d(grid)

    if monotonicity:
        grid = transform_to_monotonic_nd(grid, ndims=2, monotonicity=monotonicity)
    return _interpolate_padded_grid_nd(grid, u, matrix=matrix, resolution=(h, w))


def interpolate_grid_3d(
    grid: torch.Tensor,
    u: torch.Tensor,
    matrix: torch.Tensor,
    monotonicity: Optional[MonotonicityType] = None,
) -> torch.Tensor:
    """Uniform cubic B-spline interpolation on a 3D grid.

    Parameters
    ----------
    grid: torch.Tensor
        `(c, d, h, w)` multichannel 3D grid.
    u: torch.Tensor
        `(b, 3)` array of values in the range [0, 1].
        [0, 1] in b[:, 0] covers depth dim `d` of `grid`
        [0, 1] in b[:, 1] covers height dim `h` of `grid`
        [0, 1] in b[:, 2] covers width dim `w` of `grid`
    matrix: torch.Tensor
        `(4, 4)` characteristic matrix for the spline.
    monotonicity: str
        when either 'increasing' or 'decreasing' is specified, ensures
        that control points of spline are monotonic.

    Returns
    -------
    `(b, c)` array of c-dimensional interpolated values
    """
    if grid.ndim == 3:
        grid = einops.rearrange(grid, 'd h w -> 1 d h w')
    _, n_samples_d, n_samples_h, n_samples_w = grid.shape

    # expand grid to handle interpolation at edges
    grid = pad_grid_3d(grid)

    if monotonicity:
        grid = transform_to_monotonic_nd(grid, ndims=3, monotonicity=monotonicity)
    resolution = (n_samples_d, n_samples_h, n_samples_w)
    return _interpolate_padded_grid_nd(grid, u, matrix=matrix, resolution=resolution)


def interpolate_grid_4d(
    grid: torch.Tensor,
    u: torch.Tensor,
    matrix: torch.Tensor,
    monotonicity: Optional[MonotonicityType] = None,
) -> torch.Tensor:
    """Uniform cubic B-spline interpolation on a 4D grid.

    Parameters
    ----------
    grid: torch.Tensor
        `(c, u, d, h, w)` multichannel 4D grid.
    u: torch.Tensor
        `(b, 4)` array of values in the range [0, 1].
        [0, 1] in b[:, 0] covers time dim `u` of `grid`
        [0, 1] in b[:, 1] covers depth dim `d` of `grid`
        [0, 1] in b[:, 2] covers height dim `h` of `grid`
        [0, 1] in b[:, 3] covers width dim `w` of `grid`
    matrix: torch.Tensor
        `(4, 4)` characteristic matrix for the spline.
    monotonicity: str
        when either 'increasing' or 'decreasing' is specified, ensures
        that control points of spline are monotonic.

    Returns
    -------
    `(b, c)` array of c-dimensional interpolated values
    """
    if grid.ndim == 4:
        grid = einops.rearrange(grid, 't d h w -> 1 t d h w')
    _, t, d, h, w = grid.shape

    # expand grid to handle interpolation at edges
    grid = pad_grid_4d(grid)

    if monotonicity:
        # note: only the last 3 dims are made monotonic, as before
        grid = transform_to_monotonic_nd(grid, ndims=3, monotonicity=monotonicity)
    return _interpolate_padded_grid_nd(grid, u, matrix=matrix, resolution=(t, d, h, w))


def _interpolate_padded_grid_nd(
    grid: torch.Tensor,
    u: torch.Tensor,
    matrix: torch.Tensor,
    resolution: tuple,
) -> torch.Tensor:
    """Separable cubic spline interpolation on a padded `(c, *spatial)` grid.

    The tensor-product spline is evaluated as a weighted sum of the `4**ndim`
    neighbouring control points. The weights along each axis are
    `[1, t, t^2, t^3] @ matrix`, so the result is the same as interpolating
    pieces one axis at a time (`interpolate_pieces_nd`). The control points are
    gathered with a single flat index into the grid and the characteristic
    matrix is applied once per axis instead of once per 1D piece, which avoids
    thousands of tiny batched matmuls and keeps everything on the grid's device.

    Parameters
    ----------
    grid: torch.Tensor
        `(c, *spatial)` padded multichannel grid, `spatial[i] = resolution[i] + 2`
        (or `+3` when `resolution[i] == 1`).
    u: torch.Tensor
        `(b, ndim)` query points in `[0, 1]`.
    matrix: torch.Tensor
        `(4, 4)` characteristic matrix for the spline.
    resolution: tuple
        Size of each spatial dim before padding.

    Returns
    -------
    `(b, c)` interpolated values in each channel.
    """
    ndim = len(resolution)
    c = grid.shape[0]
    b = u.shape[0]
    grid = grid.contiguous()
    strides = grid.stride()[1:]

    flat_idx: Optional[torch.Tensor] = None
    weights: Optional[torch.Tensor] = None
    for dim in range(ndim):
        idx, t = interpolants_to_interpolation_data_1d(u[:, dim], resolution[dim])
        # (b, 4) per-axis weights for control points [p0, p1, p2, p3]
        t2 = t * t
        powers = torch.stack([torch.ones_like(t), t, t2, t2 * t], dim=-1)
        w = powers @ matrix
        # outer sum of flat indices / outer product of weights -> (b, 4, ..., 4)
        shape = (b,) + (1,) * dim + (4,)
        idx = idx.view(shape) * strides[dim]
        w = w.view(shape)
        if flat_idx is None or weights is None:
            flat_idx, weights = idx, w
        else:
            flat_idx = flat_idx.unsqueeze(-1) + idx
            weights = weights.unsqueeze(-1) * w
    assert flat_idx is not None and weights is not None  # ndim >= 1
    flat_idx = flat_idx.reshape(1, -1)  # (1, b * 4**ndim)
    weights = weights.reshape(b, -1)  # (b, 4**ndim)

    # gather (backward: scatter_add) is much cheaper than advanced indexing
    # (backward: index_put_ with accumulate) on CPU and similar on MPS
    flat_idx = flat_idx.expand(c, -1)
    control_points = grid.reshape(c, -1).gather(1, flat_idx).view(c, b, -1)
    interpolated = (control_points * weights).sum(dim=-1)  # (c, b)
    return einops.rearrange(interpolated, 'c b -> b c')
