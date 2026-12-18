"""Viewing-direction density on the H3 equal-area hexagonal grid of the sphere.

H3 (https://h3geo.org) tiles the sphere with hexagons (and 12 pentagons) of
nearly equal area at 16 resolutions; resolutions 0-5 are supported here.

==========  ===========  ====================
resolution  cells        approx. cell spacing
==========  ===========  ====================
0           122          20°
1           842          7.5°
2           5,882        3°
3           41,162       1°
4           288,122      0.4°
5           2,016,842    0.17°
==========  ===========  ====================

Conventions
-----------
- Directions are zyx vectors. On the H3 globe the z axis is the north pole and
  longitude is measured from x towards y.
- A pose is a zyx rotation matrix ``R`` acting on zyx column vectors, as in
  ``torch_fourier_slice.project_3d_to_2d``: the image is a projection along z
  of the volume rotated by ``R``. The *viewing direction*, the direction in the
  unrotated volume that is projected along, is ``R.T @ (1, 0, 0) == R[0, :]``.
- Density is relative to uniform: a cell's share of the directions divided by
  its share of the sphere's area, so a uniform distribution is 1 everywhere.
- Cells are H3 indices stored as ``int64``. The H3 library runs on the CPU;
  results are returned on the device of the input.

Typical use::

    ops = torch_so3.point_group_operators("D7")
    cells, density = viewing_direction_density(R, resolution=2, symmetry_operators=ops)
    azimuth_edges, polar_edges, grid = hemisphere_density(cells, density, 2)
"""

from functools import lru_cache

import h3.api.basic_int as _h3
import torch

__all__ = [
    "MAX_RESOLUTION",
    "cells_to_directions",
    "count_directions",
    "density_relative_to_uniform",
    "directions_to_cells",
    "hemisphere_density",
    "hemisphere_grid",
    "lookup_cell_values",
    "viewing_direction_density",
    "viewing_directions",
]

MAX_RESOLUTION = 5

# approximate H3 cell spacing (degrees) per resolution
_CELL_SPACING = {0: 20.0, 1: 7.5, 2: 3.0, 3: 1.0, 4: 0.4, 5: 0.17}
_MIN_STEP = 0.2  # degrees: finest hemisphere grid, bounds the cost at res 4-5


def _check_resolution(resolution: int) -> None:
    if not 0 <= resolution <= MAX_RESOLUTION:
        raise ValueError(
            f"resolution must be in [0, {MAX_RESOLUTION}], got {resolution}"
        )


def viewing_directions(rotation_matrices: torch.Tensor) -> torch.Tensor:
    """Viewing directions of poses, as zyx unit vectors in the volume's frame.

    For a pose ``R`` the image is a projection along z of the volume rotated by
    ``R``, so the direction projected along, in the frame of the unrotated
    volume, is ``R.T @ (1, 0, 0)``: the first row of ``R``.

    Parameters
    ----------
    rotation_matrices : torch.Tensor
        ``(..., 3, 3)`` zyx rotation matrices.

    Returns
    -------
    torch.Tensor
        ``(..., 3)`` zyx unit vectors.
    """
    rotation_matrices = torch.as_tensor(rotation_matrices)
    if rotation_matrices.shape[-2:] != (3, 3):
        raise ValueError(
            "rotation_matrices must have shape (..., 3, 3), "
            f"got {tuple(rotation_matrices.shape)}"
        )
    return rotation_matrices[..., 0, :].contiguous()


def directions_to_cells(directions: torch.Tensor, resolution: int) -> torch.Tensor:
    """H3 cells containing zyx directions.

    Parameters
    ----------
    directions : torch.Tensor
        ``(..., 3)`` zyx vectors; they are normalised first.
    resolution : int
        H3 resolution, 0 (coarsest) to 5.

    Returns
    -------
    torch.Tensor
        ``(...)`` ``int64`` H3 cell indices.
    """
    _check_resolution(resolution)
    directions = torch.as_tensor(directions)
    d = directions.detach().to("cpu", torch.float64)
    d = d / torch.linalg.vector_norm(d, dim=-1, keepdim=True)
    z, y, x = d[..., 0], d[..., 1], d[..., 2]
    lat = torch.rad2deg(torch.asin(z.clamp(-1.0, 1.0))).ravel().tolist()
    lng = torch.rad2deg(torch.atan2(y, x)).ravel().tolist()
    cells = [
        _h3.latlng_to_cell(_lat, _lng, resolution)
        for _lat, _lng in zip(lat, lng, strict=True)
    ]
    out = torch.tensor(cells, dtype=torch.int64).reshape(d.shape[:-1])
    return out.to(directions.device)


def cells_to_directions(cells: torch.Tensor) -> torch.Tensor:
    """Zyx unit vectors through the centres of H3 cells.

    Parameters
    ----------
    cells : torch.Tensor
        ``(...)`` ``int64`` H3 cell indices.

    Returns
    -------
    torch.Tensor
        ``(..., 3)`` ``float64`` zyx unit vectors.
    """
    cells = torch.as_tensor(cells, dtype=torch.int64)
    latlng = torch.tensor(
        [_h3.cell_to_latlng(cell) for cell in cells.cpu().ravel().tolist()],
        dtype=torch.float64,
    ).reshape(*cells.shape, 2)
    lat, lng = torch.deg2rad(latlng[..., 0]), torch.deg2rad(latlng[..., 1])
    directions = torch.stack(
        [
            torch.sin(lat),
            torch.cos(lat) * torch.sin(lng),
            torch.cos(lat) * torch.cos(lng),
        ],
        dim=-1,
    )
    return directions.to(cells.device)


def count_directions(
    directions: torch.Tensor, resolution: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count zyx directions per H3 cell.

    Parameters
    ----------
    directions : torch.Tensor
        ``(..., 3)`` zyx vectors, e.g. from :func:`viewing_directions`. All
        leading axes (particles, symmetry mates, ...) are pooled.
    resolution : int
        H3 resolution, 0 (coarsest) to 5.

    Returns
    -------
    cells, counts : tuple[torch.Tensor, torch.Tensor]
        ``(n,)`` sorted occupied cells and the number of directions in each,
        both ``int64``.
    """
    cells = directions_to_cells(directions, resolution)
    unique, counts = torch.unique(cells.ravel(), sorted=True, return_counts=True)
    return unique, counts.to(torch.int64)


def density_relative_to_uniform(
    cells: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Probability density per cell, relative to a uniform distribution.

    Each cell's share of the directions is divided by its share of the sphere's
    area (H3 cells are only approximately equal-area), so a uniform distribution
    of directions has density 1 everywhere and a cell with density 2 holds
    twice its fair share.

    Parameters
    ----------
    cells : torch.Tensor
        ``(n,)`` H3 cell indices, all at the same resolution.
    counts : torch.Tensor
        ``(n,)`` directions (or weights) per cell.

    Returns
    -------
    torch.Tensor
        ``(n,)`` ``float64`` density relative to uniform.
    """
    cells = torch.as_tensor(cells, dtype=torch.int64)
    counts = torch.as_tensor(counts).to(torch.float64)
    total = counts.sum()
    if total == 0:
        return torch.zeros_like(counts)
    area = torch.tensor(
        [_h3.cell_area(cell, unit="rads^2") for cell in cells.cpu().tolist()],
        dtype=torch.float64,
        device=counts.device,
    )
    return (counts / total) / (area / (4 * torch.pi))


def viewing_direction_density(
    rotation_matrices: torch.Tensor,
    resolution: int,
    symmetry_operators: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Density of the viewing directions of poses, relative to uniform, per cell.

    A pose ``R`` of a volume with point-group symmetry gives the same image as
    ``R @ S`` for each operator ``S``; with ``symmetry_operators`` every pose is
    expanded to all of these before binning, so the density is that of the
    whole symmetric set.

    Parameters
    ----------
    rotation_matrices : torch.Tensor
        ``(..., 3, 3)`` zyx rotation matrices; all leading axes are pooled.
    resolution : int
        H3 resolution, 0 (coarsest) to 5.
    symmetry_operators : torch.Tensor | None
        ``(n_operators, 3, 3)`` zyx point-group operators, e.g. from
        :func:`torch_so3.point_group_operators`.

    Returns
    -------
    cells, density : tuple[torch.Tensor, torch.Tensor]
        ``(n,)`` occupied H3 cells and their density relative to uniform.
    """
    rotation_matrices = torch.as_tensor(rotation_matrices)
    directions = viewing_directions(rotation_matrices)
    if symmetry_operators is not None:
        # viewing direction of R @ S is (R @ S)[0, :] = S.T @ R[0, :]
        operators = torch.as_tensor(symmetry_operators).to(directions)
        directions = (directions[..., None, None, :] @ operators).squeeze(-2)
    cells, counts = count_directions(directions, resolution)
    return cells, density_relative_to_uniform(cells, counts)


def lookup_cell_values(
    cells: torch.Tensor,
    values: torch.Tensor,
    query: torch.Tensor,
    fill_value: float = 0.0,
) -> torch.Tensor:
    """Values of cells at the query cells, ``fill_value`` where a cell is absent.

    Parameters
    ----------
    cells : torch.Tensor
        ``(n,)`` H3 cell indices with a value.
    values : torch.Tensor
        ``(n,)`` the value of each cell.
    query : torch.Tensor
        ``(...)`` H3 cell indices to look up.
    fill_value : float
        Value for query cells not in ``cells``.

    Returns
    -------
    torch.Tensor
        ``(...)`` values, with the dtype and device of ``values``.
    """
    values = torch.as_tensor(values)
    cells = torch.as_tensor(cells, dtype=torch.int64, device=values.device)
    query = torch.as_tensor(query, dtype=torch.int64).to(values.device)
    if cells.numel() == 0:
        return torch.full(
            query.shape, fill_value, dtype=values.dtype, device=values.device
        )
    cells, order = torch.sort(cells)
    values = values[order]
    idx = torch.searchsorted(cells, query).clamp(max=len(cells) - 1)
    found = cells[idx] == query
    return torch.where(found, values[idx], torch.full_like(values[idx], fill_value))


def hemisphere_grid(step: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A polar grid over the upper hemisphere and the direction of each bin.

    Bins are regular in polar angle (from the z axis, 0-90°) and in azimuth
    (from x towards y, 0-360°); each bin's direction is at its centre.

    Parameters
    ----------
    step : float
        Bin size in degrees, in both polar angle and azimuth (rounded so the
        bins tile the ranges exactly).

    Returns
    -------
    azimuth_edges, polar_edges, directions
        ``(n_azimuth + 1,)`` azimuth edges in radians, ``(n_polar + 1,)`` polar
        angle edges in degrees, and ``(n_polar, n_azimuth, 3)`` zyx unit
        vectors, all ``float64``.
    """
    n_polar = int(-(-90.0 // step))
    n_azimuth = int(-(-360.0 // step))
    polar_edges = torch.linspace(0.0, 90.0, n_polar + 1, dtype=torch.float64)
    azimuth_edges = torch.linspace(
        0.0, 2 * torch.pi, n_azimuth + 1, dtype=torch.float64
    )
    polar = torch.deg2rad(0.5 * (polar_edges[1:] + polar_edges[:-1]))[:, None]
    azimuth = (0.5 * (azimuth_edges[1:] + azimuth_edges[:-1]))[None, :]
    directions = torch.stack(
        torch.broadcast_tensors(
            torch.cos(polar),
            torch.sin(polar) * torch.sin(azimuth),
            torch.sin(polar) * torch.cos(azimuth),
        ),
        dim=-1,
    )
    return azimuth_edges, polar_edges, directions


def _grid_step(resolution: int) -> float:
    """Hemisphere grid step (degrees): about a sixth of a cell, at least 0.2°."""
    return max(_CELL_SPACING[resolution] / 6, _MIN_STEP)


@lru_cache(maxsize=6)
def _hemisphere_cells(
    resolution: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Grid edges and the cells at, and opposite to, each bin (cached; don't mutate)."""
    azimuth_edges, polar_edges, directions = hemisphere_grid(_grid_step(resolution))
    upper = directions_to_cells(directions, resolution)
    lower = directions_to_cells(-directions, resolution)
    return azimuth_edges, polar_edges, upper, lower


def hemisphere_density(
    cells: torch.Tensor,
    values: torch.Tensor,
    resolution: int,
    fold_antipodal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-cell values sampled on a polar grid over the upper hemisphere.

    The grid step is about a sixth of an H3 cell (at least 0.2°), and the
    bin-to-cell mapping is cached per resolution. The result is ready for
    ``PolarAxes.pcolormesh(azimuth_edges, polar_edges, density)``.

    Directions in the lower hemisphere are *folded* onto the upper one: a
    projection along ``-d`` is the mirror image of the projection along ``d``
    and samples the same central slice of the 3D Fourier transform, so with
    ``fold_antipodal=True`` each bin shows the mean of the values of the cells
    at ``d`` and at ``-d``. For a density relative to uniform this mean is the
    density of the folded distribution relative to uniform on the hemisphere.

    Parameters
    ----------
    cells : torch.Tensor
        ``(n,)`` H3 cell indices at ``resolution``.
    values : torch.Tensor
        ``(n,)`` value per cell, e.g. from :func:`viewing_direction_density`;
        cells not listed are 0.
    resolution : int
        H3 resolution of ``cells``.
    fold_antipodal : bool
        Average each direction with its opposite (see above). If False, only
        the upper hemisphere's own cells are shown.

    Returns
    -------
    azimuth_edges, polar_edges, density
        ``(n_azimuth + 1,)`` azimuth edges (radians) and ``(n_polar + 1,)``
        polar angle edges (degrees), ``float64`` on the CPU, and the
        ``(n_polar, n_azimuth)`` values, with the dtype and device of
        ``values``.
    """
    _check_resolution(resolution)
    azimuth_edges, polar_edges, upper, lower = _hemisphere_cells(resolution)
    density = lookup_cell_values(cells, values, upper)
    if fold_antipodal:
        density = 0.5 * (density + lookup_cell_values(cells, values, lower))
    return azimuth_edges.clone(), polar_edges.clone(), density
