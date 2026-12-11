"""Sample a per-cell density on a polar grid over the upper hemisphere."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from teamtomo_orientation_distribution._h3_grid import (
    _check_resolution,
    bin_directions,
    counts_to_density,
    direction_to_cell,
    lookup,
)
from teamtomo_orientation_distribution._poses import viewing_directions
from teamtomo_orientation_distribution._symmetry import expand_symmetry

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = ["hemisphere_density", "hemisphere_grid", "orientation_density"]

# approximate H3 cell spacing (degrees) per resolution
_CELL_SPACING = {0: 20.0, 1: 7.5, 2: 3.0, 3: 1.0, 4: 0.4, 5: 0.17}
_MIN_STEP = 0.2  # degrees: finest polar grid, bounds the cost at resolutions 4-5


def _grid_step(resolution: int) -> float:
    """Polar grid step (degrees): about a sixth of a cell, at least 0.2°."""
    return max(_CELL_SPACING[resolution] / 6, _MIN_STEP)


def hemisphere_grid(
    step: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """A polar grid over the upper hemisphere and the direction of each bin.

    Bins are regular in polar angle (from the volume's z axis, 0-90°) and in
    azimuth (from x towards y, 0-360°); each bin's direction is at its centre.

    Parameters
    ----------
    step : float
        Bin size in degrees, in both polar angle and azimuth (rounded so the
        bins tile the ranges exactly).

    Returns
    -------
    azimuth_edges, polar_edges, directions
        ``(n_azimuth + 1,)`` azimuth edges in radians, ``(n_polar + 1,)`` polar
        angle edges in degrees, and ``(n_polar, n_azimuth, 3)`` zyx unit vectors.
    """
    n_polar = int(np.ceil(90.0 / step))
    n_azimuth = int(np.ceil(360.0 / step))
    polar_edges = np.linspace(0.0, 90.0, n_polar + 1)
    azimuth_edges = np.linspace(0.0, 2 * np.pi, n_azimuth + 1)
    polar = np.deg2rad(0.5 * (polar_edges[1:] + polar_edges[:-1]))[:, None]
    azimuth = (0.5 * (azimuth_edges[1:] + azimuth_edges[:-1]))[None, :]
    directions = np.stack(
        np.broadcast_arrays(
            np.cos(polar),
            np.sin(polar) * np.sin(azimuth),
            np.sin(polar) * np.cos(azimuth),
        ),
        axis=-1,
    )
    return azimuth_edges, polar_edges, directions


@lru_cache(maxsize=6)
def _hemisphere_cells(
    resolution: int,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]
]:
    """Grid edges and the cells at, and opposite to, each bin (cached, read-only)."""
    azimuth_edges, polar_edges, directions = hemisphere_grid(_grid_step(resolution))
    upper = direction_to_cell(directions, resolution)
    lower = direction_to_cell(-directions, resolution)
    for array in (azimuth_edges, polar_edges, upper, lower):
        array.setflags(write=False)
    return azimuth_edges, polar_edges, upper, lower


def hemisphere_density(
    cells: ArrayLike,
    values: ArrayLike,
    resolution: int,
    fold_antipodal: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Per-cell values sampled on a polar grid over the upper hemisphere.

    Directions in the lower hemisphere are *folded* onto the upper one: a
    projection along ``-d`` is the mirror image of the projection along ``d`` and
    samples the same central slice of the 3D Fourier transform, so with
    ``fold_antipodal=True`` each bin shows the mean of the values of the cells at
    ``d`` and at ``-d``. For a density relative to uniform this mean is the
    density of the folded distribution relative to uniform on the hemisphere.

    The grid step is about a sixth of an H3 cell (at least 0.2°), and the
    bin-to-cell mapping is cached per resolution.

    Parameters
    ----------
    cells : ArrayLike
        ``(n,)`` H3 cell indices at ``resolution``.
    values : ArrayLike
        ``(n,)`` value per cell; cells not listed are 0.
    resolution : int
        H3 resolution of ``cells``.
    fold_antipodal : bool
        Average each direction with its opposite (see above). If False, only the
        upper hemisphere's own cells are shown.

    Returns
    -------
    azimuth_edges, polar_edges, density
        ``(n_azimuth + 1,)`` azimuth edges (radians), ``(n_polar + 1,)`` polar
        angle edges (degrees) and the ``(n_polar, n_azimuth)`` values, ready for
        ``PolarAxes.pcolormesh(azimuth_edges, polar_edges, density)``.
    """
    _check_resolution(resolution)
    azimuth_edges, polar_edges, upper, lower = _hemisphere_cells(resolution)
    density = lookup(cells, values, upper)
    if fold_antipodal:
        density = 0.5 * (density + lookup(cells, values, lower))
    return azimuth_edges, polar_edges, density


def orientation_density(
    rotation_matrices: ArrayLike,
    resolution: int,
    symmetry: str | None = None,
    fold_antipodal: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Density of viewing directions relative to uniform, on the hemisphere grid.

    Viewing directions, symmetry-expanded if ``symmetry`` is given, are binned on
    the H3 grid, converted to density relative to uniform and sampled by
    :func:`hemisphere_density`, whose return value this is.
    """
    if symmetry is not None:
        rotation_matrices = expand_symmetry(rotation_matrices, symmetry)
    directions = viewing_directions(rotation_matrices)
    cells, counts = bin_directions(directions, resolution)
    density = counts_to_density(cells, counts)
    return hemisphere_density(
        cells, density, resolution=resolution, fold_antipodal=fold_antipodal
    )
