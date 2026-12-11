"""Binning viewing directions on the H3 equal-area hexagonal grid.

H3 (https://h3geo.org) tiles the sphere with hexagons (and 12 pentagons) at 16
resolutions. Directions are mapped to (latitude, longitude) with the volume's z
axis as the north pole and longitude measured from x towards y, so RELION's
``tilt`` is ``90 - latitude`` and ``rot`` is the longitude.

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

Cells are 64-bit H3 indices stored as ``int64``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import h3.api.basic_int as h3
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "MAX_RESOLUTION",
    "bin_directions",
    "cell_to_direction",
    "counts_to_density",
    "direction_to_cell",
    "lookup",
]

MAX_RESOLUTION = 5


def _check_resolution(resolution: int) -> None:
    if not 0 <= resolution <= MAX_RESOLUTION:
        raise ValueError(
            f"resolution must be in [0, {MAX_RESOLUTION}], got {resolution}"
        )


def direction_to_cell(directions: ArrayLike, resolution: int) -> NDArray[np.int64]:
    """H3 cells containing zyx directions.

    Parameters
    ----------
    directions : ArrayLike
        ``(..., 3)`` zyx vectors; they are normalised first.
    resolution : int
        H3 resolution, 0 (coarsest) to 5.

    Returns
    -------
    NDArray[np.int64]
        ``(...)`` H3 cell indices.
    """
    _check_resolution(resolution)
    directions = np.asarray(directions, dtype=np.float64)
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    z, y, x = directions[..., 0], directions[..., 1], directions[..., 2]
    lat = np.rad2deg(np.arcsin(np.clip(z, -1.0, 1.0))).ravel().tolist()
    lng = np.rad2deg(np.arctan2(y, x)).ravel().tolist()
    cells = [
        h3.latlng_to_cell(_lat, _lng, resolution)
        for _lat, _lng in zip(lat, lng, strict=True)
    ]
    return np.asarray(cells, dtype=np.int64).reshape(directions.shape[:-1])


def cell_to_direction(cells: ArrayLike) -> NDArray[np.float64]:
    """Zyx unit vectors through the centres of H3 cells.

    Parameters
    ----------
    cells : ArrayLike
        ``(...)`` H3 cell indices.

    Returns
    -------
    NDArray[np.float64]
        ``(..., 3)`` zyx unit vectors.
    """
    cells = np.asarray(cells, dtype=np.int64)
    latlng = np.array(
        [h3.cell_to_latlng(int(cell)) for cell in cells.ravel().tolist()],
        dtype=np.float64,
    ).reshape(*cells.shape, 2)
    lat, lng = np.deg2rad(latlng[..., 0]), np.deg2rad(latlng[..., 1])
    return np.stack(
        [np.sin(lat), np.cos(lat) * np.sin(lng), np.cos(lat) * np.cos(lng)], axis=-1
    )


def bin_directions(
    directions: ArrayLike, resolution: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Count zyx directions per H3 cell.

    Parameters
    ----------
    directions : ArrayLike
        ``(..., 3)`` zyx vectors, e.g. from :func:`viewing_directions`. All leading
        axes (particles, symmetry mates, ...) are pooled.
    resolution : int
        H3 resolution, 0 (coarsest) to 5.

    Returns
    -------
    cells, counts : tuple[NDArray[np.int64], NDArray[np.int64]]
        Sorted occupied cells and the number of directions in each.
    """
    cells = direction_to_cell(directions, resolution)
    unique, counts = np.unique(cells, return_counts=True)
    return unique, counts.astype(np.int64)


def counts_to_density(cells: ArrayLike, counts: ArrayLike) -> NDArray[np.float64]:
    """Probability density per cell, relative to a uniform distribution.

    Each cell's share of the directions is divided by its share of the sphere's
    area (H3 cells are only approximately equal-area), so a uniform distribution
    of directions has density 1 everywhere and a cell with density 2 holds twice
    its fair share.

    Parameters
    ----------
    cells : ArrayLike
        ``(n,)`` H3 cell indices, all at the same resolution.
    counts : ArrayLike
        ``(n,)`` directions per cell.

    Returns
    -------
    NDArray[np.float64]
        ``(n,)`` density relative to uniform.
    """
    cells = np.asarray(cells, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total == 0:
        return np.zeros_like(counts)
    area = np.array(
        [h3.cell_area(int(cell), unit="rads^2") for cell in cells.tolist()],
        dtype=np.float64,
    )
    return (counts / total) / (area / (4 * np.pi))


def lookup(
    cells: ArrayLike, values: ArrayLike, query: ArrayLike, fill_value: float = 0.0
) -> NDArray[np.float64]:
    """Values of cells at the query cells, ``fill_value`` where a cell is absent.

    Parameters
    ----------
    cells : ArrayLike
        ``(n,)`` H3 cell indices with a value.
    values : ArrayLike
        ``(n,)`` the value of each cell.
    query : ArrayLike
        ``(...)`` H3 cell indices to look up.
    fill_value : float
        Value for query cells not in ``cells``.

    Returns
    -------
    NDArray[np.float64]
        ``(...)`` values.
    """
    cells = np.asarray(cells, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    query = np.asarray(query, dtype=np.int64)
    order = np.argsort(cells)
    cells, values = cells[order], values[order]
    if len(cells) == 0:
        return np.full(query.shape, fill_value, dtype=np.float64)
    idx = np.clip(np.searchsorted(cells, query), 0, len(cells) - 1)
    found = cells[idx] == query
    return np.where(found, values[idx], fill_value)
