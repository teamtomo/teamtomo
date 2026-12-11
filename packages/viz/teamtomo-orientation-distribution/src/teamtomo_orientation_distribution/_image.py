"""Render a per-cell density as an image of the upper hemisphere."""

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

__all__ = [
    "hemisphere_directions",
    "hemisphere_image",
    "orientation_distribution_image",
]


def hemisphere_directions(
    sidelength: int, margin: float = 4.0
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Zyx directions of the pixels of a hemisphere image.

    The image is an azimuthal equidistant projection of the upper (+z) hemisphere,
    seen from +z: a pixel at ``(x, y)`` from the image centre (x right, y up when
    shown with ``origin="lower"``) looks along the direction at polar angle
    ``90° * r / r_max`` from the volume's z axis and azimuth ``atan2(y, x)`` from
    its x axis towards y. The centre is the z axis (top views) and the rim the
    equator (side views). Pixels are sampled at their centres.

    The disc has radius ``sidelength / 2`` pixels. Pixels up to ``margin`` pixels
    beyond it are kept too, with directions just past the equator, so that an
    interpolated display reaches the rim; :func:`plot_orientation_distribution`
    clips the image at the rim.

    Parameters
    ----------
    sidelength : int
        Image side length in pixels.
    margin : float
        Pixels beyond the rim to keep.

    Returns
    -------
    directions, inside : tuple[NDArray[np.float64], NDArray[np.bool_]]
        ``(sidelength, sidelength, 3)`` zyx unit vectors (indexed ``[y, x]``) and
        a ``(sidelength, sidelength)`` mask of the pixels inside the disc plus
        the margin. Directions outside the mask are meaningless.
    """
    coords = (np.arange(sidelength) + 0.5 - sidelength / 2) / (sidelength / 2)
    y, x = np.meshgrid(coords, coords, indexing="ij")
    r = np.hypot(x, y)
    polar = np.deg2rad(90.0) * r
    azimuth = np.arctan2(y, x)
    directions = np.stack(
        [
            np.cos(polar),
            np.sin(polar) * np.sin(azimuth),
            np.sin(polar) * np.cos(azimuth),
        ],
        axis=-1,
    )
    return directions, r <= 1.0 + margin / (sidelength / 2)


@lru_cache(maxsize=4)
def _hemisphere_cells(
    sidelength: int, resolution: int
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
    """Cells at, and opposite to, each pixel inside the disc (cached, read-only)."""
    directions, inside = hemisphere_directions(sidelength)
    upper = direction_to_cell(directions[inside], resolution)
    lower = direction_to_cell(-directions[inside], resolution)
    for array in (upper, lower, inside):
        array.setflags(write=False)
    return upper, lower, inside


def hemisphere_image(
    cells: ArrayLike,
    values: ArrayLike,
    resolution: int,
    sidelength: int = 1024,
    fold_antipodal: bool = True,
) -> np.ma.MaskedArray:
    """Image of per-cell values on the upper hemisphere.

    See :func:`hemisphere_directions` for the projection. Directions with
    a polar angle over 90° (the lower hemisphere) are *folded* onto the upper one: a
    projection along ``-d`` is the mirror image of the projection along ``d`` and
    samples the same central slice of the 3D Fourier transform, so with
    ``fold_antipodal=True`` each pixel shows the mean of the values of the cells
    at ``d`` and at ``-d``. For a density relative to uniform this mean is the
    density of the folded distribution relative to uniform on the hemisphere.

    The pixel-to-cell mapping is cached per ``(sidelength, resolution)``.

    Parameters
    ----------
    cells : ArrayLike
        ``(n,)`` H3 cell indices at ``resolution``.
    values : ArrayLike
        ``(n,)`` value per cell, e.g. from :func:`counts_to_density`. Cells not
        listed are 0.
    resolution : int
        H3 resolution of ``cells``.
    sidelength : int
        Image side length in pixels.
    fold_antipodal : bool
        Average each direction with its opposite (see above). If False, only the
        upper hemisphere's own cells are shown.

    Returns
    -------
    np.ma.MaskedArray
        ``(sidelength, sidelength)`` image indexed ``[y, x]`` (show it with
        ``origin="lower"``), masked outside the disc and a 4 pixel margin (see
        :func:`hemisphere_directions`).
    """
    _check_resolution(resolution)
    upper, lower, inside = _hemisphere_cells(sidelength, resolution)
    pixel_values = lookup(cells, values, upper)
    if fold_antipodal:
        pixel_values = 0.5 * (pixel_values + lookup(cells, values, lower))
    image = np.zeros((sidelength, sidelength), dtype=np.float64)
    image[inside] = pixel_values
    return np.ma.masked_array(image, mask=~inside)


def orientation_distribution_image(
    rotation_matrices: ArrayLike,
    resolution: int,
    symmetry: str | None = None,
    sidelength: int = 1024,
    fold_antipodal: bool = True,
) -> np.ma.MaskedArray:
    """Density of viewing directions relative to uniform, as a hemisphere image.

    Viewing directions (:func:`viewing_directions`), symmetry-expanded if
    ``symmetry`` is given (:func:`expand_symmetry`), are binned on the H3 grid
    (:func:`bin_directions`), converted to density relative to uniform
    (:func:`counts_to_density`) and rendered (:func:`hemisphere_image`).

    Parameters
    ----------
    rotation_matrices : ArrayLike
        ``(..., 3, 3)`` zyx pose matrices.
    resolution : int
        H3 resolution, 0 (coarsest) to 5.
    symmetry : str | None
        Point group to expand the poses by, e.g. ``"C2"``.
    sidelength : int
        Image side length in pixels.
    fold_antipodal : bool
        See :func:`hemisphere_image`.

    Returns
    -------
    np.ma.MaskedArray
        ``(sidelength, sidelength)`` image, masked outside the disc.
    """
    if symmetry is not None:
        rotation_matrices = expand_symmetry(rotation_matrices, symmetry)
    directions = viewing_directions(rotation_matrices)
    cells, counts = bin_directions(directions, resolution)
    density = counts_to_density(cells, counts)
    return hemisphere_image(
        cells,
        density,
        resolution=resolution,
        sidelength=sidelength,
        fold_antipodal=fold_antipodal,
    )
