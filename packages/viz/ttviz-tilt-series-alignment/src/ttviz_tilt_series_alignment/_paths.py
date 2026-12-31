"""Plot the paths of points through a tilt series."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch_tsa_fit_to_tracks import affine_projection

from ttviz_tilt_series_alignment._residuals import draw_image
from ttviz_tilt_series_alignment._style import (
    THEME,
    add_title,
    colormap,
    format_angle,
    style_colorbar,
    styled,
    to_numpy,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike
    from torch_tsa_fit_to_tracks import TiltAlignResult


def tracks_of(result: TiltAlignResult) -> torch.Tensor:
    """The `(n_points, n_tilts, 2)` tracked positions behind a fit."""
    with torch.no_grad():
        projected = result.tilt_series.project_points(result.points_zyx)
    return (projected - result.residuals_yx).detach()


@styled
def plot_point_paths(
    result: TiltAlignResult,
    image: torch.Tensor | ArrayLike,
    pixel_spacing: float | None = None,
    colorbar: bool = True,
    lowpass_angstroms: float | None = 50.0,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (5.0, 5.4),
) -> tuple[Figure, Axes]:
    """Draw the path of every tracked point through the tilts, coloured by tilt angle.

    The fitted shift of each tilt is taken out, so points of a well-aligned series
    run in smooth, nearly straight lines perpendicular to the tilt axis. A kink in all
    of them is a badly aligned tilt; a kink in one is a badly tracked point. White
    dots are the positions in the tilt closest to 0, which `image` should show.

    Parameters
    ----------
    result : TiltAlignResult
        Fit of the tilt series to the tracks.
    image : torch.Tensor | ArrayLike
        `(h, w)` image of the tilt closest to 0, drawn dimmed.
    pixel_spacing : float | None
        Pixel spacing of the image in Angstroms. Defaults to that of the tilt series.
    colorbar : bool
        Draw the scale of tilt angles below the image.
    lowpass_angstroms : float | None
        Draw the image low-pass filtered to this resolution, for contrast. It has no
        effect on the residuals. None to draw it as given, such as after a Wiener
        filter.
    ax : Axes | None
        Axes to draw into. If None, a new figure is made.
    figsize : tuple[float, float]
        Size of the new figure in inches, when `ax` is None.

    Returns
    -------
    fig, ax : tuple[Figure, Axes]
        The figure and the axes drawn into.
    """
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    series = result.tilt_series
    angles = to_numpy(series.tilt_angles)
    untilted = int(np.abs(angles).argmin())
    offsets = to_numpy(affine_projection(series)[1])
    paths = to_numpy(tracks_of(result)) - offsets + offsets[untilted]
    draw_image(
        ax,
        image,
        pixel_spacing or series.pixel_spacing,
        lowpass_angstroms,
        opacity=0.45,
    )

    order = angles.argsort()
    segments, colors = [], []
    for path in paths:
        seen = order[np.isfinite(path[order]).all(axis=-1)]
        points = path[seen][:, ::-1]
        segments.extend(np.stack([points[:-1], points[1:]], axis=1))
        colors.extend((angles[seen][:-1] + angles[seen][1:]) / 2)
    limit = max(float(np.abs(angles).max()), 1.0)
    lines = LineCollection(
        segments,
        cmap=colormap(THEME.tilt),
        norm=plt.Normalize(-limit, limit),
        linewidths=2.4,
        capstyle="round",
    )
    lines.set_array(np.asarray(colors))
    ax.add_collection(lines)
    ax.scatter(
        paths[:, untilted, 1],
        paths[:, untilted, 0],
        s=26,
        color="white",
        edgecolors=THEME.surface,
        linewidths=1,
        zorder=5,
    )
    add_title(ax, "Paths", "through the tilts, shifts removed")
    if colorbar:
        bar = ax.figure.colorbar(
            lines, ax=ax, orientation="horizontal", shrink=0.7, aspect=36, pad=0.03
        )
        ticks = [-limit, 0.0, limit]
        bar.set_ticks(ticks, labels=[format_angle(tick) for tick in ticks])
        style_colorbar(bar)
    return ax.get_figure(root=True), ax  # type: ignore[return-value]
