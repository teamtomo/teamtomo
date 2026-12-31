"""Plot how far fitted points project from where they were tracked."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch_fourier_filter.bandpass import low_pass_filter

from ttviz_tilt_series_alignment._style import (
    THEME,
    add_magnitude_bar,
    colormap,
    set_surface,
    style_tilt_axes,
    styled,
    tilt_edges,
    to_numpy,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import QuadMesh
    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike


def rms_per_tilt(
    residuals_yx: torch.Tensor, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """Root-mean-square length of the residuals in each tilt.

    Parameters
    ----------
    residuals_yx : torch.Tensor
        `(n_points, n_tilts, 2)` residuals; NaN where a point was not observed.
    weights : torch.Tensor | None
        `(n_points, n_tilts)` weights of the fit. Observations with weight 0 are
        left out; the others count equally, as in `TiltAlignResult.rms_residual`.

    Returns
    -------
    rms : torch.Tensor
        `(n_tilts,)`, in the units of the residuals; NaN for a tilt without
        observations.
    """
    squared = (residuals_yx**2).sum(dim=-1)
    if weights is not None:
        squared = torch.where(weights > 0, squared, torch.nan)
    return torch.nanmean(squared, dim=0).sqrt()


@styled
def plot_tilt_residuals(
    residuals_yx: torch.Tensor | ArrayLike,
    tilt_angles: torch.Tensor | ArrayLike,
    weights: torch.Tensor | ArrayLike | None = None,
    max_residual: float = 20.0,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (7.0, 2.4),
) -> tuple[Figure, Axes]:
    """Plot the RMS residual of every tilt as a bar, coloured by its size.

    Tilts that stand out are misaligned or badly tracked.

    Parameters
    ----------
    residuals_yx : torch.Tensor | ArrayLike
        `(n_points, n_tilts, 2)` residuals in Angstroms; NaN where a point was not
        observed, as in `TiltAlignResult.residuals_yx`.
    tilt_angles : torch.Tensor | ArrayLike
        `(n_tilts,)` tilt angles in degrees.
    weights : torch.Tensor | ArrayLike | None
        `(n_points, n_tilts)` weights of the fit. Observations with weight 0 are
        left out. If None, all count.
    max_residual : float
        Residual in Angstroms at the end of the colour scale. The scale does not
        adapt to the data, so that figures can be compared.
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

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    residuals = torch.from_numpy(to_numpy(residuals_yx))
    weight = None if weights is None else torch.from_numpy(to_numpy(weights))
    angles = to_numpy(tilt_angles)
    order = angles.argsort()
    rms = rms_per_tilt(residuals, weight).numpy()[order]
    edges = tilt_edges(angles[order])
    colors = colormap(THEME.magnitude)(np.nan_to_num(rms / max_residual).clip(0, 1))
    widths = np.diff(edges)
    ax.bar(edges[:-1] + widths / 2, rms, width=0.8 * widths, color=colors)
    style_tilt_axes(ax, "Residual", "RMS of each tilt, Å")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(bottom=0)
    return ax.get_figure(root=True), ax  # type: ignore[return-value]


# With more rows than this, cells are too thin for gaps and crosses.
_MAX_SEPARATE_ROWS = 40


def draw_magnitude_map(
    ax: Axes, tilt_angles: np.ndarray, rows: np.ndarray, maximum: float
) -> QuadMesh:
    """Cells of `rows` over tilt angle, the first row at the top."""
    order = tilt_angles.argsort()
    edges = tilt_edges(tilt_angles[order])
    mesh = ax.pcolormesh(
        edges,
        np.arange(len(rows) + 1) - 0.5,
        np.ma.masked_invalid(rows[:, order]),
        cmap=colormap(THEME.magnitude),
        vmin=0,
        vmax=maximum,
        edgecolors=THEME.surface,
        linewidth=1.5 if len(rows) <= _MAX_SEPARATE_ROWS else 0,
    )
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    return mesh


@styled
def plot_point_residuals(
    residuals_yx: torch.Tensor | ArrayLike,
    tilt_angles: torch.Tensor | ArrayLike,
    weights: torch.Tensor | ArrayLike | None = None,
    max_residual: float = 20.0,
    colorbar: bool = True,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (7.0, 4.0),
) -> tuple[Figure, Axes]:
    """Map the residual of every point (row) in every tilt (column).

    A bright column is a badly aligned tilt; a bright row is a badly tracked point,
    or one that moves relative to the others. Rows are sorted by their mean
    residual, the worst at the bottom. Crosses mark observations that the fit
    rejected; with more than 40 points they are not marked. Empty cells are tilts in
    which the point was not observed.

    Parameters
    ----------
    residuals_yx : torch.Tensor | ArrayLike
        `(n_points, n_tilts, 2)` residuals in Angstroms; NaN where a point was not
        observed.
    tilt_angles : torch.Tensor | ArrayLike
        `(n_tilts,)` tilt angles in degrees.
    weights : torch.Tensor | ArrayLike | None
        `(n_points, n_tilts)` weights of the fit; 0 where it rejected a point.
    max_residual : float
        Residual in Angstroms at the end of the colour scale.
    colorbar : bool
        Draw the colour scale at the right.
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
    from matplotlib.patheffects import withStroke

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    angles = to_numpy(tilt_angles)
    lengths = np.linalg.norm(to_numpy(residuals_yx), axis=-1)
    observed = np.isfinite(lengths)
    counts = observed.sum(axis=1)
    means = np.where(observed, lengths, 0).sum(axis=1) / np.maximum(counts, 1)
    order = means.argsort(kind="stable")
    mesh = draw_magnitude_map(ax, angles, lengths[order], max_residual)

    detail = "worst at the bottom, Å"
    if weights is not None:
        rejected = observed & ~(to_numpy(weights) > 0)
        rows, tilts = np.nonzero(rejected[order])
        if rows.size and len(lengths) > _MAX_SEPARATE_ROWS:
            detail += " · includes those rejected by the fit"
        elif rows.size:
            detail += " · crosses were rejected by the fit"
            ax.scatter(
                angles[tilts],
                rows,
                s=14,
                marker="x",
                color=THEME.ink,
                linewidths=1.1,
                path_effects=[withStroke(linewidth=2.4, foreground=THEME.surface)],
            )
    style_tilt_axes(ax, "Each point", detail)
    ax.grid(visible=False)
    ax.set_yticks([])
    if colorbar:
        add_magnitude_bar(mesh, [ax])
    return ax.get_figure(root=True), ax  # type: ignore[return-value]


def _round_down(value: float) -> float:
    """The largest 1, 2 or 5 times a power of ten that is not above `value`."""
    decade = 10.0 ** np.floor(np.log10(value))
    return float(max(m for m in (1, 2, 5) if m * decade <= value * (1 + 1e-9)) * decade)


def residual_scale_for(lengths: np.ndarray, field_of_view: float) -> float:
    """A round factor that draws a typical residual at 4% of the field of view."""
    lengths = lengths[np.isfinite(lengths)]
    typical = float(np.median(lengths)) if lengths.size else 0.0
    if typical == 0:
        return 1.0
    return max(1.0, _round_down(0.04 * field_of_view / typical))


def _format_length(angstroms: float) -> str:
    return f"{angstroms / 10:g} nm" if angstroms >= 100 else f"{angstroms:g} Å"


def _draw_scale_bars(
    ax: Axes, field_of_view: float, residual_scale: float | None
) -> None:
    """Below an image, a bar of a round length and one of a round residual."""
    length = _round_down(0.2 * field_of_view)
    bars = [(0.0, length / field_of_view, THEME.ink, _format_length(length))]
    if residual_scale is not None:
        residual = _round_down(0.2 * field_of_view / residual_scale)
        width = residual * residual_scale / field_of_view
        label = f"{_format_length(residual)} residual"
        bars.append((0.5, width, THEME.highlight, label))
    for start, width, color, label in bars:
        ax.plot(
            [start, start + width],
            [-0.055, -0.055],
            transform=ax.transAxes,
            color=color,
            linewidth=2.5,
            solid_capstyle="butt",
            clip_on=False,
        )
        ax.annotate(
            label,
            xy=(start + width, -0.055),
            xycoords="axes fraction",
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            color=THEME.secondary,
            annotation_clip=False,
        )


def _lowpass(image: np.ndarray, pixel_spacing: float, resolution: float) -> np.ndarray:
    """Low-pass filter an image, leaving NaN where it was."""
    cutoff = pixel_spacing / resolution  # cycles per pixel
    if cutoff >= 0.5:
        return image
    missing = ~np.isfinite(image)
    filled = (
        np.where(missing, image[~missing].mean(), image) if missing.any() else image
    )
    # mirrored edges, because the DFT joins opposite ones
    pads = [min(math.ceil(2 / cutoff), n - 1) for n in image.shape]
    padded = torch.from_numpy(np.pad(filled, [(p, p) for p in pads], mode="reflect"))
    shape = (padded.shape[0], padded.shape[1])
    mask = low_pass_filter(cutoff, cutoff / 2, shape, rfft=True, fftshift=False)
    filtered = torch.fft.irfft2(torch.fft.rfft2(padded) * mask, s=shape).numpy()
    h, w = image.shape
    cropped = filtered[pads[0] : pads[0] + h, pads[1] : pads[1] + w]
    return np.where(missing, np.nan, cropped)


def draw_image(
    ax: Axes,
    image: torch.Tensor | ArrayLike,
    pixel_spacing: float,
    lowpass_angstroms: float | None,
    opacity: float = 1.0,
) -> float:
    """Draw a tilt image in Angstroms from its centre; returns its width."""
    pixels = to_numpy(image)
    if lowpass_angstroms is not None:
        pixels = _lowpass(pixels, pixel_spacing, lowpass_angstroms)
    h, w = pixels.shape
    left, top = (-0.5 - w // 2) * pixel_spacing, (-0.5 - h // 2) * pixel_spacing
    right, bottom = left + w * pixel_spacing, top + h * pixel_spacing
    low, high = np.nanpercentile(pixels, [0.5, 99.5])
    ax.imshow(
        pixels,
        cmap="gray",
        vmin=low,
        vmax=high,
        alpha=opacity,
        extent=(left, right, bottom, top),
        interpolation="antialiased",
    )
    ax.autoscale(False)
    ax.set_axis_off()
    set_surface(ax)
    return w * pixel_spacing


@styled
def plot_tracked_points(
    image: torch.Tensor | ArrayLike,
    points_yx: torch.Tensor | ArrayLike,
    pixel_spacing: float,
    residuals_yx: torch.Tensor | ArrayLike | None = None,
    weights: torch.Tensor | ArrayLike | None = None,
    residual_scale: float | None = None,
    scale_bars: bool = True,
    lowpass_angstroms: float | None = 50.0,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (5.0, 5.0),
) -> tuple[Figure, Axes]:
    """Draw the tracked points of one tilt over its image.

    With residuals, a line runs from the ring around each tracked point towards the
    projection of its fitted 3D point, `residual_scale` times as long as the residual.
    Lines that all point the same way are a shift of the tilt; lines that turn around
    a centre are a rotation; one long line is a badly tracked point.

    Bars below the image give the scale of the image and of the residuals. Positions on
    the axes are in Angstroms from pixel `size // 2`, the detector centre of
    `TiltSeries.project_points`, with row 0 at the top.

    Parameters
    ----------
    image : torch.Tensor | ArrayLike
        `(h, w)` tilt image.
    points_yx : torch.Tensor | ArrayLike
        `(n_points, 2)` tracked positions in Angstroms from the detector centre;
        NaN where a point was not tracked.
    pixel_spacing : float
        Pixel spacing of the image in Angstroms.
    residuals_yx : torch.Tensor | ArrayLike | None
        `(n_points, 2)` projected minus tracked positions in Angstroms.
    weights : torch.Tensor | ArrayLike | None
        `(n_points,)` weights of the fit; points with weight 0 are drawn as
        rejected.
    residual_scale : float | None
        Length of the lines relative to the residuals. If None, a round number
        that makes them visible.
    scale_bars : bool
        Draw the scale of the image and of the residuals below the image.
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
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.patches import Circle
    from matplotlib.patheffects import withStroke

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    points = to_numpy(points_yx)
    field_of_view = draw_image(ax, image, pixel_spacing, lowpass_angstroms)

    tracked = np.isfinite(points).all(axis=-1)
    used = tracked if weights is None else tracked & (to_numpy(weights) > 0)
    radius = 0.02 * field_of_view  # leaves the point itself in view
    styles = [(used, THEME.data, "white"), (tracked & ~used, "white", "black")]
    if residuals_yx is None:
        residual_scale = None
    else:
        residuals = to_numpy(residuals_yx)
        if residual_scale is None:
            residual_scale = residual_scale_for(
                np.linalg.norm(residuals[used], axis=-1), field_of_view
            )
        lengths = np.linalg.norm(residuals, axis=-1, keepdims=True)
        directions = residuals / np.where(lengths > 0, lengths, 1)
        starts = points + radius * directions
        segments = np.stack([starts, starts + residual_scale * residuals], axis=1)
        for shown, color, halo in styles:
            ax.add_collection(
                LineCollection(
                    list(segments[shown][..., ::-1]),
                    colors=THEME.highlight if color == THEME.data else color,
                    linewidths=2.2,
                    path_effects=[withStroke(linewidth=3.2, foreground=halo)],
                )
            )
    for shown, color, halo in styles:
        ax.add_collection(
            PatchCollection(
                [Circle((x, y), radius) for y, x in points[shown]],
                facecolors="none",
                edgecolors=color,
                linewidths=1.6,
                path_effects=[withStroke(linewidth=2.8, foreground=halo)],
                zorder=3,
            )
        )
    if scale_bars:
        _draw_scale_bars(ax, field_of_view, residual_scale)
    return ax.get_figure(root=True), ax  # type: ignore[return-value]
