"""One figure to judge the fit of a tilt series to its tracks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ttviz_tilt_series_alignment._paths import plot_point_paths, tracks_of
from ttviz_tilt_series_alignment._residuals import (
    plot_point_residuals,
    plot_tilt_residuals,
    plot_tracked_points,
    residual_scale_for,
    rms_per_tilt,
)
from ttviz_tilt_series_alignment._style import (
    add_magnitude_bar,
    add_title,
    draw_header,
    format_angle,
    styled,
    to_numpy,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.figure import Figure
    from torch_tsa_fit_to_tracks import TiltAlignResult


def _tilts_to_show(tilt_angles: torch.Tensor, rms: torch.Tensor) -> list[int]:
    """The tilt closest to 0 and the two with the largest RMS, by tilt angle."""
    untilted = int(tilt_angles.abs().argmin())
    by_rms = torch.argsort(torch.nan_to_num(rms, nan=-1.0), descending=True).tolist()
    worst = [i for i in by_rms if i != untilted][:2]
    return sorted([untilted, *worst], key=lambda i: float(tilt_angles[i]))


@styled
def plot_alignment(
    result: TiltAlignResult,
    images: torch.Tensor | None = None,
    pixel_spacing: float | None = None,
    tilts: Sequence[int] | None = None,
    max_residual: float = 20.0,
    lowpass_angstroms: float | None = 50.0,
    title: str = "Tilt-series alignment",
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Summarise the fit of a tilt series to its tracks in one figure.

    From top to bottom: the overall residual; some of the images with the tracked
    points and their residuals, all drawn at the same scale; the paths of the points
    through the tilts; and the residuals of every tilt and every point. Without
    `images`, only the residuals are drawn.

    Parameters
    ----------
    result : TiltAlignResult
        Result of `torch_tsa_fit_to_tracks.fit_tilt_series`, or the `alignment` of
        `torch_tsa_fiducial_tracking.track_fiducials`.
    images : torch.Tensor | None
        `(n_tilts, h, w)` tilt images in the order of the tilt series.
    pixel_spacing : float | None
        Pixel spacing of `images` in Angstroms. Defaults to that of the tilt series.
    tilts : Sequence[int] | None
        Indices of the images to show, in this order. Defaults to the tilt closest
        to 0 and the two with the largest RMS residual.
    max_residual : float
        Residual in Angstroms at the end of the colour scale. The scale does not
        adapt to the data, so that figures can be compared.
    lowpass_angstroms : float | None
        Draw the images low-pass filtered to this resolution, for contrast. It has no
        effect on the residuals. None to draw them as given, such as after a Wiener
        filter.
    title : str
        Heading of the figure, such as the name of the tilt series.
    figsize : tuple[float, float] | None
        Size of the figure in inches.

    Returns
    -------
    fig : Figure
        The figure.
    """
    from matplotlib import pyplot as plt

    series = result.tilt_series
    angles = series.tilt_angles.detach().cpu()
    residuals = result.residuals_yx.detach().cpu()
    weights = result.weights.detach().cpu()
    rms = rms_per_tilt(residuals, weights)

    if tilts is None:
        tilts = _tilts_to_show(angles, rms)
    if images is not None and len(images) != len(angles):
        raise ValueError(f"{len(images)} images for {len(angles)} tilts")

    if figsize is None:
        figsize = (10.0, 4.6) if images is None else (12.0, 9.6)
    fig = plt.figure(figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.09, w_pad=0.12)  # type: ignore[union-attr]
    heights = [0.65, figsize[1] - 0.65]
    if images is not None:
        heights = [0.65, (figsize[1] - 0.65) / 2, (figsize[1] - 0.65) / 2]
    header, *image_row, plots = fig.subfigures(len(heights), 1, height_ratios=heights)

    draw_header(header, title, _facts(result, rms))
    if images is not None:
        if pixel_spacing is None:
            pixel_spacing = series.pixel_spacing
        tracked = tracks_of(result).cpu()
        used = to_numpy(residuals.norm(dim=-1))[to_numpy(weights) > 0]
        scale = residual_scale_for(used, images.shape[-1] * pixel_spacing)
        image_axes = image_row[0].subplots(1, len(tilts), squeeze=False)[0]
        for ax, tilt in zip(image_axes, tilts, strict=True):
            plot_tracked_points(
                images[tilt],
                tracked[:, tilt],
                pixel_spacing,
                residuals[:, tilt],
                weights[:, tilt],
                residual_scale=scale,
                scale_bars=ax is image_axes[0],
                lowpass_angstroms=lowpass_angstroms,
                ax=ax,
            )
            add_title(
                ax,
                format_angle(float(angles[tilt])),
                f"{float(rms[tilt]):.1f} Å RMS",
            )
        left, plots = plots.subfigures(1, 2, width_ratios=(1, 2))
        untilted = int(angles.abs().argmin())
        plot_point_paths(
            result,
            images[untilted],
            pixel_spacing,
            lowpass_angstroms=lowpass_angstroms,
            ax=left.subplots(),
        )

    tilt_ax, point_ax = plots.subplots(2, 1, sharex=True, height_ratios=(1, 2.1))
    plot_tilt_residuals(residuals, angles, weights, max_residual, ax=tilt_ax)
    plot_point_residuals(
        residuals, angles, weights, max_residual, colorbar=False, ax=point_ax
    )
    tilt_ax.set_xlabel("")
    add_magnitude_bar(point_ax.collections[0], [tilt_ax, point_ax])
    return fig


def _facts(result: TiltAlignResult, rms: torch.Tensor) -> tuple[str, ...]:
    """The fit in a few numbers."""
    angles = result.tilt_series.tilt_angles.detach().cpu()
    worst = int(torch.nan_to_num(rms, nan=-1.0).argmax())
    n_points = int((result.weights > 0).any(dim=1).sum())
    return (
        f"{result.rms_residual:.1f} Å RMS residual",
        f"{n_points} points",
        f"{len(angles)} tilts from {format_angle(float(angles.min()))} "
        f"to {format_angle(float(angles.max()))}",
        f"worst at {format_angle(float(angles[worst]))} ({float(rms[worst]):.1f} Å)",
    )
