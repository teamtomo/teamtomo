"""Compare alignments of one tilt series, whatever method they come from."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch_tsa_fit_to_tracks import triangulate_points

from ttviz_tilt_series_alignment._parameters import plot_alignment_shifts
from ttviz_tilt_series_alignment._paths import tracks_of
from ttviz_tilt_series_alignment._residuals import draw_magnitude_map, rms_per_tilt
from ttviz_tilt_series_alignment._style import (
    THEME,
    add_magnitude_bar,
    draw_header,
    style_tilt_axes,
    styled,
    to_numpy,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from matplotlib.figure import Figure
    from torch_cryo_image_models import TiltSeries
    from torch_tsa_fit_to_tracks import TiltAlignResult


def residuals_on_tracks(
    tilt_series: TiltSeries,
    tracks_yx: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score an alignment by tracks it need not have been fitted to.

    The 3D position of every point is fitted with the alignment held fixed; what is
    left is the error of the alignment, plus that of the tracks. `local_shifts` and
    `local_shifts_2d` of the alignment count in the residuals.

    Parameters
    ----------
    tilt_series : TiltSeries
        The alignment.
    tracks_yx : torch.Tensor
        `(n_points, n_tilts, 2)` tracked positions in Angstroms from the detector
        centre; NaN where a point was not observed.
    weights : torch.Tensor | None
        `(n_points, n_tilts)`; observations with weight 0 are not used.

    Returns
    -------
    residuals_yx : torch.Tensor
        `(n_points, n_tilts, 2)` projected minus tracked positions in Angstroms;
        NaN for observations that were not used.
    """
    tracks = tracks_yx.to(tilt_series.device)
    used = torch.isfinite(tracks).all(dim=-1)
    if weights is not None:
        used &= weights.to(tracks.device) > 0
    with torch.no_grad():
        points = triangulate_points(tilt_series, tracks, used)
        residuals = tilt_series.project_points(points) - tracks
    return torch.where(used[..., None], residuals, torch.nan)


@styled
def plot_alignment_comparison(
    tilt_series: Mapping[str, TiltSeries],
    tracks: TiltAlignResult,
    tracks_name: str = "fiducials",
    max_error: float = 40.0,
    title: str = "Alignments compared",
    figsize: tuple[float, float] = (10.0, 7.6),
) -> Figure:
    """Compare alignments with each other and with a fit to tracked points.

    The upper plots show how the shifts differ from those of the fit, as in
    `plot_alignment_shifts`. The map below shows the error of every alignment on
    the tracks, tilt by tilt, as in `residuals_on_tracks`. The fit itself is
    the first row. It has an advantage there: it was fitted to these tracks.

    Parameters
    ----------
    tilt_series : Mapping[str, TiltSeries]
        The alignments by name, with the same tilts in the same order.
    tracks : TiltAlignResult
        Fit to the tracks to compare with, such as the `alignment` of
        `torch_tsa_fiducial_tracking.track_fiducials`.
    tracks_name : str
        What to call the fit.
    max_error : float
        Error in Angstroms at the end of the colour scale.
    title : str
        Heading of the figure.
    figsize : tuple[float, float]
        Size of the figure in inches.

    Returns
    -------
    fig : Figure
        The figure.
    """
    from matplotlib import pyplot as plt

    if tracks_name in tilt_series:
        raise ValueError(f"{tracks_name!r} names both the tracks and an alignment")
    positions = tracks_of(tracks)
    rows, labels = [], []
    for name, series in {tracks_name: tracks.tilt_series, **tilt_series}.items():
        residuals = residuals_on_tracks(series, positions, tracks.weights)
        rows.append(to_numpy(rms_per_tilt(residuals)))
        rms = float(torch.nanmean(residuals.square().sum(dim=-1)).sqrt())
        labels.append(f"{name}  {rms:.1f} Å")

    fig = plt.figure(figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.09, w_pad=0.12)  # type: ignore[union-attr]
    map_height = 0.8 + 0.34 * len(rows)
    header, shifts, errors = fig.subfigures(
        3, 1, height_ratios=(0.65, figsize[1] - 0.65 - map_height, map_height)
    )
    n_points = int((tracks.weights > 0).any(dim=1).sum())
    draw_header(
        header, title, (f"compared with {tracks_name}", f"{n_points} tracked points")
    )
    axes = shifts.subplots(2, 1, sharex=True)
    plot_alignment_shifts(tilt_series, tracks.tilt_series, axes=axes)

    ax = errors.subplots()
    angles = to_numpy(tracks.tilt_series.tilt_angles)
    mesh = draw_magnitude_map(ax, angles, np.stack(rows), max_error)
    style_tilt_axes(ax, f"Error on the {tracks_name}", "RMS of each tilt, Å")
    ax.grid(visible=False)
    ax.set_yticks(range(len(labels)), labels, color=THEME.secondary)
    add_magnitude_bar(mesh, [ax], aspect=8)
    return fig
