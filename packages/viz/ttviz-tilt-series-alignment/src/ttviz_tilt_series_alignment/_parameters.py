"""Plot the per-tilt shifts of one or more alignments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch_cryo_image_models import TiltSeries
from torch_tsa_fit_to_tracks import affine_projection

from ttviz_tilt_series_alignment._style import (
    THEME,
    style_tilt_axes,
    styled,
    to_numpy,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def alignment_shifts(
    tilt_series: TiltSeries, reference: TiltSeries | None = None
) -> torch.Tensor:
    """Per-tilt shifts along and across the tilt axis.

    The shift of a tilt is where the centre of the tomogram lands on the
    detector, relative to the detector centre.

    Moving the whole tomogram changes the shift of every tilt without making the
    alignment better or worse. With a `reference`, the shifts are therefore the
    difference from the reference after removing the 3D translation of the
    tomogram that explains most of it (least squares). What is left is a real
    disagreement between the two alignments. That includes a constant shift across the
    tilt axis: it moves the axis, which no translation of the tomogram can undo.
    A difference in the rotations is not
    removed, and shows only through its effect on the shifts.

    Parameters
    ----------
    tilt_series : TiltSeries
        The alignment.
    reference : TiltSeries | None
        An alignment of the same tilts, in the same order, to compare with. The
        directions along and across the axis are then those of the reference.

    Returns
    -------
    shifts : torch.Tensor
        `(n_tilts, 2)` shifts along and across the tilt axis, in Angstroms.
    """
    frame = tilt_series if reference is None else reference
    _, shifts = affine_projection(tilt_series)
    shifts = shifts.detach().cpu().double()
    if reference is not None:
        if len(reference.tilt_angles) != len(tilt_series.tilt_angles):
            raise ValueError(
                f"the alignment has {len(tilt_series.tilt_angles)} tilts but the "
                f"reference has {len(reference.tilt_angles)}"
            )
        matrices, reference_shifts = affine_projection(reference)
        matrices = matrices.detach().cpu().double()
        shifts = shifts - reference_shifts.detach().cpu().double()
        translation = torch.linalg.lstsq(
            matrices.reshape(-1, 3), shifts.reshape(-1, 1), driver="gelsd"
        ).solution[:, 0]
        shifts = shifts - matrices @ translation

    scope_to_detector = frame.scope2detector.detach().cpu().double()[:, 1:3, 1:3]
    axes = scope_to_detector / torch.linalg.norm(scope_to_detector, dim=1, keepdim=True)
    return torch.einsum("tdi,td->ti", axes, shifts)


@styled
def plot_alignment_shifts(
    tilt_series: TiltSeries | Mapping[str, TiltSeries],
    reference: TiltSeries | None = None,
    axes: Sequence[Axes] | None = None,
    figsize: tuple[float, float] = (8.5, 5.0),
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Plot the per-tilt shifts of one or more alignments.

    The upper axes show the shifts across the tilt axis and the lower axes those
    along it. See `alignment_shifts` for what is drawn
    with a `reference`; the legend then gives the RMS length of each difference.

    Parameters
    ----------
    tilt_series : TiltSeries | Mapping[str, TiltSeries]
        One alignment, or several by name, at most six.
    reference : TiltSeries | None
        Plot the difference from this alignment of the same tilts, without the
        part that a translation of the tomogram explains.
    axes : Sequence[Axes] | None
        Two axes to draw into: across, then along. If None, a new figure is made.
    figsize : tuple[float, float]
        Size of the new figure in inches, when `axes` is None.

    Returns
    -------
    fig, axes : tuple[Figure, tuple[Axes, Axes]]
        The figure and the two axes: across, then along.
    """
    from matplotlib import pyplot as plt

    named = {"": tilt_series} if isinstance(tilt_series, TiltSeries) else tilt_series
    if len(named) > len(THEME.series):
        raise ValueError(
            f"at most {len(THEME.series)} alignments can be told apart in one plot, "
            f"got {len(named)}"
        )
    if axes is None:
        _, axes = plt.subplots(
            2, 1, figsize=figsize, sharex=True, layout="constrained", squeeze=True
        )
    across_ax, along_ax = axes

    for ax in (across_ax, along_ax):
        if reference is not None:
            ax.axhline(0, color=THEME.secondary, linewidth=1, zorder=1)
    for color, (name, series) in zip(THEME.series, named.items(), strict=False):
        angles = to_numpy(series.tilt_angles)
        order = angles.argsort()
        shifts = to_numpy(alignment_shifts(series, reference))
        label = name
        if reference is not None:
            rms = float((shifts**2).sum(axis=1).mean() ** 0.5)
            label = f"{name}  {rms:.1f} Å".strip()
        for ax, values in ((across_ax, shifts[:, 1]), (along_ax, shifts[:, 0])):
            ax.plot(angles[order], values[order], color=color, linewidth=2, label=label)

    quantity = "Shift" if reference is None else "Difference"
    style_tilt_axes(across_ax, f"{quantity} across the tilt axis")
    style_tilt_axes(along_ax, f"{quantity} along the tilt axis")
    if across_ax.get_shared_x_axes().joined(across_ax, along_ax):
        across_ax.set_xlabel("")
    fig = across_ax.get_figure(root=True)
    if len(named) > 1:
        across_ax.legend(
            title=None if reference is None else "RMS difference",
            alignment="left",
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            borderaxespad=0,
            borderpad=0,
        )
    return fig, (across_ax, along_ax)  # type: ignore[return-value]
