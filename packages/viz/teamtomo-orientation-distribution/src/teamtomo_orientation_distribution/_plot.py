"""Plot the distribution of viewing directions of a set of poses."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch_so3 import point_group_operators
from torch_so3.h3 import hemisphere_density, viewing_direction_density

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from matplotlib.figure import Figure
    from matplotlib.projections.polar import PolarAxes
    from numpy.typing import ArrayLike

__all__ = ["plot_orientation_distribution"]


def _polar_axes(ax: Axes | None, figsize: tuple[float, float]) -> PolarAxes:
    """``ax`` if it is polar, else polar axes in its place, else a new figure's."""
    from matplotlib import pyplot as plt

    if ax is None:
        fig = plt.figure(figsize=figsize, layout="constrained")
        return fig.add_subplot(projection="polar")  # type: ignore[return-value]
    if ax.name == "polar":
        return ax  # type: ignore[return-value]
    fig = ax.get_figure(root=False)
    spec = ax.get_subplotspec()
    if spec is not None:
        polar = fig.add_subplot(spec, projection="polar")  # type: ignore[union-attr]
    else:
        polar = fig.add_axes(ax.get_position(), projection="polar")  # type: ignore[union-attr]
    ax.remove()
    return polar  # type: ignore[return-value]


def plot_orientation_distribution(
    rotation_matrices: torch.Tensor | ArrayLike,
    resolution: int = 2,
    symmetry: str | None = None,
    colormap: str | Colormap = "viridis",
    vmax: float | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (3.0, 3.0),
    colorbar: bool = False,
    fold_antipodal: bool = True,
) -> tuple[Figure, PolarAxes]:
    """Plot the density of viewing directions of a set of poses.

    The density is computed by ``torch_so3.h3`` (``viewing_direction_density``
    then ``hemisphere_density``, with ``torch_so3.point_group_operators`` for
    ``symmetry``); this function only draws it. Each pose's viewing direction
    (with its symmetry mates if ``symmetry`` is given) is binned on the H3
    equal-area hexagonal grid of the sphere and drawn on polar axes over the
    upper hemisphere: the radius is the direction's angle from the volume's z
    axis (0° at the centre: top views; 90° at the rim: side views) and the
    angle its azimuth, counter-clockwise from x towards y.

    Conventions:

    - Poses are zyx rotation matrices ``R`` (acting on zyx column vectors): the
      particle image is a projection along z of the volume rotated by ``R``, as
      in ``torch_fourier_slice.project_3d_to_2d``. The viewing direction is the
      direction in the unrotated volume that is projected along,
      ``R.T @ (1, 0, 0) == R[0, :]`` (zyx).
    - Colour is density relative to a uniform distribution: each cell's share of
      the directions divided by its share of the sphere's area. A uniform set of
      directions is 1 everywhere; 2 means twice the uniform share.
    - With ``fold_antipodal`` (the default), a direction in the lower hemisphere
      is shown at its opposite, since a projection along ``-d`` is the mirror
      image of one along ``d``. Binning is on the whole sphere and each point
      shows the mean density at ``d`` and ``-d``, so uniform stays 1.
    - Pose ``R`` of a symmetric volume is equivalent to ``R @ S`` for each
      point-group operator ``S``; the operators and their frames are those of
      ``torch_so3.point_group_operators``.

    The function never selects a matplotlib backend and never saves; call
    ``fig.savefig`` on the result.

    Parameters
    ----------
    rotation_matrices : torch.Tensor | ArrayLike
        ``(..., 3, 3)`` zyx rotation matrices; all leading axes are pooled.
    resolution : int
        H3 grid resolution, 0 (122 cells, ~20° apart) to 5 (2,016,842 cells,
        ~0.17°): 1 is ~7.5°, 2 ~3°, 3 ~1°, 4 ~0.4°.
    symmetry : str | None
        Point group to expand the poses by, any symbol that
        ``torch_so3.point_group_operators`` accepts: ``Cn``, ``Dn``, ``T``,
        ``O`` or ``I1``-``I4``.
    colormap : str | matplotlib.colors.Colormap
        A matplotlib colormap or the name of one.
    vmax : float | None
        Density at the top of the colour scale; the maximum if None. The bottom
        is 0.
    ax : matplotlib.axes.Axes | None
        Axes to draw into. Polar axes are used as they are; other axes are
        replaced by polar axes in the same place. If None, a new figure is made.
    figsize : tuple[float, float]
        Size of the new figure in inches, when ``ax`` is None.
    colorbar : bool
        Add a colorbar of the density.
    fold_antipodal : bool
        Fold the lower hemisphere onto the upper one (see above). If False, only
        directions in the upper hemisphere are shown.

    Returns
    -------
    fig, ax : tuple[Figure, PolarAxes]
        The figure and the polar axes drawn into.
    """
    if not isinstance(rotation_matrices, torch.Tensor):
        # copy: numpy views such as R[..., ::-1, ::-1] have negative strides
        rotation_matrices = torch.from_numpy(np.array(rotation_matrices, dtype=float))
    operators = None
    if symmetry is not None:
        operators = point_group_operators(
            symmetry, dtype=rotation_matrices.dtype, device=rotation_matrices.device
        )
    cells, cell_density = viewing_direction_density(
        rotation_matrices, resolution=resolution, symmetry_operators=operators
    )
    azimuth_edges, polar_edges, density = hemisphere_density(
        cells, cell_density, resolution=resolution, fold_antipodal=fold_antipodal
    )

    polar_ax = _polar_axes(ax, figsize)
    fig = polar_ax.get_figure(root=True)
    mesh = polar_ax.pcolormesh(
        azimuth_edges.numpy(),
        polar_edges.numpy(),
        density.cpu().numpy(),
        cmap=colormap,
        vmin=0.0,
        vmax=vmax,
        shading="flat",
        rasterized=True,
    )
    polar_ax.set_rmax(90)
    polar_ax.set_rticks([30, 60, 90])
    polar_ax.set_yticklabels(["30°", "60°", "90°"])
    polar_ax.set_rlabel_position(22.5)
    polar_ax.grid(alpha=0.5)
    polar_ax.tick_params(axis="x", which="major", labelsize=9, pad=1)
    polar_ax.tick_params(axis="y", which="major", labelsize=7)
    if colorbar:
        fig.colorbar(  # type: ignore[union-attr]
            mesh, ax=polar_ax, shrink=0.7, label="density (1 = uniform)"
        )
    return fig, polar_ax  # type: ignore[return-value]
