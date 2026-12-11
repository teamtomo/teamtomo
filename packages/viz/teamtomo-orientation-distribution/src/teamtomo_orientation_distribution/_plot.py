"""Plot a hemisphere image with a polar overlay."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from os import PathLike

    import numpy as np
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap as MplColormap
    from matplotlib.figure import Figure
    from matplotlib.projections.polar import PolarAxes

__all__ = ["plot_orientation_distribution"]


def plot_orientation_distribution(
    image: np.ndarray,
    colormap: str | MplColormap = "viridis",
    vmax: float | None = None,
    output_file: str | PathLike[str] | None = None,
    figsize: tuple[float, float] = (3.0, 3.0),
    dpi: int = 512,
    colorbar: bool = False,
) -> tuple[Figure, Axes, PolarAxes]:
    """Show a hemisphere image under polar axes.

    The polar axes' angle is the azimuth of the viewing direction (from the
    volume's x axis towards y) and their radius its angle from the z axis.

    Never selects a matplotlib backend; pick one (e.g. ``matplotlib.use("Agg")``)
    before calling this when there is no display.

    Parameters
    ----------
    image : np.ndarray
        ``(n, n)`` image from :func:`hemisphere_image`, indexed ``[y, x]``. Masked
        pixels are drawn white.
    colormap : str | matplotlib.colors.Colormap
        Any name in the ``cmap`` catalog
        (https://cmap-docs.readthedocs.io/en/stable/catalog/), which includes the
        matplotlib names, or a matplotlib colormap.
    vmax : float | None
        Upper end of the colour scale; the image maximum if None. The lower end
        is 0.
    output_file : str | PathLike[str] | None
        If given, the figure is saved there.
    figsize : tuple[float, float]
        Figure size in inches.
    dpi : int
        Resolution of the saved figure.
    colorbar : bool
        Add a colorbar.

    Returns
    -------
    fig, image_ax, polar_ax : tuple[Figure, Axes, PolarAxes]
        The figure, the axes holding the image and the polar axes drawn over it.
    """
    from cmap import Colormap
    from matplotlib import pyplot as plt
    from matplotlib.patches import Circle

    if isinstance(colormap, str):
        mpl_colormap = Colormap(colormap).to_mpl()
    else:
        mpl_colormap = colormap.copy()
    mpl_colormap.set_bad(color="white")

    fig, image_ax = plt.subplots(figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)  # type: ignore[call-arg, union-attr]
    # image coordinates in degrees from the z axis: 90° at the rim, like polar_ax
    mappable = image_ax.imshow(
        image,
        cmap=mpl_colormap,
        interpolation="spline36",
        origin="lower",
        extent=(-90.0, 90.0, -90.0, 90.0),
        vmin=0,
        vmax=vmax,
    )
    mappable.set_clip_path(Circle((0.0, 0.0), 90.0, transform=image_ax.transData))
    image_ax.set(xlim=(-90, 90), ylim=(-90, 90), xticks=[], yticks=[])
    image_ax.set_aspect("equal")
    for spine in image_ax.spines.values():
        spine.set_visible(False)

    polar_ax: PolarAxes = fig.add_subplot(111, projection="polar")  # type: ignore[assignment]
    polar_ax.set_zorder(1)
    polar_ax.set_rmax(90)
    polar_ax.set_rticks([30, 60, 90])
    polar_ax.set_yticklabels(["30°", "60°", "90°"])
    polar_ax.set_rlabel_position(22.5)
    polar_ax.grid(alpha=0.5)
    polar_ax.tick_params(axis="x", which="major", labelsize=9, pad=1)
    polar_ax.tick_params(axis="y", which="major", labelsize=7)
    polar_ax.patch.set_alpha(0)

    if colorbar:
        fig.colorbar(mappable, ax=[image_ax, polar_ax], shrink=0.7)
    if output_file is not None:
        fig.savefig(output_file, dpi=dpi)
    return fig, image_ax, polar_ax
