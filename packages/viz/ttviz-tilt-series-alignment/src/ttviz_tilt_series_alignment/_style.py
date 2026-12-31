"""The look of the plots, as described in notes/viz-style.md."""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.colorbar import Colorbar
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import SubFigure
    from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Theme:
    """Colours by role.

    Neighbours in `series` stay distinguishable with colour-vision deficiency.
    """

    surface: str
    ink: str
    secondary: str
    hairline: str
    series: tuple[str, ...]
    magnitude: tuple[str, ...]  # from good to bad
    tilt: tuple[str, ...]  # from the most negative to the most positive tilt angle

    @property
    def data(self) -> str:
        """The colour of the data."""
        return self.series[0]

    @property
    def highlight(self) -> str:
        """The colour of what to look at."""
        return self.series[1]


THEME = Theme(
    surface="#0d1420",
    ink="#eaf0f8",
    secondary="#8fa0b5",
    hairline="#223044",
    series=("#1fa3cf", "#ee5f45", "#9179ea", "#c4920f", "#e069b4", "#3fae6a"),
    magnitude=("#1c3049", "#23527c", "#1fa3cf", "#f3d27a", "#ee5f45"),
    tilt=("#35c6f4", "#6f8fe8", "#e9e4ee", "#f0915e", "#ff4f5e"),
)

_TITLE_PAD = 8  # points
_FONTS = ("Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans")


def _font_family() -> list[str]:
    """The preferred fonts that are installed; matplotlib warns about the others."""
    from matplotlib import font_manager

    installed = set(font_manager.get_font_names())
    return [name for name in _FONTS if name in installed] + ["DejaVu Sans"]


def _rc_params() -> dict[str, Any]:
    return {
        "figure.facecolor": THEME.surface,
        "axes.facecolor": THEME.surface,
        "font.family": _font_family(),
        "font.size": 9.5,
        "text.color": THEME.ink,
        "axes.edgecolor": THEME.secondary,
        "axes.labelcolor": THEME.secondary,
        "axes.titlecolor": THEME.ink,
        "axes.titlelocation": "left",
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlepad": _TITLE_PAD,
        "axes.unicode_minus": True,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.labelcolor": THEME.secondary,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.4,
    }


def styled[**P, R](plot: Callable[P, R]) -> Callable[P, R]:
    """Run a plotting function in this style, leaving the global one untouched."""

    @wraps(plot)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        from matplotlib import pyplot as plt

        with plt.rc_context(_rc_params()):
            return plot(*args, **kwargs)

    return wrapper


def to_numpy(data: torch.Tensor | ArrayLike) -> np.ndarray:
    """A float array on the CPU, without gradients."""
    return torch.as_tensor(data).detach().cpu().double().numpy()


def format_angle(angle: float) -> str:
    """An angle in degrees with at most one decimal and a real minus sign."""
    text = f"{angle:.1f}".removesuffix(".0")
    return ("0" if text == "-0" else text).replace("-", "\N{MINUS SIGN}") + "°"


def colormap(colors: tuple[str, ...]) -> LinearSegmentedColormap:
    """A colormap through evenly spaced colours."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("ttviz", list(colors))


def style_colorbar(bar: Colorbar) -> None:
    """No outline or tick marks, and quiet labels."""
    bar.outline.set_visible(False)  # type: ignore[operator]
    bar.ax.tick_params(
        length=0, labelcolor=THEME.secondary, labelfontfamily=_font_family()
    )


def add_magnitude_bar(
    mappable: ScalarMappable, axes: Sequence[Axes], aspect: float = 24
) -> None:
    """A bar in Angstroms at the right of `axes`."""
    from matplotlib.ticker import MaxNLocator

    fig = axes[0].figure
    bar = fig.colorbar(
        mappable, ax=list(axes), extend="max", shrink=0.8, aspect=aspect, pad=0.015
    )
    bar.locator = MaxNLocator(4, steps=[1, 2, 2.5, 5, 10])
    bar.update_ticks()
    style_colorbar(bar)
    bar.ax.set_title("Å", color=THEME.secondary, fontweight="normal", loc="left")


def tilt_edges(angles: np.ndarray) -> np.ndarray:
    """Borders between sorted tilt angles, halfway between neighbours."""
    if len(angles) == 1:
        return np.array([angles[0] - 0.5, angles[0] + 0.5])
    middles = (angles[1:] + angles[:-1]) / 2
    first, last = 2 * angles[0] - middles[0], 2 * angles[-1] - middles[-1]
    return np.concatenate([[first], middles, [last]])


def set_surface(ax: Axes) -> None:
    """Give an axes and the figure around it the background of the style."""
    ax.set_facecolor(THEME.surface)
    ax.get_figure(root=True).set_facecolor(THEME.surface)  # type: ignore[union-attr]


def add_title(ax: Axes, title: str, detail: str) -> None:
    """A bold title at the left with a quieter detail, such as a unit, after it."""
    heading = ax.set_title(title, loc="left")
    ax.annotate(
        detail,
        xy=(1, 1),
        xycoords=(heading, "axes fraction"),
        xytext=(5, _TITLE_PAD),
        textcoords="offset points",
        color=THEME.secondary,
        annotation_clip=False,
    )


def style_tilt_axes(ax: Axes, title: str, unit: str = "Å") -> None:
    """An axes over tilt angle: horizontal hairlines, no box, a title for the y axis."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

    set_surface(ax)
    add_title(ax, title, unit)
    ax.set_xlabel("tilt angle")
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: format_angle(x)))
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
    ax.grid(axis="y", color=THEME.hairline, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(THEME.hairline)
    ax.tick_params(
        length=0, pad=5, labelcolor=THEME.secondary, labelfontfamily=_font_family()
    )


def draw_header(header: SubFigure, title: str, facts: Sequence[str]) -> None:
    """The title, and below it a few facts in one line."""
    header.text(0.012, 0.86, title, fontsize=17, fontweight="bold", va="top")
    header.text(
        0.012,
        0.0,
        "   ·   ".join(facts),
        fontsize=10.5,
        color=THEME.secondary,
        va="bottom",
    )
