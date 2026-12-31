"""Plot tilt-series alignments: tracks, residuals and per-tilt parameters."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ttviz-tilt-series-alignment")
except PackageNotFoundError:
    __version__ = "uninstalled"

from ttviz_tilt_series_alignment._comparison import (
    plot_alignment_comparison,
    residuals_on_tracks,
)
from ttviz_tilt_series_alignment._parameters import (
    alignment_shifts,
    plot_alignment_shifts,
)
from ttviz_tilt_series_alignment._paths import plot_point_paths
from ttviz_tilt_series_alignment._residuals import (
    plot_point_residuals,
    plot_tilt_residuals,
    plot_tracked_points,
    rms_per_tilt,
)
from ttviz_tilt_series_alignment._summary import plot_alignment

__all__ = [
    "__version__",
    "alignment_shifts",
    "plot_alignment",
    "plot_alignment_comparison",
    "plot_alignment_shifts",
    "plot_point_paths",
    "plot_point_residuals",
    "plot_tilt_residuals",
    "plot_tracked_points",
    "residuals_on_tracks",
    "rms_per_tilt",
]
