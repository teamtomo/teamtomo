"""Draw particles over the images of a tilt series."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("teamtomo-render-tilt-series")
except PackageNotFoundError:
    __version__ = "uninstalled"

from .align import align_tilt_images
from .render import render_tilt_images, render_tilt_series

__all__ = ["align_tilt_images", "render_tilt_images", "render_tilt_series"]
