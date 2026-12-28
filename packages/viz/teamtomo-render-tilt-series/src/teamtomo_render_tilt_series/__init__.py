"""Draw a tilt series, its particles and its tomogram in the same frame."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("teamtomo-render-tilt-series")
except PackageNotFoundError:
    __version__ = "uninstalled"

from .align import align_tilt_images
from .render import (
    Particles,
    lay_over,
    render_particles,
    render_tilt_images,
    render_tilt_series,
)
from .tomogram import project_tomogram, smooth_tomogram

__all__ = [
    "Particles",
    "align_tilt_images",
    "lay_over",
    "project_tomogram",
    "render_particles",
    "render_tilt_images",
    "render_tilt_series",
    "smooth_tomogram",
]
