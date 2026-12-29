"""Refine the alignment of a tilt series on the particles in it."""

from importlib.metadata import PackageNotFoundError, version

from .movement import refine_image_movement, score_image_shifts

try:
    __version__ = version("ttts-reference-based-tilt-series-alignment")
except PackageNotFoundError:
    __version__ = "uninstalled"

__all__ = ["refine_image_movement", "score_image_shifts"]
