"""Data models for cryo-EM/ET images, their metadata and preprocessing."""

from importlib.metadata import PackageNotFoundError, version

from torch_cryo_image_models.detector import (
    apply_gain,
    correct_defects,
    find_hot_pixels,
    find_reference_orientation,
    orient_reference,
    orientation_from_motioncor,
    remove_hot_pixels,
    subtract_dark,
)
from torch_cryo_image_models.exposure import Exposure

try:
    __version__ = version("torch-cryo-image-models")
except PackageNotFoundError:
    __version__ = "uninstalled"

__all__ = [
    "Exposure",
    "apply_gain",
    "correct_defects",
    "find_hot_pixels",
    "find_reference_orientation",
    "orient_reference",
    "orientation_from_motioncor",
    "remove_hot_pixels",
    "subtract_dark",
]
