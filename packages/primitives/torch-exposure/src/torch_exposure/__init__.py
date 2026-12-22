"""Dose-fractionated exposures: frames, metadata and detector corrections."""

from importlib.metadata import PackageNotFoundError, version

from torch_exposure.detector import (
    apply_gain,
    correct_defects,
    find_hot_pixels,
    find_reference_orientation,
    orient_reference,
    orientation_from_motioncor,
    remove_hot_pixels,
    subtract_dark,
)
from torch_exposure.exposure import Exposure

try:
    __version__ = version("torch-exposure")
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
