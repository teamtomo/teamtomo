"""Deprecated: use `torch-segment-micrograph` to segment gold fiducials."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-segment-fiducials-2d")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

from torch_segment_fiducials_2d.predict import (
    predict_fiducial_mask,
    predict_fiducial_probabilities,
)

__all__ = [
    "predict_fiducial_mask",
    "predict_fiducial_probabilities",
]
