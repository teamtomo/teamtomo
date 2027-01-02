"""Find bad images in cryo-ET tilt series.

`measure_tilts` measures the intensity, position, signal and CTF of each image, and
`check_tilts` compares them with what the acquisition geometry and the rest of the data
predict, and says what is wrong with an image.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-tilt-selection")
except PackageNotFoundError:
    __version__ = "uninstalled"

from torch_tilt_selection._check import (
    SessionReference,
    TiltChecks,
    check_tilts,
    fit_reference,
)
from torch_tilt_selection._measure import TiltMeasurements, measure_tilts

__all__ = [
    "SessionReference",
    "TiltChecks",
    "TiltMeasurements",
    "check_tilts",
    "fit_reference",
    "measure_tilts",
]
