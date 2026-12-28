"""Find bad images in cryo-ET tilt series.

There are two ways. `check_tilts` compares measurements of each image, such as its
intensity, position, signal and CTF, with what the acquisition geometry and the rest
of the data predict, and says what is wrong with it. `select_tilts` uses a network,
which compares each image with a reference image of the same tilt series and scores it
from 0 (exclude) to 1 (keep).

The network, its training and its weights are the work of Mart G. F. So-Last:
it is the ``select_tilts`` network of easymode
(https://github.com/mgflast/easymode; So-Last et al. 2026, bioRxiv
10.64898/2026.05.19.726344). This package reimplements it in PyTorch and
fetches the published weights at runtime.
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
from torch_tilt_selection._select import score_tilts, select_tilts

__all__ = [
    "SessionReference",
    "TiltChecks",
    "TiltMeasurements",
    "check_tilts",
    "fit_reference",
    "measure_tilts",
    "score_tilts",
    "select_tilts",
]
