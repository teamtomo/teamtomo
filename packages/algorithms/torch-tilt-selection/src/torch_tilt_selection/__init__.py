"""Find bad images in cryo-ET tilt series.

A network compares each tilt image with a reference image of the same tilt
series and scores it from 0 (exclude) to 1 (keep).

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

from torch_tilt_selection._select import score_tilts, select_tilts

__all__ = ["score_tilts", "select_tilts"]
