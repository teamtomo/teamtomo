"""Compute the Fourier shell correlation in PyTorch."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torch-fourier-shell-correlation")
except PackageNotFoundError:
    __version__ = "uninstalled"
__author__ = "Alister Burt"
__email__ = "alisterburt@gmail.com"

from .fsc import (
    fourier_correlation,
    fourier_ring_correlation,
    fourier_shell_correlation,
    fsc,
)
from .resolution import fsc_auc, fsc_frequencies, fsc_resolution
from .sums import FSCSums, directional_fsc, fsc_from_sums, fsc_sums

__all__ = [
    "FSCSums",
    "directional_fsc",
    "fourier_correlation",
    "fourier_ring_correlation",
    "fourier_shell_correlation",
    "fsc",
    "fsc_auc",
    "fsc_frequencies",
    "fsc_from_sums",
    "fsc_resolution",
    "fsc_sums",
]
