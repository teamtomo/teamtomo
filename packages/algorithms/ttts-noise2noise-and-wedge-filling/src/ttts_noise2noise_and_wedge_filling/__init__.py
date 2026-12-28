"""Denoise tomograms, fill their missing wedge and correct their CTF in PyTorch."""

from importlib.metadata import PackageNotFoundError, version

from ttts_noise2noise_and_wedge_filling.config import MissingWedgeConfig, TomogramCTF
from ttts_noise2noise_and_wedge_filling.fill import fill_missing_wedge_3d
from ttts_noise2noise_and_wedge_filling.model import MissingWedgeModel
from ttts_noise2noise_and_wedge_filling.train import train_missing_wedge_3d

try:
    __version__ = version("ttts-noise2noise-and-wedge-filling")
except PackageNotFoundError:
    __version__ = "uninstalled"

__all__ = [
    "MissingWedgeConfig",
    "MissingWedgeModel",
    "TomogramCTF",
    "fill_missing_wedge_3d",
    "train_missing_wedge_3d",
]
