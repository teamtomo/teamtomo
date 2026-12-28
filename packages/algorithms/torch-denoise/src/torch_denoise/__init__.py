"""Denoising and missing wedge filling for cryo-EM and cryo-ET in PyTorch."""

from importlib.metadata import PackageNotFoundError, version

from torch_denoise.config import MissingWedgeConfig, Noise2NoiseConfig, TomogramCTF
from torch_denoise.denoise import (
    denoise_image_2d,
    denoise_volume_3d,
    fill_missing_wedge_3d,
)
from torch_denoise.model import Noise2NoiseModel
from torch_denoise.train import (
    train_missing_wedge_3d,
    train_noise2noise_2d,
    train_noise2noise_3d,
)
from torch_denoise.unet import UNet

try:
    __version__ = version("torch-denoise")
except PackageNotFoundError:
    __version__ = "uninstalled"

__all__ = [
    "MissingWedgeConfig",
    "Noise2NoiseConfig",
    "Noise2NoiseModel",
    "TomogramCTF",
    "UNet",
    "denoise_image_2d",
    "denoise_volume_3d",
    "fill_missing_wedge_3d",
    "train_missing_wedge_3d",
    "train_noise2noise_2d",
    "train_noise2noise_3d",
]
