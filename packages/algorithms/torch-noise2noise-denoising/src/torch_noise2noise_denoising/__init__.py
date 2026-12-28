"""Noise2Noise denoising for cryo-EM and cryo-ET in PyTorch."""

from importlib.metadata import PackageNotFoundError, version

from torch_noise2noise_denoising._sampling import PatchPairs
from torch_noise2noise_denoising.config import Noise2NoiseConfig
from torch_noise2noise_denoising.denoise import (
    apply_network,
    denoise_image_2d,
    denoise_volume_3d,
)
from torch_noise2noise_denoising.model import Noise2NoiseModel
from torch_noise2noise_denoising.train import (
    train_network,
    train_noise2noise_2d,
    train_noise2noise_3d,
)
from torch_noise2noise_denoising.unet import UNet

try:
    __version__ = version("torch-noise2noise-denoising")
except PackageNotFoundError:
    __version__ = "uninstalled"

__all__ = [
    "Noise2NoiseConfig",
    "Noise2NoiseModel",
    "PatchPairs",
    "UNet",
    "apply_network",
    "denoise_image_2d",
    "denoise_volume_3d",
    "train_network",
    "train_noise2noise_2d",
    "train_noise2noise_3d",
]
