"""A trained network for filling the missing wedge."""

from dataclasses import dataclass
from typing import ClassVar

from torch_noise2noise_denoising import Noise2NoiseConfig, Noise2NoiseModel

from ttts_noise2noise_and_wedge_filling.config import MissingWedgeConfig


@dataclass
class MissingWedgeModel(Noise2NoiseModel):
    """A network trained to denoise, fill the missing wedge and correct the CTF.

    Save it with `save` and load it with `MissingWedgeModel.load`.

    Attributes
    ----------
    network : UNet
        The trained network.
    config : MissingWedgeConfig
        The configuration the network was trained with.
    mean : float
        Mean of the training data, subtracted before the network.
    std : float
        Standard deviation of the training data, divided out before the network.
    config_class : type[Noise2NoiseConfig]
        Class of `config`, for loading it.
    """

    config_class: ClassVar[type[Noise2NoiseConfig]] = MissingWedgeConfig

    config: MissingWedgeConfig
