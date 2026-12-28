"""A trained denoising network together with what is needed to apply it."""

import os
from dataclasses import dataclass
from typing import ClassVar, Self

import torch

from torch_noise2noise_denoising.config import Noise2NoiseConfig
from torch_noise2noise_denoising.unet import UNet, _move_unet


@dataclass
class Noise2NoiseModel:
    """A trained Noise2Noise network.

    Attributes
    ----------
    network : UNet
        The trained network.
    config : Noise2NoiseConfig
        The configuration the network was trained with.
    mean : float
        Mean of the training data, subtracted before the network.
    std : float
        Standard deviation of the training data, divided out before the network.
    config_class : type[Noise2NoiseConfig]
        Class of `config`, for loading it. Subclasses with their own options set it.
    """

    config_class: ClassVar[type[Noise2NoiseConfig]] = Noise2NoiseConfig

    network: UNet
    config: Noise2NoiseConfig
    mean: float
    std: float

    @property
    def ndim(self) -> int:
        """Number of spatial dimensions the network works in."""
        return self.network.ndim

    @property
    def device(self) -> torch.device:
        """Device the network is on."""
        return next(self.network.parameters()).device

    def save(self, path: str | os.PathLike) -> None:
        """Save the network weights, configuration and normalization to a file.

        Parameters
        ----------
        path : str | os.PathLike
            File to write.
        """
        torch.save(
            {
                "model_class": type(self).__name__,
                "ndim": self.ndim,
                "config": self.config.model_dump(mode="json"),
                "mean": self.mean,
                "std": self.std,
                "state_dict": self.network.state_dict(),
            },
            path,
        )

    @classmethod
    def load(
        cls, path: str | os.PathLike, device: torch.device | str | None = None
    ) -> Self:
        """Load a model saved with `save`.

        Parameters
        ----------
        path : str | os.PathLike
            File to read.
        device : torch.device | str | None
            Device to put the network on. Defaults to the CPU.

        Returns
        -------
        model : Self
            The loaded model, with the network in evaluation mode.
        """
        device = torch.device(device) if device is not None else torch.device("cpu")
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint["model_class"] != cls.__name__:
            raise ValueError(
                f"{path} holds a {checkpoint['model_class']}, not a {cls.__name__}."
            )
        config = cls.config_class(**checkpoint["config"])
        network = UNet(
            ndim=checkpoint["ndim"],
            depth=config.depth,
            base_channels=config.base_channels,
            residual=config.residual,
        )
        network.load_state_dict(checkpoint["state_dict"])
        _move_unet(network, device).eval()
        return cls(
            network=network,
            config=config,
            mean=checkpoint["mean"],
            std=checkpoint["std"],
        )
