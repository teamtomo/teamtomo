"""A trained denoising network together with what is needed to apply it."""

import os
from dataclasses import dataclass

import torch

from torch_denoise.config import MissingWedgeConfig, Noise2NoiseConfig
from torch_denoise.unet import UNet, _move_unet


@dataclass
class Noise2NoiseModel:
    """A trained Noise2Noise network, which may also fill the missing wedge.

    Attributes
    ----------
    network : UNet
        The trained network.
    config : Noise2NoiseConfig
        The configuration the network was trained with: a `MissingWedgeConfig` if it
        was trained to fill the missing wedge.
    mean : float
        Mean of the training data, subtracted before the network.
    std : float
        Standard deviation of the training data, divided out before the network.
    corrects_ctf : bool
        Whether the network was trained to correct the CTF.
    """

    network: UNet
    config: Noise2NoiseConfig
    mean: float
    std: float
    corrects_ctf: bool = False

    @property
    def ndim(self) -> int:
        """Number of spatial dimensions the network works in."""
        return self.network.ndim

    @property
    def fills_missing_wedge(self) -> bool:
        """Whether the network was trained to fill the missing wedge."""
        return isinstance(self.config, MissingWedgeConfig)

    def save(self, path: str | os.PathLike) -> None:
        """Save the network weights, configuration and normalization to a file.

        Parameters
        ----------
        path : str | os.PathLike
            File to write.
        """
        torch.save(
            {
                "ndim": self.ndim,
                "fills_missing_wedge": self.fills_missing_wedge,
                "config": self.config.model_dump(mode="json"),
                "mean": self.mean,
                "std": self.std,
                "corrects_ctf": self.corrects_ctf,
                "state_dict": self.network.state_dict(),
            },
            path,
        )

    @classmethod
    def load(
        cls, path: str | os.PathLike, device: torch.device | str | None = None
    ) -> "Noise2NoiseModel":
        """Load a model saved with `Noise2NoiseModel.save`.

        Parameters
        ----------
        path : str | os.PathLike
            File to read.
        device : torch.device | str | None
            Device to put the network on. Defaults to the CPU.

        Returns
        -------
        model : Noise2NoiseModel
            The loaded model, with the network in evaluation mode.
        """
        device = torch.device(device) if device is not None else torch.device("cpu")
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        config_class = (
            MissingWedgeConfig
            if checkpoint["fills_missing_wedge"]
            else Noise2NoiseConfig
        )
        config = config_class(**checkpoint["config"])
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
            corrects_ctf=checkpoint["corrects_ctf"],
        )
