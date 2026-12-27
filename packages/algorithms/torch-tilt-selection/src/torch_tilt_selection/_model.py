"""The easymode tilt selection network, its weights and how they are fetched.

A PyTorch port of ``easymode/tiltfilter/model.py`` by Mart G. F. So-Last
(https://github.com/mgflast/easymode).
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import h5py
import numpy as np
import pooch
import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from pathlib import Path

HF_REPOSITORY = "mgflast/easymode-v2"
HF_REVISION = "2b7f4d475d7191f4a59a7d9afcc45fb565211141"
WEIGHTS_FILENAME = "tilt.h5"
WEIGHTS_SHA256 = "57c4a9946c3bb0e9ffb43a3e2bc122c7714f5c272092d06c73a8f234013959c0"
CACHE_ENV_VAR = "TORCH_TILT_SELECTION_CACHE"

_POOCH = pooch.create(
    path=pooch.os_cache("torch-tilt-selection"),
    base_url=f"https://huggingface.co/{HF_REPOSITORY}/resolve/{HF_REVISION}/",
    registry={WEIGHTS_FILENAME: f"sha256:{WEIGHTS_SHA256}"},
    env=CACHE_ENV_VAR,
)


class ConvBlock(nn.Module):
    """Two 3x3 convolutions, each with batch norm and ReLU; the second halves h, w."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(out_channels, eps=1e-3)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=2)
        self.norm2 = nn.BatchNorm2d(out_channels, eps=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map `(b, c_in, h, w)` to `(b, c_out, ceil(h / 2), ceil(w / 2))`."""
        x = F.relu(self.norm1(self.conv1(x)))
        # TensorFlow's "same" padding at stride 2: even sizes are padded at the end only
        h, w = x.shape[-2:]
        x = F.pad(x, (w % 2, 1, h % 2, 1))
        return F.relu(self.norm2(self.conv2(x)))


class TiltSelectionNetwork(nn.Module):
    """Siamese CNN that scores a tilt image against a reference tilt image.

    Both images go through the same encoder (five `ConvBlock`s and global
    average pooling, giving 512 features). The features, their absolute
    difference and their product go through three dense layers.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(1, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
            ConvBlock(256, 512),
        )
        self.head = nn.Sequential(
            nn.Linear(4 * 512, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU()
        )
        self.output = nn.Linear(64, 1)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode `(b, h, w)` images (mean 0, std 1) as `(b, 512)` features."""
        features: torch.Tensor = self.encoder(images[:, None])
        return features.mean(dim=(-2, -1))

    def compare(self, reference: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Score `(b, 512)` image features against those of their references.

        Returns `(b, )` scores in [0, 1]; 1 is a good image.
        """
        z = torch.cat(
            [
                reference,
                features,
                (reference - features).abs(),
                reference * features,
            ],
            dim=-1,
        )
        return torch.sigmoid(self.output(self.head(z)))[:, 0]


def load_weights(model: TiltSelectionNetwork, path: str | Path) -> None:
    """Copy the weights in a Keras 2 HDF5 file into the network.

    Parameters
    ----------
    model: TiltSelectionNetwork
        Network to load the weights into, in place.
    path: str | Path
        easymode's `tilt.h5`. Only numeric datasets are read.
    """

    def suffix(index: int) -> str:
        return f"_{index}" if index else ""

    blocks = [m for m in model.encoder if isinstance(m, ConvBlock)]
    convs = [c for b in blocks for c in (b.conv1, b.conv2)]
    norms = [n for b in blocks for n in (b.norm1, b.norm2)]
    linears = [m for m in (*model.head, model.output) if isinstance(m, nn.Linear)]

    with h5py.File(path, "r") as f, torch.no_grad():

        def read(name: str) -> torch.Tensor:
            return torch.from_numpy(np.asarray(f[f"{name}:0"]))

        for i, conv in enumerate(convs):
            name = f"encoder/conv2d{suffix(i)}"
            # Keras kernels are (h, w, c_in, c_out)
            conv.weight.copy_(read(f"{name}/kernel").permute(3, 2, 0, 1))
            conv.bias.copy_(read(f"{name}/bias"))
        for i, norm in enumerate(norms):
            name = f"encoder/batch_normalization{suffix(i)}"
            norm.weight.copy_(read(f"{name}/gamma"))
            norm.bias.copy_(read(f"{name}/beta"))
            norm.running_mean.copy_(read(f"{name}/moving_mean"))
            norm.running_var.copy_(read(f"{name}/moving_variance"))
        for i, linear in enumerate(linears):
            name = f"dense{suffix(i)}/dense{suffix(i)}"
            linear.weight.copy_(read(f"{name}/kernel").T)
            linear.bias.copy_(read(f"{name}/bias"))


@lru_cache(maxsize=1)
def load_model(device: str) -> TiltSelectionNetwork:
    """Return the pretrained network in eval mode, downloading weights if needed.

    Weights are cached in `pooch.os_cache("torch-tilt-selection")`, or in
    `$TORCH_TILT_SELECTION_CACHE` if that is set.

    Parameters
    ----------
    device: str
        Device to put the network on.

    Returns
    -------
    model: TiltSelectionNetwork
        The pretrained network. The most recently used one is cached.
    """
    model = TiltSelectionNetwork()
    load_weights(model, _POOCH.fetch(WEIGHTS_FILENAME))
    return model.to(device).eval()
