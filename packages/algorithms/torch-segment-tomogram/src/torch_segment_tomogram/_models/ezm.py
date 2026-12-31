"""PyTorch port of the Ais/easymode ``ezm-3d`` and ``ezm-2d`` U-Nets (sv2 models).

These reproduce the networks stored in easymode's ``*_sv2-3d.scnm`` and
``*_sv2-2.5d.scnm`` files (trained with Ais, https://github.com/bionanopatterning/Ais;
weights from https://huggingface.co/mgflast/easymode-v2). They are written from
the Keras layer configuration stored inside those files:

- ``ezm-3d``: 3D U-Net on a slab of 16 slices. Encoder levels of 32, 64, 128,
  256, 512 filters with two 3x3x3 convolutions each; max-pooling 2x2x2 ('same')
  twice, then 2x2x1 ('valid') twice, so Z is pooled only to 4. The decoder has
  one 3x3x3 convolution per level after a learned transposed convolution
  (kernel = stride) and concatenation with the encoder skip.
- ``ezm-2d``: 2.5D U-Net; 16 consecutive Z slices in as channels, one (the
  centre) slice out. Levels of 64 ... 1024 filters, three 3x3 convolutions per
  encoder level, two per decoder level, 2x2 'valid' pooling.

Both use biased convolutions with ReLU followed by BatchNorm (epsilon 1e-3,
applied *after* the activation), dropout in the bottleneck (identity at
inference) and a sigmoid 1x1 output convolution.

Spatial axes are kept in the Keras order: ``ezm-3d`` takes ``(N, 1, Y, X, Z)``
and ``ezm-2d`` takes ``(N, 16, Y, X)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch import nn

from torch_segment_tomogram._keras import ScnmModel, conv_kernel

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

KERAS_BN_EPSILON = 1e-3

Padding = Literal["same", "valid"]


class _ConvReluBN(nn.Module):
    """Keras ``Conv(activation='relu', padding='same')`` followed by BatchNorm."""

    def __init__(self, ndim: int, c_in: int, c_out: int):
        super().__init__()
        conv = nn.Conv3d if ndim == 3 else nn.Conv2d
        norm = nn.BatchNorm3d if ndim == 3 else nn.BatchNorm2d
        self.conv = conv(c_in, c_out, kernel_size=3, padding=1)
        self.norm = norm(c_out, eps=KERAS_BN_EPSILON)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(F.relu(self.conv(x)))


class EzmUNet(nn.Module):
    """The Ais ``ezm`` U-Net family (``ezm-3d`` and ``ezm-2d``).

    Parameters
    ----------
    ndim: int
        Number of spatial dimensions, 2 or 3.
    in_channels: int
        Input channels (1 for ``ezm-3d``, 16 Z slices for ``ezm-2d``).
    filters: Sequence[int]
        Filters per level, from the top level to the bottleneck.
    encoder_convs: int
        Convolutions per encoder level (and in the bottleneck).
    decoder_convs: int
        Convolutions per decoder level.
    pools: Sequence[tuple[tuple[int, ...], Padding]]
        Pool size (= stride) and Keras padding of each pooling layer.
    """

    def __init__(
        self,
        ndim: int,
        in_channels: int,
        filters: Sequence[int],
        encoder_convs: int,
        decoder_convs: int,
        pools: Sequence[tuple[tuple[int, ...], Padding]],
    ):
        super().__init__()
        if len(pools) != len(filters) - 1:
            raise ValueError("need one pool per level transition")
        self.ndim = ndim
        self.pools = list(pools)
        self.encoder = nn.ModuleList()
        c = in_channels
        for f in filters:
            blocks = []
            for _ in range(encoder_convs):
                blocks.append(_ConvReluBN(ndim, c, f))
                c = f
            self.encoder.append(nn.Sequential(*blocks))
        convt = nn.ConvTranspose3d if ndim == 3 else nn.ConvTranspose2d
        self.upsample = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for f, (size, _) in zip(reversed(filters[:-1]), reversed(pools), strict=True):
            self.upsample.append(convt(c, f, kernel_size=size, stride=size))
            blocks = []
            c_in = 2 * f
            for _ in range(decoder_convs):
                blocks.append(_ConvReluBN(ndim, c_in, f))
                c_in = f
            self.decoder.append(nn.Sequential(*blocks))
            c = f
        self.output = (nn.Conv3d if ndim == 3 else nn.Conv2d)(c, 1, kernel_size=1)

    def _pool(
        self, x: torch.Tensor, size: tuple[int, ...], padding: Padding
    ) -> torch.Tensor:
        # TF 'same' max-pooling with kernel == stride pads the end of odd axes,
        # which is what ceil_mode does; 'valid' drops the remainder.
        pool = F.max_pool3d if self.ndim == 3 else F.max_pool2d
        return pool(x, size, size, ceil_mode=padding == "same")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict probabilities, ``(N, C, *spatial)`` -> ``(N, 1, *spatial)``."""
        skips = []
        for level, block in enumerate(self.encoder):
            if level > 0:
                x = self._pool(x, *self.pools[level - 1])
            x = block(x)
            skips.append(x)
        skips.pop()  # bottleneck output is x itself
        for up, block in zip(self.upsample, self.decoder, strict=True):
            x = block(torch.cat([up(x), skips.pop()], dim=1))
        return torch.sigmoid(self.output(x))

    def keras_layer_sequence(self) -> list[tuple[str, nn.Module]]:
        """Layers in the order Keras creates them, with their Keras class name."""
        d = f"{self.ndim}D"
        seq: list[tuple[str, nn.Module]] = []
        for level, block in enumerate(self.encoder):
            if level > 0:
                seq.append((f"MaxPooling{d}", nn.Identity()))
            for layer in block:
                seq += [(f"Conv{d}", layer.conv), ("BatchNormalization", layer.norm)]
        for up, block in zip(self.upsample, self.decoder, strict=True):
            seq.append((f"Conv{d}Transpose", up))
            for layer in block:
                seq += [(f"Conv{d}", layer.conv), ("BatchNormalization", layer.norm)]
        seq.append((f"Conv{d}", self.output))
        return seq


def ezm_3d() -> EzmUNet:
    """Build an (untrained) ``ezm-3d`` network."""
    return EzmUNet(
        ndim=3,
        in_channels=1,
        filters=(32, 64, 128, 256, 512),
        encoder_convs=2,
        decoder_convs=1,
        pools=[
            ((2, 2, 2), "same"),
            ((2, 2, 2), "same"),
            ((2, 2, 1), "valid"),
            ((2, 2, 1), "valid"),
        ],
    )


def ezm_2d(in_channels: int = 16) -> EzmUNet:
    """Build an (untrained) ``ezm-2d`` network."""
    return EzmUNet(
        ndim=2,
        in_channels=in_channels,
        filters=(64, 128, 256, 512, 1024),
        encoder_convs=3,
        decoder_convs=2,
        pools=[((2, 2), "valid")] * 4,
    )


def ezm_2d_centre() -> EzmUNet:
    """Build an (untrained) ``ezm-2d-centre`` network.

    A smaller ``ezm-2d``: five Z slabs in as channels (the slab being searched
    and two neighbours on either side), levels of 32 ... 512 filters with two
    convolutions each, and one map out that peaks at the centre of each
    complex. Not an Ais architecture; its weights are a torch state dict.
    """
    return EzmUNet(
        ndim=2,
        in_channels=5,
        filters=(32, 64, 128, 256, 512),
        encoder_convs=2,
        decoder_convs=2,
        pools=[((2, 2), "valid")] * 4,
    )


_SKIPPED = {"InputLayer", "Dropout", "Concatenate"}


def load_ezm(scnm: ScnmModel, model: EzmUNet | None = None) -> EzmUNet:
    """Build an ``ezm`` network and load the weights of an Ais ``.scnm`` model.

    The Keras layer config is checked layer by layer against the torch module
    (layer types, filters, kernel sizes, strides, padding and activations), so a
    file with a different architecture raises instead of loading silently.

    Parameters
    ----------
    scnm: ScnmModel
        Contents of the ``.scnm`` file, from `read_scnm`.
    model: EzmUNet | None
        Network to load into; by default built from the ``arch`` metadata.

    Returns
    -------
    model: EzmUNet
        The network in eval mode.
    """
    arch = scnm.metadata.get("arch")
    if model is None:
        if arch == "ezm-3d":
            model = ezm_3d()
        elif arch == "ezm-2d":
            model = ezm_2d(in_channels=int(scnm.metadata["model_depth"]))
        else:
            raise ValueError(f"unsupported .scnm architecture {arch!r}")

    keras_layers = [layer for layer in scnm.layers if layer.class_name not in _SKIPPED]
    expected = model.keras_layer_sequence()
    found = [layer.class_name for layer in keras_layers]
    if found != [name for name, _ in expected]:
        raise ValueError(f"{arch} layer sequence mismatch:\n{found}\nvs\n{expected}")

    pools = iter(model.pools)
    with torch.no_grad():
        for layer, (cls, module) in zip(keras_layers, expected, strict=True):
            c, w = layer.config, layer.weights
            if cls.startswith("MaxPooling"):
                size, padding = next(pools)
                if (
                    tuple(c["pool_size"]) != size
                    or tuple(c["strides"]) != size
                    or c["padding"] != padding
                ):
                    raise ValueError(f"pooling mismatch at {layer.name}: {c}")
            elif cls == "BatchNormalization":
                assert isinstance(module, nn.modules.batchnorm._BatchNorm)
                if not (c["center"] and c["scale"]) or c["epsilon"] != KERAS_BN_EPSILON:
                    raise ValueError(f"unexpected BatchNorm config at {layer.name}")
                _copy(module.weight, w["gamma"], layer.name)
                _copy(module.bias, w["beta"], layer.name)
                _copy(module.running_mean, w["moving_mean"], layer.name)
                _copy(module.running_var, w["moving_variance"], layer.name)
            else:  # convolution or transposed convolution
                assert isinstance(module, nn.modules.conv._ConvNd)
                is_output = module is model.output
                activation = (
                    "sigmoid"
                    if is_output
                    else ("linear" if "Transpose" in cls else "relu")
                )
                if (
                    c["filters"] != module.out_channels
                    or tuple(c["kernel_size"]) != tuple(module.kernel_size)
                    or tuple(c["strides"]) != tuple(module.stride)
                    or c["activation"] != activation
                    or not c["use_bias"]
                    or list(c.get("dilation_rate", [1] * len(module.kernel_size)))
                    != [1] * len(module.kernel_size)
                ):
                    raise ValueError(
                        f"convolution config mismatch at {layer.name}: {c}"
                    )
                _copy(module.weight, conv_kernel(w["kernel"]), layer.name)
                _copy(module.bias, w["bias"], layer.name)  # type: ignore[arg-type]
    return model.eval()


def _copy(param: torch.Tensor, value: torch.Tensor | np.ndarray, name: str) -> None:
    value = torch.as_tensor(value)
    if param.shape != value.shape:
        raise ValueError(
            f"shape mismatch at {name}: {tuple(param.shape)} vs {tuple(value.shape)}"
        )
    param.copy_(value)
