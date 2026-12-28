"""U-Net for denoising 2D images and 3D volumes."""

from typing import Literal, cast

import torch
from torch import nn


class UNet(nn.Module):
    """U-Net mapping a single-channel 2D image or 3D volume to one of the same shape.

    Follows the CARE/cryoCARE design: two 3x3(x3) convolutions with leaky ReLU per
    level, max pooling down, transposed convolutions up and skip connections. There
    is no batch normalization because 3D batches are small.

    Parameters
    ----------
    ndim: Literal[2, 3]
        Number of spatial dimensions.
    depth: int
        Number of downsampling steps. Spatial dimensions of the input must be
        divisible by `2 ** depth`.
    base_channels: int
        Number of channels at the first level. Doubles at each level down.
    residual: bool
        Whether to add the input to the output, so the network learns a correction.
    """

    def __init__(
        self,
        ndim: Literal[2, 3],
        depth: int = 3,
        base_channels: int = 32,
        residual: bool = False,
    ) -> None:
        super().__init__()
        if ndim not in (2, 3):
            raise ValueError(f"ndim must be 2 or 3, got {ndim}.")
        if depth < 1:
            raise ValueError(f"depth must be at least 1, got {depth}.")
        self.ndim = ndim
        self.depth = depth
        self.residual = residual

        conv: type[nn.Conv2d | nn.Conv3d] = nn.Conv2d if ndim == 2 else nn.Conv3d
        up_conv: type[nn.ConvTranspose2d | nn.ConvTranspose3d] = (
            nn.ConvTranspose2d if ndim == 2 else nn.ConvTranspose3d
        )
        self.pool = nn.MaxPool2d(2) if ndim == 2 else nn.MaxPool3d(2)

        channels = [base_channels * 2**level for level in range(depth + 1)]
        self.encoder = nn.ModuleList()
        in_channels = 1
        for level in range(depth):
            self.encoder.append(_conv_block(conv, in_channels, channels[level]))
            in_channels = channels[level]
        self.bottleneck = _conv_block(conv, channels[depth - 1], channels[depth])
        self.upsample = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for level in reversed(range(depth)):
            self.upsample.append(
                up_conv(channels[level + 1], channels[level], kernel_size=2, stride=2)
            )
            self.decoder.append(_conv_block(conv, 2 * channels[level], channels[level]))
        self.output = conv(channels[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise a batch of images.

        Parameters
        ----------
        x: torch.Tensor
            `(b, 1, h, w)` or `(b, 1, d, h, w)` batch of images.

        Returns
        -------
        y: torch.Tensor
            Output of the same shape as `x`.
        """
        factor = 2**self.depth
        if any(length % factor != 0 for length in x.shape[-self.ndim :]):
            raise ValueError(
                f"spatial dimensions {tuple(x.shape[-self.ndim :])} must be "
                f"divisible by {factor} for a U-Net of depth {self.depth}."
            )
        skips = []
        y = x
        for block in self.encoder:
            y = block(y)
            skips.append(y)
            y = self.pool(y)
        y = self.bottleneck(y)
        for upsample, block, skip in zip(
            self.upsample, self.decoder, reversed(skips), strict=True
        ):
            y = block(torch.cat([upsample(y), skip], dim=1))
        y = self.output(y)
        if self.residual:
            y = y + x
        return y


def _move_unet(network: UNet, device: torch.device) -> UNet:
    """Move a network to a device, with its weights in the fastest layout there.

    cuDNN convolves with the channels last. Weights in that layout keep the feature maps
    in it too, instead of having them transposed before and after every convolution.
    """
    if device.type != "cuda":
        return network.to(device)
    layout = torch.channels_last if network.ndim == 2 else torch.channels_last_3d
    return network.to(device, memory_format=layout)  # type: ignore[call-overload,no-any-return]


def _run_unet(
    network: UNet, inputs: torch.Tensor, mixed_precision: bool
) -> torch.Tensor:
    """Apply a network, in bfloat16 if asked for and the GPU has it. Returns float32."""
    device_type = inputs.device.type
    enabled = (
        mixed_precision
        and device_type == "cuda"
        and torch.cuda.is_bf16_supported(including_emulation=False)
    )
    with torch.autocast(device_type, dtype=torch.bfloat16, enabled=enabled):
        outputs = network(inputs)
    return cast("torch.Tensor", outputs.float())


def _conv_block(
    conv: type[nn.Conv2d | nn.Conv3d], in_channels: int, out_channels: int
) -> nn.Sequential:
    return nn.Sequential(
        conv(in_channels, out_channels, kernel_size=3, padding=1),
        nn.LeakyReLU(0.1),
        conv(out_channels, out_channels, kernel_size=3, padding=1),
        nn.LeakyReLU(0.1),
    )
