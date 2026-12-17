"""Residual U-Net used for fiducial segmentation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Conv3x3(nn.Conv2d):
    """3x3 convolution module."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=1,
            bias=False,
            dilation=1,
        )


class Conv1x1(nn.Conv2d):
    """1x1 convolution module."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=stride,
            bias=False,
        )


class ResBlock(nn.Module):
    """Residual block.

    input -> Conv2d (3x3) -> BatchNorm2d -> ReLU -> Conv2d (3x3)
                                                       |
             +input                                    v
    ReLU    <-------  [optional downsampling]  <-  BatchNorm2d
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        # Both self.conv1 and self.downsample downsample the input when stride != 1
        self.conv1 = Conv3x3(in_channels, out_channels, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Conv3x3(out_channels, out_channels, stride=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        """Apply the block."""
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out


class DoubleConv(nn.Module):
    """Two rounds of convolution -> batch norm -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply both convolutions."""
        out: Tensor = self.double_conv(x)
        return out


class Down(nn.Module):
    """Multiple ResidualBlocks with optional downsampling in the first block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_residual_blocks: int,
        stride: int = 1,
    ):
        super().__init__()
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

        layers = []
        for i in range(n_residual_blocks):
            if i == 0:
                layers.append(
                    ResBlock(
                        in_channels,
                        out_channels,
                        stride=stride,
                        downsample=self.downsample,
                    )
                )
            else:
                layers.append(ResBlock(out_channels, out_channels))

        self.forward_impl = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the residual blocks."""
        out: Tensor = self.forward_impl(x)
        return out


class Up(nn.Module):
    """Upscaling then double conv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.post_up_conv = Conv1x1(in_channels, in_channels // 2)
        self.post_cat_conv = DoubleConv(in_channels, out_channels, in_channels)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Upscale `x1`, concatenate it with the skip connection `x2`, convolve."""
        x1 = self.up(x1)
        x1 = self.post_up_conv(x1)
        # pad input to (b, c, h, w)
        dy = x2.size()[-2] - x1.size()[-2]
        dx = x2.size()[-1] - x1.size()[-1]
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        x = torch.cat([x2, x1], dim=1)
        out: Tensor = self.post_cat_conv(x)
        return out


class ResidualUNet18(nn.Module):
    """U-Net with ResNet18 style encoder.

    Takes `(b, 1, h, w)` images and returns `(b, 2, h, w)` logits for
    background (channel 0) and fiducial (channel 1).
    """

    in_channels: int = 1
    num_classes: int = 2

    def __init__(self) -> None:
        super().__init__()
        self.base_layer = nn.Sequential(
            nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=32,
                kernel_size=7,
                stride=1,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.down1 = Down(32, 64, n_residual_blocks=2, stride=2)
        self.down2 = Down(64, 128, n_residual_blocks=2, stride=2)
        self.down3 = Down(128, 256, n_residual_blocks=2, stride=2)
        self.down4 = Down(256, 512, n_residual_blocks=2, stride=2)
        self.flat_conv = nn.Sequential(
            Conv3x3(512, 512, stride=1), nn.ReLU(inplace=True)
        )
        self.up4 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up2 = Up(128, 64)
        self.up1 = Up(64, 32)
        self.out_conv = nn.Conv2d(32, self.num_classes, kernel_size=1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, image: Tensor) -> Tensor:
        """Return per-class logits."""
        x1 = self.base_layer(image)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        out = self.down4(x4)
        out = self.flat_conv(out)
        out = self.up4(out, x4)
        out = self.up3(out, x3)
        out = self.up2(out, x2)
        out = self.up1(out, x1)
        out = self.out_conv(out)
        return out
