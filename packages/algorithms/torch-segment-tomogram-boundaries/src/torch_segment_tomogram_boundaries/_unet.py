"""The 2D U-Net of torch-segment-tomogram-boundaries, in plain PyTorch.

It reproduces ``monai.networks.nets.UNet(spatial_dims=2, channels=(48, 96, 192,
384), strides=(2, 2, 2), num_res_units=2)`` with MONAI's defaults (PReLU,
InstanceNorm without affine parameters, "NDA" ordering) in eval mode. Module and
parameter names match MONAI's, so the released checkpoint loads with
``strict=True``. Its outputs match MONAI's exactly.
"""

from __future__ import annotations

import torch
from torch import nn


class _ADN(nn.Module):
    """Instance norm, dropout, PReLU: MONAI's ADN block with ordering "NDA"."""

    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.N = nn.InstanceNorm2d(channels, affine=False)
        self.D = nn.Dropout(dropout)
        self.A = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.A(self.D(self.N(x)))  # type: ignore[no-any-return]


class _Conv(nn.Module):
    """MONAI's Convolution: a (transposed) 3x3 convolution, then ADN."""

    def __init__(
        self,
        cin: int,
        cout: int,
        stride: int,
        dropout: float,
        conv_only: bool = False,
        transposed: bool = False,
    ) -> None:
        super().__init__()
        self.conv: nn.Module
        if transposed:
            self.conv = nn.ConvTranspose2d(
                cin, cout, 3, stride, padding=1, output_padding=stride - 1
            )
        else:
            self.conv = nn.Conv2d(cin, cout, 3, stride, padding=1)
        self.adn = None if conv_only else _ADN(cout, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return x if self.adn is None else self.adn(x)


class _ResidualUnit(nn.Module):
    """MONAI's ResidualUnit: ``subunits`` convolutions plus a residual path."""

    def __init__(
        self,
        cin: int,
        cout: int,
        stride: int,
        subunits: int,
        dropout: float,
        last_conv_only: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential()
        c, s = cin, stride
        for i in range(max(1, subunits)):
            only = last_conv_only and i == subunits - 1
            self.conv.add_module(f"unit{i}", _Conv(c, cout, s, dropout, conv_only=only))
            c, s = cout, 1
        self.residual: nn.Module
        if stride != 1 or cin != cout:
            k, p = (3, 1) if stride != 1 else (1, 0)
            self.residual = nn.Conv2d(cin, cout, k, stride, p)
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.residual(x)  # type: ignore[no-any-return]


class _Skip(nn.Module):
    """MONAI's SkipConnection: concatenate the input and the submodule's output."""

    def __init__(self, submodule: nn.Module) -> None:
        super().__init__()
        self.submodule = submodule

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.submodule(x)], dim=1)


class SlabUNet(nn.Module):
    """2D U-Net that maps a normalised XZ or YZ section to slab logits.

    Parameters
    ----------
    in_channels: int
        Input channels.
    out_channels: int
        Output channels.
    channels: tuple[int, ...]
        Feature channels at each level.
    strides: tuple[int, ...]
        Downsampling stride between levels.
    num_res_units: int
        Convolutions per residual unit.
    dropout: float
        Dropout probability (only active in training mode).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: tuple[int, ...] = (48, 96, 192, 384),
        strides: tuple[int, ...] = (2, 2, 2),
        num_res_units: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        r, d = num_res_units, dropout

        def block(
            cin: int, cout: int, ch: tuple[int, ...], st: tuple[int, ...], top: bool
        ) -> nn.Module:
            c, s = ch[0], st[0]
            sub: nn.Module
            if len(ch) > 2:
                sub, upc = block(c, c, ch[1:], st[1:], False), 2 * c
            else:
                sub, upc = _ResidualUnit(c, ch[1], 1, r, d), c + ch[1]
            down = _ResidualUnit(cin, c, s, r, d)
            up = nn.Sequential(
                _Conv(upc, cout, s, d, transposed=True),
                _ResidualUnit(cout, cout, 1, 1, d, last_conv_only=top),
            )
            return nn.Sequential(down, _Skip(sub), up)

        self.model = block(
            in_channels, out_channels, tuple(channels), tuple(strides), True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``(b, out_channels, h, w)`` for ``(b, 1, h, w)``."""
        return self.model(x)  # type: ignore[no-any-return]
