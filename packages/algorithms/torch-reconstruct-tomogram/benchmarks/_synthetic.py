"""A synthetic tilt series (geometry + images) for the benchmarks."""

from __future__ import annotations

import torch
from torch_tilt_series import TiltSeries


def synthetic_tilt_series(
    n_tilts: int = 41,
    image_size: int | tuple[int, int] = 1024,
    pixel_spacing: float = 10.0,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> tuple[TiltSeries, torch.Tensor]:
    """A +-60 degree tilt series with a tilted axis, small shifts and noise images.

    The images are white noise plus a few bright blobs; the content does not
    affect the run time, only the sizes do.
    """
    if isinstance(image_size, int):
        image_size = (image_size, image_size)
    g = torch.Generator().manual_seed(seed)
    tilt_angles = torch.linspace(-60, 60, n_tilts)
    shifts = torch.randn(n_tilts, 2, generator=g) * 20.0  # Angstroms
    ts = TiltSeries(
        tilt_angles=tilt_angles,
        tilt_axis_angle=torch.tensor(85.3),
        sample_translations=shifts,
        pixel_spacing=pixel_spacing,
        device=device,
    )
    images = torch.randn(n_tilts, *image_size, generator=g)
    return ts, images.to(device)
