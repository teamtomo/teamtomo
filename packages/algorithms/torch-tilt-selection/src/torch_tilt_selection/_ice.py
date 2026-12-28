"""Find crystalline ice from its contrast."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from torch_tilt_selection._robust import MAD_TO_STD

# sizes are in pixels of the binned images, which are 256 to 511 pixels across
SMOOTHING_RADIUS = 1
BACKGROUND_RADIUS = 12
NEIGHBOURHOOD_RADIUS = 12
SAMPLING = 8
# standard deviations of the noise at which a pixel is a speckle
SPECKLE_STDS = 2.5
# fraction of a neighbourhood that both bright and dark speckles have to cover
MIN_SPECKLE_FRACTION = 0.02
# exposure relative to the rest of the tilt series that counts as high
HIGH_EXPOSURE = 2.0


def ice_fraction(images: torch.Tensor) -> torch.Tensor:
    """Fraction of each image where bright and dark speckles are packed together.

    Crystals that diffract are dark, and their diffracted beams are bright, so ice has
    speckles of both signs. Gold beads, droplets and membranes are mostly dark.

    Parameters
    ----------
    images: torch.Tensor
        `(tilt, h, w)` binned intensities.

    Returns
    -------
    fraction: torch.Tensor
        `(tilt, )` fractions of the field of view.
    """
    smooth = _box_mean(images.clamp(min=1e-3).log()[:, None], SMOOTHING_RADIUS)
    detail = smooth - _box_mean(smooth, BACKGROUND_RADIUS)
    limit = SPECKLE_STDS * _noise_level(detail, images)
    bright = _box_mean((detail > limit).float(), NEIGHBOURHOOD_RADIUS)
    dark = _box_mean((detail < -limit).float(), NEIGHBOURHOOD_RADIUS)
    icy = torch.minimum(bright, dark) > MIN_SPECKLE_FRACTION
    offset = SAMPLING // 2
    sampled = icy[:, 0, offset::SAMPLING, offset::SAMPLING]
    return sampled.float().mean(dim=(-2, -1))


def _noise_level(detail: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    """`(tilt, 1, 1, 1)` standard deviation of the noise in the detail of each image."""
    noise = MAD_TO_STD * detail.abs().flatten(1).quantile(0.5, dim=-1) + 1e-9
    # in an image with a much higher exposure, such as a high-dose one at 0°, ordinary
    # texture stands out from the noise: use the noise at the usual exposure
    medians = images.flatten(1).quantile(0.5, dim=-1)
    exposure = medians / medians.median()
    noise = torch.where(exposure > HIGH_EXPOSURE, noise * exposure.sqrt(), noise)
    return noise[:, None, None, None]


def _box_mean(images: torch.Tensor, radius: int) -> torch.Tensor:
    """Mean of the square around each pixel of `(n, 1, h, w)` images."""
    padded = F.pad(images, (radius,) * 4, mode="reflect")
    return F.avg_pool2d(padded, 2 * radius + 1, stride=1)
