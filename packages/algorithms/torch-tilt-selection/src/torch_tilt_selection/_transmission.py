"""How dark each image is, and where, compared with the rest of its tilt series."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from torch_tilt_selection._robust import OUTLIER_STDS, fit_robust_line

MAX_PRETILT_DEG = 30
# beyond this the path length 1 / cos(tilt) grows too fast to be useful
MAX_TILT_DEG = 80.0
# extra optical depth per unit of path length that counts as dark
DARK_DEPTH = 0.25
# local contrast, relative to the median of the image, that counts as contamination
CONTAMINATION_CONTRAST = 2.0
CONTRAST_BLOCK = 16
DEPTH_BINNING = 4


def specimen_tilt_angles(tilt_angles: torch.Tensor, pretilt_deg: float) -> torch.Tensor:
    """Tilt of the specimen plane in degrees, from the stage tilt and the pre-tilt."""
    return (tilt_angles - pretilt_deg).clamp(-MAX_TILT_DEG, MAX_TILT_DEG)


def path_length(specimen_tilts: torch.Tensor) -> torch.Tensor:
    """Path length through a slab, relative to its thickness."""
    return 1 / torch.cos(torch.deg2rad(specimen_tilts))


def fit_beer_lambert(
    log_intensity: torch.Tensor, tilt_angles: torch.Tensor
) -> tuple[torch.Tensor, float]:
    """Fit the intensity of a tilted slab, `log I = a - b / cos(tilt - pretilt)`.

    Parameters
    ----------
    log_intensity: torch.Tensor
        `(tilt, )` log of the median intensity of each image.
    tilt_angles: torch.Tensor
        `(tilt, )` stage tilt angles in degrees.

    Returns
    -------
    expected: torch.Tensor
        `(tilt, )` log intensity expected at each tilt angle.
    pretilt_deg: float
        Stage tilt angle in degrees at which the slab is perpendicular to the beam.
    """
    pretilts = torch.arange(-MAX_PRETILT_DEG, MAX_PRETILT_DEG + 1).to(tilt_angles)
    lengths = path_length(specimen_tilt_angles(tilt_angles, pretilts[:, None]))
    # intensity cannot grow with path length
    intercept, slope, scale = fit_robust_line(lengths, log_intensity, max_slope=0)
    expected = intercept[:, None] + slope[:, None] * lengths
    residuals = (log_intensity - expected).abs()
    cost = torch.minimum(residuals, OUTLIER_STDS * scale[:, None]).sum(dim=-1)
    best = int(cost.argmin())
    return expected[best], float(pretilts[best])


def extra_optical_depth(
    images: torch.Tensor,
    log_intensity: torch.Tensor,
    expected_log_intensity: torch.Tensor,
    specimen_tilts: torch.Tensor,
) -> torch.Tensor:
    """Map how much denser than the rest of the image each region is.

    Depths are per unit of path length, so a thick region of the specimen has the same
    depth at every tilt angle.

    Parameters
    ----------
    images: torch.Tensor
        `(tilt, h, w)` binned intensities.
    log_intensity: torch.Tensor
        `(tilt, )` log of the median intensity of each image.
    expected_log_intensity: torch.Tensor
        `(tilt, )` log intensity expected at each tilt angle.
    specimen_tilts: torch.Tensor
        `(tilt, )` tilt angles of the specimen plane in degrees.

    Returns
    -------
    depth: torch.Tensor
        `(tilt, h // 4, w // 4)` optical depth beyond that of the image as a whole.
    """
    # an object covering most of an image darkens its median too
    reference = torch.maximum(log_intensity, expected_log_intensity)
    local = F.avg_pool2d(images, DEPTH_BINNING).clamp(min=1e-6).log()
    return (reference[:, None, None] - local) / path_length(specimen_tilts)[
        :, None, None
    ]


def contaminated_fraction(images: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Fraction of each image with much more local contrast than its median region.

    Dark regions are left out, since their edges have a high contrast too.

    Parameters
    ----------
    images: torch.Tensor
        `(tilt, h, w)` binned intensities.
    depth: torch.Tensor
        `(tilt, h // 4, w // 4)` maps from `extra_optical_depth()`.

    Returns
    -------
    fraction: torch.Tensor
        `(tilt, )` fractions of the field of view.
    """
    images = images[:, None]
    half = CONTRAST_BLOCK // 2
    padded = F.pad(images, (half,) * 4, mode="reflect")
    detail = images - F.avg_pool2d(padded, 2 * half + 1, stride=1)
    contrast = F.avg_pool2d(detail**2, CONTRAST_BLOCK).sqrt()[:, 0]
    typical = contrast.flatten(1).quantile(0.5, dim=-1)[:, None, None]
    is_dark = (depth > DARK_DEPTH).float()[:, None]
    mostly_dark = F.avg_pool2d(is_dark, CONTRAST_BLOCK // DEPTH_BINNING)[:, 0] > 0.25
    contaminated = (contrast > CONTAMINATION_CONTRAST * typical) & ~mostly_dark
    return contaminated.float().mean(dim=(-2, -1))
