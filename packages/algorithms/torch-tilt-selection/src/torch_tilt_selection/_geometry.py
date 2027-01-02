"""Compare images of a tilt series after undoing the foreshortening between them."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch_fourier_shift import fourier_shift_image_2d
from torch_tilt_series import preprocess_tilt_series_images
from torch_tiltxcorr import tiltxcorr
from torch_tiltxcorr.utils import (
    apply_stretch_perpendicular_to_tilt_axis,
    calculate_cross_correlation,
    get_shift_from_correlation_image,
    taper_image_edges,
)

from torch_tilt_selection._transmission import DARK_DEPTH

NEIGHBOUR_DISTANCE = 2
N_REFERENCE_TILTS = 5
# depth in the reference images above which a dark region belongs to the specimen
EXPECTED_DEPTH = 0.12
# tolerance for alignment errors, in pixels of the depth maps
EXPECTED_MARGIN = 3


def prepare_for_alignment(images: torch.Tensor) -> torch.Tensor:
    """Flatten and bandpass `(tilt, h, w)` binned intensities for alignment."""
    return preprocess_tilt_series_images(
        images.clamp(min=1e-3).log(), low=0.025, high=0.25, falloff=0.025
    )


def neighbour_displacement(
    images: torch.Tensor, specimen_tilts: torch.Tensor, tilt_axis_angle: float
) -> torch.Tensor:
    """Smallest shift between each image and the two images on either side of it.

    An image that moved is displaced from all its neighbours, while each of those still
    agrees with another one.

    Parameters
    ----------
    images: torch.Tensor
        `(tilt, h, w)` images from `prepare_for_alignment()`, sorted by tilt angle.
    specimen_tilts: torch.Tensor
        `(tilt, )` tilt angles of the specimen plane in degrees.
    tilt_axis_angle: float
        Tilt axis angle in degrees.

    Returns
    -------
    displacement: torch.Tensor
        `(tilt, )` shifts as a fraction of the shorter image side.
    """
    n = len(images)
    displacement = images.new_full((n,), math.inf)
    for distance in range(1, NEIGHBOUR_DISTANCE + 1):
        for i in range(n - distance):
            pair = [i, i + distance]
            shift = _shift_between(images[pair], specimen_tilts[pair], tilt_axis_angle)
            displacement[pair] = displacement[pair].clamp(max=shift)
    return displacement / min(images.shape[-2:])


def foreign_fraction(
    depth: torch.Tensor,
    images: torch.Tensor,
    specimen_tilts: torch.Tensor,
    tilt_axis_angle: float,
) -> torch.Tensor:
    """Fraction of each image that is dark where the low tilts say it should not be.

    Dense regions of the specimen are foreshortened as it tilts, so the low tilts
    predict where they are at high tilt. Objects at another height, such as grid bars
    and ice on the surface, are not where this predicts.

    Parameters
    ----------
    depth: torch.Tensor
        `(tilt, h, w)` maps from `extra_optical_depth()`.
    images: torch.Tensor
        `(tilt, h', w')` images from `prepare_for_alignment()`, sorted by tilt angle,
        of the same field of view as `depth`.
    specimen_tilts: torch.Tensor
        `(tilt, )` tilt angles of the specimen plane in degrees.
    tilt_axis_angle: float
        Tilt axis angle in degrees.

    Returns
    -------
    fraction: torch.Tensor
        `(tilt, )` fractions of the field of view.
    """
    shifts = tiltxcorr(images, specimen_tilts, tilt_axis_angle, preprocess=False)
    aligned = fourier_shift_image_2d(depth, shifts * depth.shape[-1] / images.shape[-1])
    references = specimen_tilts.abs().argsort(stable=True)[:N_REFERENCE_TILTS].tolist()
    fraction = depth.new_zeros(len(depth))
    for i in range(len(depth)):
        others = [j for j in references if j != i]
        expected = torch.stack(
            [
                _foreshorten(
                    aligned[j], specimen_tilts[j], specimen_tilts[i], tilt_axis_angle
                )
                for j in others
            ]
        ).quantile(0.5, dim=0)
        expected = F.max_pool2d(
            expected[None], 2 * EXPECTED_MARGIN + 1, stride=1, padding=EXPECTED_MARGIN
        )[0]
        foreign = (aligned[i] > DARK_DEPTH) & (expected < EXPECTED_DEPTH)
        fraction[i] = foreign.float().mean()
    return fraction


def _shift_between(
    pair: torch.Tensor, specimen_tilts: torch.Tensor, tilt_axis_angle: float
) -> float:
    """Length of the shift in pixels between two images, at the lower of their tilts."""
    low, high = specimen_tilts.abs().argsort(stable=True).tolist()
    stretched = apply_stretch_perpendicular_to_tilt_axis(
        pair[high],
        tilt_axis_angle=tilt_axis_angle,
        scale_factor=_cosine_ratio(specimen_tilts[low], specimen_tilts[high]),
    )
    correlation = calculate_cross_correlation(_taper(pair[low]), _taper(stretched))
    return float(get_shift_from_correlation_image(correlation).norm())


def _taper(image: torch.Tensor) -> torch.Tensor:
    tapered = taper_image_edges(image)
    return tapered - tapered.mean()


def _foreshorten(
    image: torch.Tensor,
    from_tilt: torch.Tensor,
    to_tilt: torch.Tensor,
    tilt_axis_angle: float,
) -> torch.Tensor:
    """Compress an `(h, w)` image to a higher tilt, extending what is at its edges."""
    h, w = image.shape
    padded = F.pad(image[None, None], (w, w, h, h), mode="replicate")[0, 0]
    compressed = apply_stretch_perpendicular_to_tilt_axis(
        padded,
        tilt_axis_angle=tilt_axis_angle,
        scale_factor=min(1.0, _cosine_ratio(to_tilt, from_tilt)),
    )
    return compressed[h:-h, w:-w]


def _cosine_ratio(numerator: torch.Tensor, denominator: torch.Tensor) -> float:
    return math.cos(math.radians(float(numerator))) / math.cos(
        math.radians(float(denominator))
    )
