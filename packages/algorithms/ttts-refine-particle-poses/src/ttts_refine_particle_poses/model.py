"""Predicting the images of particles from a reference."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch_fourier_rescale import fourier_rescale_rfft_3d
from torch_fourier_slice import (
    extract_central_slices_rfft_3d,
    prepare_volume_for_slicing,
)

if TYPE_CHECKING:
    from torch_cryo_image_models import ParticleImages

PAD = 2


def prepare_reference(volume: torch.Tensor) -> torch.Tensor:
    """Transform a map once, for all the functions that take a `reference`.

    Parameters
    ----------
    volume : torch.Tensor
        `(b, b, b)` density centred on voxel `b // 2`, with the box and pixel spacing
        that the particles are extracted with.

    Returns
    -------
    torch.Tensor
        Transform of the padded map, scaled like `ParticleImages.dft`.
    """
    return prepare_volume_for_slicing(volume, pad_factor=PAD) / volume.shape[-1]


def predict_images(
    images: ParticleImages, reference: torch.Tensor, rotations: torch.Tensor
) -> torch.Tensor:
    """What the images should be, for one or more rotations of each particle.

    Parameters
    ----------
    images : ParticleImages
        The images to predict, for their projections and transfer functions.
    reference : torch.Tensor
        From `prepare_reference`.
    rotations : torch.Tensor
        `(n, r, 3, 3)` zyx rotations from the reference to the tomogram.

    Returns
    -------
    torch.Tensor
        `(n, r, t, b, b // 2 + 1)` transforms of the reference at the positions that
        the images were extracted at, before any signal scale.
    """
    n, r = rotations.shape[:2]
    t, b = len(images.projections), images.box
    poses = images.projections[None, None] @ rotations[:, :, None]
    slices = extract_central_slices_rfft_3d(
        crop_reference(reference, b),
        poses.reshape(-1, 3, 3).mT,
        output_shape=(b, b),
    )
    return slices.view(n, r, t, b, b // 2 + 1) * images.transfer[:, None]


def crop_reference(reference: torch.Tensor, box: int) -> torch.Tensor:
    """Lower the resolution of a padded reference to that of images of side `box`."""
    size = (len(reference),) * 3
    target = (PAD * box,) * 3
    return fourier_rescale_rfft_3d(reference, size, target, fftshift=False)


def tilt_scale_terms(
    images: ParticleImages, reference: torch.Tensor, rotations: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per particle and tilt `<X, M>` and `|M|^2` of data `X` and prediction `M`.

    Summing each over any set of images and dividing gives the least-squares signal
    scale shared by that set, so batches of particles can be added up. For one scale
    per tilt: `(cross.sum(0) / power.sum(0)).clamp(min=0)`.

    Parameters
    ----------
    images : ParticleImages
        Images of `n` particles, extracted at their current positions.
    reference : torch.Tensor
        From `prepare_reference`.
    rotations : torch.Tensor
        `(n, 3, 3)` current rotations.

    Returns
    -------
    cross, power : tuple[torch.Tensor, torch.Tensor]
        `(n, t)` each.
    """
    model = predict_images(images, reference, rotations[:, None])[:, 0]
    weights = hermitian_weights(images.box, model.device)
    cross = ((images.dft * model.conj()).real * weights).sum(dim=(-2, -1))
    return cross, (model.abs().square() * weights).sum(dim=(-2, -1))


def hermitian_weights(box: int, device: torch.device) -> torch.Tensor:
    """How many frequencies each rfft column stands for."""
    weights = torch.full((box // 2 + 1,), 2.0, device=device)
    weights[0] = 1.0
    return weights
