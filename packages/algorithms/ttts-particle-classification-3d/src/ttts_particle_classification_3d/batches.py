"""The particles to classify, a batch at a time."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch_cryo_image_models import ParticleImages


@dataclass(frozen=True)
class ParticleBatch:
    """Images of some particles of one tilt series, at their current poses.

    Attributes
    ----------
    images : ParticleImages
        From `torch_cryo_image_models.extract_particle_images`, up to the resolution to
        classify at. All batches must have the same box.
    rotations : torch.Tensor
        `(n, 3, 3)` zyx rotations from the reference to the tomogram.
    tilt_scale : torch.Tensor
        `(t,)` signal scale of each tilt image.
    index : torch.Tensor
        `(n,)` which particles these are, counted over all batches.
    series : int
        Which tilt series they come from: its images share their noise spectra.
    """

    images: ParticleImages
    rotations: torch.Tensor
    tilt_scale: torch.Tensor
    index: torch.Tensor
    series: int = 0

    def __len__(self) -> int:
        """Number of particles."""
        return len(self.rotations)

    def __getitem__(self, index: torch.Tensor) -> ParticleBatch:
        """Select particles by their place in the batch."""
        return replace(
            self,
            images=self.images[index],
            rotations=self.rotations[index],
            index=self.index[index],
        )

    def to(self, device: torch.device | str) -> ParticleBatch:
        """Move to a device.

        Parameters
        ----------
        device : torch.device | str
            Where to move the images, poses and signal scales.
        """
        images = self.images
        return replace(
            self,
            images=replace(
                images,
                dft=images.dft.to(device),
                transfer=images.transfer.to(device),
                projections=images.projections.to(device),
            ),
            rotations=self.rotations.to(device),
            tilt_scale=self.tilt_scale.to(device),
            index=self.index.to(device),
        )

    def moved(self, rotations: torch.Tensor, offsets: torch.Tensor) -> ParticleBatch:
        """Give the particles other poses.

        Parameters
        ----------
        rotations : torch.Tensor
            `(n, 3, 3)` new rotations.
        offsets : torch.Tensor
            `(n, 3)` zyx displacements in Angstroms from where the images were
            extracted, along the axes of the tomogram.
        """
        images = self.images
        yx = torch.einsum("tij,nj->nti", images.projections[:, 1:], offsets)
        yx = yx / images.pixel_spacing
        b, device = images.box, yx.device
        ky = torch.fft.fftfreq(b, device=device)[:, None]
        kx = torch.arange(b // 2 + 1, device=device) / b
        turns = yx[..., 0, None, None] * ky + yx[..., 1, None, None] * kx
        wave = torch.polar(torch.ones_like(turns), 2 * torch.pi * turns)
        return replace(
            self, images=replace(images, dft=images.dft * wave), rotations=rotations
        )
