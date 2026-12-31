"""Averaging particles, weighted by the squared transfer function of each image."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch_fourier_slice import gridding_correction, insert_central_slices_rfft_3d
from torch_grid_utils import fftfreq_norm

if TYPE_CHECKING:
    from torch_cryo_image_models import ParticleImages

PAD = 2


class ParticleAverage:
    """The least-squares average of particles, built up from batches of their images.

    Particles of several tilt series can be added to the same average. For half-maps,
    make one average for each half-set.

    Parameters
    ----------
    box : int
        Side of the average in pixels, that of the images to insert.
    device : torch.device | str
        Device of the images to insert.
    """

    def __init__(self, box: int, device: torch.device | str = "cpu") -> None:
        self.box = box
        shape = (PAD * box, PAD * box, PAD * box // 2 + 1)
        self.data = torch.zeros(shape, dtype=torch.complex64, device=device)
        self.weights = torch.zeros(shape, device=device)

    def insert(
        self, images: ParticleImages, rotations: torch.Tensor, tilt_scale: torch.Tensor
    ) -> None:
        """Add the images of `n` particles.

        Parameters
        ----------
        images : ParticleImages
            From `extract_particle_images`, with a `resolution` of two pixels so that
            none of it is left out, and a very large `low_resolution`.
        rotations : torch.Tensor
            `(n, 3, 3)` zyx rotations from the average to the tomogram.
        tilt_scale : torch.Tensor
            `(t,)` or `(n, t)` signal scale of each tilt.
        """
        if images.box != self.box:
            raise ValueError(
                f"images have a box of {images.box} px, not {self.box}: extract them"
                " at the full resolution of the box"
            )
        transfer = images.transfer * tilt_scale[..., None, None]
        poses = images.projections[None] @ rotations[:, None]
        n = PAD * self.box
        data, weights = insert_central_slices_rfft_3d(
            (images.dft * transfer).flatten(0, 1),
            (n, n, n),
            poses.reshape(-1, 3, 3).mT,
            weights=transfer.square().flatten(0, 1),
        )
        self.data += data
        self.weights += weights

    def solve(self, fsc: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the average of what has been inserted.

        Parameters
        ----------
        fsc : torch.Tensor | None
            `(box // 2 + 1,)` FSC of the half-maps, for a Wiener filter. Without it the
            average is only kept from diverging where there is little data.

        Returns
        -------
        torch.Tensor
            `(box, box, box)` density centred on voxel `box // 2`.
        """
        n = PAD * self.box
        frequency = fftfreq_norm((n,) * 3, rfft=True, device=self.weights.device)
        shell = (frequency * self.box).round().long().clamp(max=self.box // 2)
        mean = _shell_mean(self.weights, shell, self.box // 2 + 1)
        if fsc is None:
            prior = 1e-2 * mean
        else:
            # data weight times signal power is the shell's signal-to-noise ratio
            f = fsc.to(mean).clamp(1e-3, 0.999)
            prior = mean * (1 - f) / f
        dft = self.data / (self.weights + prior[shell]).clamp(min=1e-12)
        dft = dft * (frequency <= 0.5)
        volume = torch.fft.fftshift(torch.fft.irfftn(dft, s=(n,) * 3)) * self.box
        lo = n // 2 - self.box // 2
        crop = slice(lo, lo + self.box)
        correction = gridding_correction(n, crop=self.box, device=volume.device)
        return volume[crop, crop, crop] / correction


def _shell_mean(x: torch.Tensor, shell: torch.Tensor, n: int) -> torch.Tensor:
    # on the CPU: millions of values into a few sums take seconds on a Metal GPU
    index = shell.flatten().cpu()
    total = torch.bincount(index, x.flatten().cpu().double(), minlength=n)
    return (
        (total / torch.bincount(index, minlength=n).clamp(min=1)).float().to(x.device)
    )
