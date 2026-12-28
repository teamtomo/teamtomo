"""Cutting the images of particles out of a tilt series."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch_fourier_filter.dose_weight import critical_exposure
from torch_grid_utils import fftfreq_norm
from torch_subpixel_crop import subpixel_crop_2d

from torch_cryo_image_models.ctf import (
    calculate_ctf_at_defocus,
    calculate_defocus_at_points,
)
from torch_cryo_image_models.whitening import evaluate_radial

if TYPE_CHECKING:
    from torch_cryo_image_models.tilt_series import TiltSeries


@dataclass(frozen=True)
class ParticleImages:
    """Fourier transforms of the tilt images around each particle.

    The box is fixed in Angstroms, so cropping these arrays in Fourier space lowers
    their resolution and leaves the frequency of index `k` at `k / box_length`.

    Attributes
    ----------
    dft : torch.Tensor
        `(n, t, b, b // 2 + 1)` complex transforms with orthonormal scaling: noise
        that is white with unit variance in the images is so here too. The particle's
        origin is at the array origin.
    transfer : torch.Tensor
        `(n, t, b, b // 2 + 1)` real filter between a projection of the particle and
        its image: the CTF at the particle's position, dose and whitening. Zero
        outside the resolution range used.
    projections : torch.Tensor
        `(t, 3, 3)` matrices from tomogram to detector axes, zyx.
    pixel_spacing : float
        Angstroms per pixel of these images.
    """

    dft: torch.Tensor
    transfer: torch.Tensor
    projections: torch.Tensor
    pixel_spacing: float

    @property
    def box(self) -> int:
        """Side of the images in pixels."""
        return self.dft.shape[-2]

    def __len__(self) -> int:
        """Number of particles."""
        return len(self.dft)

    def __getitem__(self, index: torch.Tensor | slice) -> ParticleImages:
        """Select particles."""
        return replace(self, dft=self.dft[index], transfer=self.transfer[index])

    def band_pass(self, resolution: float, low_resolution: float) -> ParticleImages:
        """Leave out detail finer than one resolution or coarser than another.

        The result is sampled no finer than it needs.

        Parameters
        ----------
        resolution : float
            Finest detail to keep, in Angstroms.
        low_resolution : float
            Coarsest detail to keep, in Angstroms.
        """
        box_length = self.box * self.pixel_spacing
        box = min(self.box, 2 * int(-(-box_length // resolution)) + 2)
        frequency = fftfreq_norm((box, box), rfft=True, device=self.dft.device)
        frequency = frequency * box / box_length
        band = (frequency <= 1 / resolution) & (frequency >= 1 / low_resolution)
        # the Nyquist row and column stand for two frequencies at once
        band[box // 2] = False
        band[:, box // 2] = False
        return replace(
            self,
            dft=crop_rfft(self.dft, box) * band,
            transfer=crop_rfft(self.transfer, box) * band,
            pixel_spacing=box_length / box,
        )


def extract_particle_images(
    images: torch.Tensor,
    tilt_series: TiltSeries,
    positions: torch.Tensor,
    box: int,
    resolution: float,
    pixel_spacing: float,
    whitening: torch.Tensor | None = None,
    low_resolution: float = 400.0,
) -> ParticleImages:
    """Cut every particle out of every tilt image, up to `resolution`.

    The tilt series says where each particle is in each image, local shifts included,
    and what its CTF is there: the defocus follows the particle's height in each tilt.
    Tilts where a particle's box leaves the image get no weight.

    Parameters
    ----------
    images : torch.Tensor
        `(t, h, w)` tilt images, whitened if `whitening` is given.
    tilt_series : TiltSeries
        Its geometry, `ctf` and `exposures`, on the device of `images`. The parts of
        the CTF or dose that it does not have are left out of the transfer function.
    positions : torch.Tensor
        `(n, 3)` zyx positions in Angstroms relative to the tomogram centre.
    box : int
        Side of the crops in pixels of `images`.
    resolution : float
        Highest resolution to keep, in Angstroms. The result is sampled no finer than
        it needs.
    pixel_spacing : float
        Angstroms per pixel of `images`, which may be binned.
    whitening : torch.Tensor | None
        `(t, k)` filters from `whiten_tilt_images`.
    low_resolution : float
        Frequencies below 1 / `low_resolution` are left out.

    Returns
    -------
    ParticleImages
        The images and the transfer function of every particle in every tilt.
    """
    h, w = images.shape[-2:]
    centre = torch.tensor([h // 2, w // 2], device=images.device)
    yx = tilt_series.project_points(positions) / pixel_spacing + centre
    dft = subpixel_crop_2d(images, yx, box, return_rfft=True, decenter=True) / box
    inside = (yx >= box // 2) & (yx < torch.tensor([h, w], device=yx.device) - box // 2)
    defocus = None
    if tilt_series.ctf is not None:
        defocus = calculate_defocus_at_points(tilt_series, positions)
    transfer = inside.all(dim=-1)[..., None, None] * calculate_transfer_function(
        tilt_series, defocus, (box, box), pixel_spacing, whitening
    )

    projections = tilt_series.projection_matrices @ tilt_series.tomo2stage
    return ParticleImages(
        dft=dft,
        transfer=transfer,
        projections=projections[:, :3, :3].float(),
        pixel_spacing=pixel_spacing,
    ).band_pass(resolution, low_resolution)


def calculate_transfer_function(
    tilt_series: TiltSeries,
    defocus: torch.Tensor | None,
    image_shape: tuple[int, int],
    pixel_spacing: float,
    whitening: torch.Tensor | None = None,
) -> torch.Tensor:
    """What a projection of the sample is multiplied by to become its tilt image.

    The product of the CTF, the decay with dose and the whitening filter. The parts that
    the tilt series does not have are left out.

    Parameters
    ----------
    tilt_series : TiltSeries
        Its `ctf` and `exposures`.
    defocus : torch.Tensor | None
        `(n, t)` defocus in micrometres. Not used without a `ctf`.
    image_shape : tuple[int, int]
        `(h, w)` of the images in pixels.
    pixel_spacing : float
        Angstroms per pixel of the images.
    whitening : torch.Tensor | None
        `(t, k)` filters from `whiten_tilt_images`.

    Returns
    -------
    torch.Tensor
        Real filters that broadcast to `(n, t, h, w // 2 + 1)`.
    """
    frequency = fftfreq_norm(image_shape, rfft=True, device=tilt_series.device)
    out = frequency.new_ones(1, 1, *frequency.shape)
    if tilt_series.ctf is not None and defocus is not None:
        out = calculate_ctf_at_defocus(tilt_series, defocus, image_shape, pixel_spacing)
    if tilt_series.exposures is not None:
        # the dose at the middle of each exposure stands for all of it
        dose = [(e.pre_exposure + e.total_dose) / 2 for e in tilt_series.exposures]
        critical = critical_exposure(frequency / pixel_spacing)
        dose = torch.tensor(dose, dtype=torch.float32, device=frequency.device)
        out = out * torch.exp(-dose[:, None, None] / (2 * critical))
    if whitening is not None:
        out = out * evaluate_radial(whitening, frequency)
    return out


def crop_rfft(dft: torch.Tensor, size: int, ndim: int = 2) -> torch.Tensor:
    """Low frequencies of an rfft of equal sides, as a smaller rfft.

    Parameters
    ----------
    dft : torch.Tensor
        `(..., n, n // 2 + 1)` in 2D, `(..., n, n, n // 2 + 1)` in 3D, with the zero
        frequency first.
    size : int
        Side of the result.
    ndim : int
        Number of transformed dimensions.
    """
    n = dft.shape[-2]
    if size == n:
        return dft
    index = torch.fft.fftfreq(size, 1 / size).round().long() % n
    for dim in range(-ndim, -1):
        dft = dft.index_select(dim, index.to(dft.device))
    return dft[..., : size // 2 + 1]
