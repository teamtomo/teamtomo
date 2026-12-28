"""Signal shared by two half exposures of the same image."""

from __future__ import annotations

import math

import torch
from torch_grid_utils import fftfreq_grid

PATCH_SIZE = 512
N_SECTORS = 24
FREQUENCY_BAND_ANGSTROMS = (100.0, 40.0)


def correlate_half_images(
    even: torch.Tensor, odd: torch.Tensor, pixel_spacing: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Correlate two half exposures at 100-40 Å, overall and by direction.

    Parameters
    ----------
    even: torch.Tensor
        `(h, w)` average of one half of the frames.
    odd: torch.Tensor
        `(h, w)` average of the other half.
    pixel_spacing: float
        Pixel spacing in Å.

    Returns
    -------
    correlation: torch.Tensor
        0-dim Fourier ring correlation of the band as a whole.
    harmonic: torch.Tensor
        0-dim complex amplitude of the part of the correlation that varies as
        `cos(2 * angle)`. Motion during the exposure removes signal along one
        direction, which gives a large amplitude.
    """
    patch_size = min(PATCH_SIZE, *even.shape)
    window = torch.hann_window(patch_size, device=even.device)
    window = window[:, None] * window
    cells, in_band = _band_cells(patch_size, pixel_spacing, even.device)
    dft_even, dft_odd = (
        torch.fft.rfft2(_patches(half, patch_size) * window)[:, in_band]
        for half in (even, odd)
    )
    spectra = torch.stack(
        [
            (dft_even * dft_odd.conj()).real.mean(dim=0),
            dft_even.abs().square().mean(dim=0),
            dft_odd.abs().square().mean(dim=0),
        ]
    )
    # rings and sectors are averaged first, so that a ring's weight does not depend
    # on how many Fourier components fall in it
    n_cells = int(cells.max()) + 1
    n_cells += -n_cells % N_SECTORS
    totals = spectra.new_zeros(3, n_cells).index_add_(1, cells, spectra)
    counts = torch.bincount(cells, minlength=n_cells).clamp(min=1)
    sectors = (totals / counts).reshape(3, -1, N_SECTORS).sum(dim=1)

    correlation = _correlation(sectors.sum(dim=-1))
    angles = (torch.arange(N_SECTORS, device=even.device) + 0.5) * math.pi / N_SECTORS
    phases = torch.polar(torch.ones_like(angles), -2 * angles)
    return correlation, 2 * (_correlation(sectors) * phases).mean()


def _correlation(sums: torch.Tensor) -> torch.Tensor:
    """Correlation from `(3, ...)` sums of the cross spectrum and both powers."""
    cross, power_even, power_odd = sums
    return cross / (power_even * power_odd).sqrt().clamp(min=1e-30)


def _patches(image: torch.Tensor, patch_size: int) -> torch.Tensor:
    """`(n, patch_size, patch_size)` patches with 50% overlap and zero mean."""
    step = patch_size // 2
    patches = image.unfold(0, patch_size, step).unfold(1, patch_size, step)
    patches = patches.reshape(-1, patch_size, patch_size)
    return patches - patches.mean(dim=(-2, -1), keepdim=True)


def _band_cells(
    patch_size: int, pixel_spacing: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ring and sector of each Fourier component in the band, as one index.

    Returns the `(n, )` indices `ring * N_SECTORS + sector` and the boolean rfft mask
    that picks the n components.
    """
    low, high = (1 / resolution for resolution in FREQUENCY_BAND_ANGSTROMS)
    frequencies = fftfreq_grid((patch_size, patch_size), rfft=True, device=device)
    fy, fx = frequencies.unbind(dim=-1)
    rings = (frequencies.norm(dim=-1) * patch_size).long()
    ring_frequencies = (rings + 0.5) / (patch_size * pixel_spacing)
    in_band = (ring_frequencies > low) & (ring_frequencies < high)
    # the fx = 0 column of an rfft holds both halves of each Friedel pair
    in_band &= (fx > 0) | (fy > 0)
    angles = torch.atan2(fy, fx) % math.pi
    sectors = (angles / math.pi * N_SECTORS).long().clamp(max=N_SECTORS - 1)
    first_ring = rings[in_band].min()
    return ((rings - first_ring) * N_SECTORS + sectors)[in_band], in_band
