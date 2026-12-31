"""Whitening of tilt images."""

import torch
from torch_fourier_filter.utils import curve_1dim_to_ndim
from torch_fourier_filter.whitening import power_spectral_density
from torch_grid_utils import fftfreq_norm


def whiten_tilt_images(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten the radial power spectrum of each image to unit variance.

    Parameters
    ----------
    images : torch.Tensor
        `(t, h, w)` tilt images.

    Returns
    -------
    images, filters : tuple[torch.Tensor, torch.Tensor]
        `(t, h, w)` images whose noise is white with unit variance, and the
        `(t, k)` filters that did it, linearly spaced from 0 to `0.5 * sqrt(2)`
        cycles per pixel. `extract_particle_images` takes both. A blank image stays
        zero and so is its filter, which gives that tilt no weight.
    """
    h, w = images.shape[-2:]
    n_bins = min(200, min(h, w) // 2)  # wider than a frequency step: none is empty
    images = images - images.mean(dim=(-2, -1), keepdim=True)
    frequency = fftfreq_norm((h, w), rfft=True, device=images.device)
    filters, whitened = [], []
    for image in images:
        dft = torch.fft.rfftn(image, norm="ortho")
        amplitude = power_spectral_density(
            dft, num_freq_bins=n_bins, image_shape=(h, w)
        )
        amplitude[0] = amplitude[1]
        least = amplitude.median() * 1e-3**0.5
        profile = torch.where(least > 0, 1 / amplitude.clamp(min=least), 0.0)
        dft = dft * curve_1dim_to_ndim(
            profile, whitening_frequencies(profile), frequency
        )
        whitened.append(torch.fft.irfftn(dft, s=(h, w), norm="ortho"))
        filters.append(profile)
    return torch.stack(whitened), torch.stack(filters)


def whitening_frequencies(filters: torch.Tensor) -> torch.Tensor:
    """Cycles per pixel of the `k` values of `(..., k)` whitening filters."""
    corner = 0.5 * 2**0.5
    return torch.linspace(0, corner, filters.shape[-1], device=filters.device)
