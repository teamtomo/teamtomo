"""Whitening of tilt images."""

import torch
from torch_grid_utils import fftfreq_norm

_FREQUENCY_MAX = 0.5 * 2**0.5  # corner of the transform, cycles per pixel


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
        cycles per pixel. `extract_particle_images` takes both.
    """
    h, w = images.shape[-2:]
    n_bins = min(200, min(h, w) // 2)  # wider than a frequency step: none is empty
    images = images - images.mean(dim=(-2, -1), keepdim=True)
    frequency = fftfreq_norm((h, w), rfft=True, device=images.device)
    shell = (frequency / _FREQUENCY_MAX * (n_bins - 1)).round().long().flatten()
    counts = torch.bincount(shell, minlength=n_bins).clamp(min=1)
    filters, whitened = [], []
    for image in images:
        dft = torch.fft.rfftn(image, norm="ortho")
        power = torch.zeros(n_bins, device=image.device).index_add_(
            0, shell, dft.abs().square().flatten()
        )
        power = power / counts
        power[0] = power[1]
        profile = power.clamp(min=power.median() * 1e-3).rsqrt()
        dft = dft * evaluate_radial(profile[None], frequency)[0]
        whitened.append(torch.fft.irfftn(dft, s=(h, w), norm="ortho"))
        filters.append(profile)
    return torch.stack(whitened), torch.stack(filters)


def evaluate_radial(profiles: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
    """Evaluate `(t, k)` radial profiles on a frequency grid by linear interpolation."""
    x = frequency / _FREQUENCY_MAX * (profiles.shape[-1] - 1)
    i = x.floor().long().clamp(max=profiles.shape[-1] - 2)
    f = x - i
    return profiles[:, i] * (1 - f) + profiles[:, i + 1] * f
