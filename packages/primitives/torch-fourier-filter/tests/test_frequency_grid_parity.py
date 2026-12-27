"""Filters built from broadcast 1D frequencies match the full-grid implementation."""

import einops
import pytest
import torch
from torch_grid_utils.fftfreq_grid import fftfreq_grid

from torch_fourier_filter.bandpass import bandpass_filter, bandpass_filter_hyptan
from torch_fourier_filter.envelopes import b_envelope


def _full_grid_norm(image_shape, rfft, fftshift=False):
    """|k| computed from the full ``(*shape, ndim)`` frequency grid."""
    grid = fftfreq_grid(image_shape, rfft=rfft, fftshift=fftshift)
    return einops.reduce(grid**2, "... freq -> ...", reduction="sum") ** 0.5


def _bandpass_filter_by_region(low, high, falloff, image_shape, rfft, fftshift):
    """Reference: the band and its falloff selected with boolean masks."""
    frequency_grid = _full_grid_norm(image_shape, rfft=rfft, fftshift=fftshift)
    band = torch.logical_and(frequency_grid > low, frequency_grid <= high)
    band_float = band.float()
    band_with_falloff = torch.logical_and(
        frequency_grid > low - falloff, frequency_grid <= high + falloff
    )
    falloff_mask = torch.logical_and(band_with_falloff, ~band)
    cutoffs = torch.tensor([low, high], dtype=torch.float32)
    cutoffs = einops.rearrange(cutoffs, pattern="cutoffs -> cutoffs 1")
    distance = torch.abs(frequency_grid[falloff_mask] - cutoffs)
    distance = einops.reduce(distance, "cutoffs b -> b", reduction="min")
    softened_values = torch.cos((distance / falloff) * (torch.pi / 2))
    band_float[falloff_mask] = softened_values
    return band_float


@pytest.mark.parametrize(
    ("shape", "rfft", "fftshift", "band"),
    [
        ((63, 65), True, False, (0.1, 0.3, 0.05)),
        ((31, 34, 33), False, True, (0.0, 0.25, 0.0)),
        ((64, 64), True, True, (0.2, 1.0, 0.1)),
        ((2, 1), False, False, (0.05, 0.4, 0.2)),
    ],
)
def test_bandpass_filter_matches_full_grid(shape, rfft, fftshift, band):
    expected = _bandpass_filter_by_region(*band, shape, rfft, fftshift)
    result = bandpass_filter(*band, shape, rfft, fftshift)
    assert result.dtype == expected.dtype
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize("shape", [(63, 65), (31, 34, 33)])
def test_hyptan_matches_full_grid(shape):
    d = _full_grid_norm(shape, rfft=True)
    low, high, falloff = 0.1, 0.3, 0.5
    scale = falloff * (high - low)
    expected = 0.5 * (
        torch.tanh(torch.pi * (d + high) / scale)
        - torch.tanh(torch.pi * (d - high) / scale)
        - torch.tanh(torch.pi * (d + low) / scale)
        + torch.tanh(torch.pi * (d - low) / scale)
    )
    expected = expected / expected.max()
    result = bandpass_filter_hyptan(low, high, falloff, shape, True, False)
    assert torch.equal(result, expected)


def test_b_envelope_value_and_gradient_match_full_grid():
    """The B-factor stays differentiable (torch-ctf-estimation fits it)."""
    shape, pixel_size = (48, 50), 1.3
    B = torch.tensor(80.0, requires_grad=True)
    result = b_envelope(B, shape, pixel_size, rfft=True, fftshift=False)
    (grad,) = torch.autograd.grad(result.sum(), B)

    B_ref = torch.tensor(80.0, requires_grad=True)
    frequency = _full_grid_norm(shape, rfft=True) / pixel_size
    expected = torch.exp(-(B_ref * frequency**2) / 4)
    (grad_ref,) = torch.autograd.grad(expected.sum(), B_ref)

    assert torch.equal(result.detach(), expected.detach())
    torch.testing.assert_close(grad, grad_ref)
