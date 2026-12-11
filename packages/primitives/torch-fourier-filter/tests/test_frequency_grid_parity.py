"""Filters built from broadcast 1D frequencies match the full-grid implementation."""

import einops
import pytest
import torch
from torch_grid_utils.fftfreq_grid import fftfreq_grid

from torch_fourier_filter.bandpass import bandpass_filter, bandpass_filter_hyptan
from torch_fourier_filter.envelopes import b_envelope
from torch_fourier_filter.utils import _fftfreq_norm

DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="MPS not available"
        ),
    ),
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA not available"
        ),
    ),
]
SHAPES = [(64, 64), (63, 65), (2, 1), (31, 34, 33), (32, 32, 32)]


def _old_bandpass_filter(low, high, falloff, image_shape, rfft, fftshift, device):
    """The previous implementation: full grid + boolean-mask indexing."""
    frequency_grid = fftfreq_grid(
        image_shape=image_shape, rfft=rfft, fftshift=fftshift, norm=True, device=device
    )
    band = torch.logical_and(frequency_grid > low, frequency_grid <= high)
    band_float = band.float()
    band_with_falloff = torch.logical_and(
        frequency_grid > low - falloff, frequency_grid <= high + falloff
    )
    falloff_mask = torch.logical_and(band_with_falloff, ~band)
    cutoffs = torch.tensor([low, high], dtype=torch.float32, device=device)
    cutoffs = einops.rearrange(cutoffs, pattern="cutoffs -> cutoffs 1")
    distance = torch.abs(frequency_grid[falloff_mask] - cutoffs)
    distance = einops.reduce(distance, "cutoffs b -> b", reduction="min")
    softened_values = torch.cos((distance / falloff) * (torch.pi / 2))
    band_float[falloff_mask] = softened_values
    return band_float


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rfft", [True, False])
@pytest.mark.parametrize("fftshift", [True, False])
def test_fftfreq_norm_matches_fftfreq_grid(device, shape, rfft, fftshift):
    expected = fftfreq_grid(
        image_shape=shape, rfft=rfft, fftshift=fftshift, norm=True, device=device
    )
    result = _fftfreq_norm(shape, rfft=rfft, fftshift=fftshift, device=device)
    assert result.shape == expected.shape
    assert result.device == expected.device
    assert torch.equal(result, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rfft", [True, False])
@pytest.mark.parametrize("fftshift", [True, False])
@pytest.mark.parametrize(
    ("low", "high", "falloff"),
    [(0.1, 0.3, 0.05), (0.0, 0.25, 0.0), (0.2, 1.0, 0.1), (0.05, 0.4, 0.2)],
)
def test_bandpass_filter_matches_old(device, shape, rfft, fftshift, low, high, falloff):
    expected = _old_bandpass_filter(low, high, falloff, shape, rfft, fftshift, device)
    result = bandpass_filter(low, high, falloff, shape, rfft, fftshift, device=device)
    assert result.dtype == expected.dtype
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", SHAPES)
def test_hyptan_matches_full_grid(device, shape):
    frequency_grid = fftfreq_grid(shape, rfft=True, norm=True, device=device)
    low, high, falloff = 0.1, 0.3, 0.5
    scale = falloff * (high - low)
    d = frequency_grid
    expected = 0.5 * (
        torch.tanh(torch.pi * (d + high) / scale)
        - torch.tanh(torch.pi * (d - high) / scale)
        - torch.tanh(torch.pi * (d + low) / scale)
        + torch.tanh(torch.pi * (d - low) / scale)
    )
    expected = expected / expected.max()
    result = bandpass_filter_hyptan(low, high, falloff, shape, True, False, device)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_b_envelope_value_and_gradient_match_full_grid(device):
    """The B-factor stays differentiable (torch-ctf-estimation fits it)."""
    shape, pixel_size = (48, 50), 1.3
    B = torch.tensor(80.0, device=device, requires_grad=True)
    result = b_envelope(B, shape, pixel_size, rfft=True, fftshift=False, device=device)
    (grad,) = torch.autograd.grad(result.sum(), B)

    B_ref = torch.tensor(80.0, device=device, requires_grad=True)
    frequency = fftfreq_grid(shape, rfft=True, norm=True, device=device) / pixel_size
    expected = torch.exp(-(B_ref * frequency**2) / 4)
    (grad_ref,) = torch.autograd.grad(expected.sum(), B_ref)

    assert torch.equal(result.detach(), expected.detach())
    torch.testing.assert_close(grad, grad_ref)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_bandpass_filter_mps_repeated_calls():
    """Regression: on MPS the old boolean-mask indexing intermittently raised

    ``RuntimeError: shape mismatch: value tensor of shape [...] cannot be
    broadcast to indexing result of shape [...]`` (the two masked selections
    disagreed in size). Repeated calls must all succeed and agree with the CPU.
    """
    shape = (256, 256, 256)
    expected = bandpass_filter(0.05, 0.3, 0.05, shape, True, False, device="cpu")
    for _ in range(25):
        result = bandpass_filter(0.05, 0.3, 0.05, shape, True, False, device="mps")
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=1e-5)
