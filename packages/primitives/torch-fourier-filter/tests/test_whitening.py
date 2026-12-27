import warnings

import pytest
import torch
from torch_grid_utils import fftfreq_norm

from torch_fourier_filter.whitening import (
    power_spectral_density,
    whitening_filter,
)


def test_whitening_flattens_a_coloured_spectrum():
    shape = (128, 128)
    white = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    envelope = torch.exp(-3 * fftfreq_norm(shape, rfft=True))
    coloured = torch.fft.rfftn(white) * envelope

    def spread(dft):
        """Ratio of the largest to the smallest amplitude, up to Nyquist."""
        spectrum = power_spectral_density(dft, image_shape=shape, num_freq_bins=30)
        spectrum = spectrum[1:20]
        return spectrum.max() / spectrum.min()

    whitening = whitening_filter(coloured, image_shape=shape, num_freq_bins=30)
    assert spread(coloured) > 3
    assert spread(coloured * whitening) < 1.1

    # a filter for half the size has every other frequency of this one
    half_size = whitening_filter(
        coloured, image_shape=shape, num_freq_bins=30, output_shape=(64, 64)
    )
    torch.testing.assert_close(half_size, whitening[::2, ::2])


@pytest.mark.parametrize("shape", [(12, 16), (12, 17), (6, 12, 17)])
def test_whitening_uses_input_width(shape):
    """Full and half output layouts must sample the same physical frequencies."""
    image = torch.randn(shape)
    half = torch.fft.rfftn(image)
    dim = tuple(range(image.ndim))
    width = shape[-1]
    full_filter = whitening_filter(half, dim=dim, image_shape=shape, output_rfft=False)
    half_filter = whitening_filter(half, dim=dim, image_shape=shape)
    assert full_filter.shape == image.shape
    torch.testing.assert_close(half_filter, full_filter[..., : half.shape[-1]])
    with pytest.raises(ValueError, match="does not match"):
        power_spectral_density(half, dim=dim, image_shape=(*shape[:-1], width + 2))


def test_whitening_rfft_without_image_shape_raises():
    """An rfft width is ambiguous (16 and 17 both give 9 columns): raise."""
    half = torch.fft.rfftn(torch.randn(12, 17))
    with pytest.raises(ValueError, match="ambiguous"):
        power_spectral_density(half)
    with pytest.raises(ValueError, match="ambiguous"):
        whitening_filter(half)


def test_whitening_full_dft_needs_no_image_shape():
    """A full DFT has no width ambiguity, so no warning is raised."""
    dft = torch.fft.fftn(torch.randn(12, 17))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wf = whitening_filter(dft, rfft=False)
    assert wf.shape == dft.shape
