"""Tests for dft_utils (rotational averaging)."""

import pytest
import torch
from torch_grid_utils import fftfreq_norm

from torch_fourier_filter.dft_utils import (
    rotational_average_dft_2d,
    rotational_average_dft_3d,
)


@pytest.mark.parametrize("rfft", [True, False])
@pytest.mark.parametrize(
    ("image_shape", "sidelength"),
    [((20, 20), 20), ((21, 21), 21), ((21, 32), 21), ((32, 21), 21)],
)
def test_rotational_average_dft_2d_bins_are_dft_sample_frequencies(
    image_shape, sidelength, rfft
):
    """Shells sit at k / n for the smallest dimension n, ending at (n // 2) / n."""
    dft = fftfreq_norm(image_shape, rfft=rfft)
    average, bins = rotational_average_dft_2d(dft, image_shape=image_shape, rfft=rfft)
    assert torch.allclose(bins, torch.fft.rfftfreq(sidelength), atol=1e-6)
    # the mean |k| in each shell is close to the shell center
    assert torch.allclose(average[1:], bins[1:], atol=0.3 / sidelength)


@pytest.mark.parametrize("rfft", [True, False])
@pytest.mark.parametrize("n", [20, 21])
def test_rotational_average_dft_3d_bins_are_dft_sample_frequencies(n, rfft):
    image_shape = (n, n, n)
    dft = fftfreq_norm(image_shape, rfft=rfft)
    average, bins = rotational_average_dft_3d(dft, image_shape=image_shape, rfft=rfft)
    assert torch.allclose(bins, torch.fft.rfftfreq(n), atol=1e-6)
    assert torch.allclose(average[1:], bins[1:], atol=0.3 / n)


@pytest.mark.parametrize("rfft", [True, False])
@pytest.mark.parametrize("n", [20, 21])
def test_rotational_average_dft_2d_on_axis_samples_keep_their_shell(n, rfft):
    """Samples on the kx axis at k / n are averaged into shell k, at either parity."""
    image_shape = (n, n)
    dft = fftfreq_norm(image_shape, rfft=rfft)
    average_2d, bins_2d = rotational_average_dft_2d(
        dft, image_shape=image_shape, rfft=rfft, return_1d_average=False
    )
    on_axis = torch.arange(n // 2 + 1)
    assert torch.allclose(bins_2d[0, on_axis], torch.fft.rfftfreq(n), atol=1e-6)
    assert torch.allclose(average_2d[0, on_axis], dft[0, on_axis], atol=0.3 / n)
