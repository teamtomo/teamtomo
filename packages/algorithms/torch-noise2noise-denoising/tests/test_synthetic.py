"""End-to-end training on synthetic data with a known ground truth."""

import pytest
import torch
from torch_grid_utils import fftfreq_norm

from torch_noise2noise_denoising import (
    Noise2NoiseConfig,
    denoise_image_2d,
    denoise_volume_3d,
    train_noise2noise_2d,
    train_noise2noise_3d,
)


def _smooth_signal(shape, generator):
    """Low-pass filtered white noise with unit standard deviation."""
    noise = torch.randn(shape, generator=generator)
    frequencies = fftfreq_norm(image_shape=shape, rfft=True)
    spectrum = torch.fft.rfftn(noise) * torch.exp(-((frequencies / 0.08) ** 2))
    signal = torch.fft.irfftn(spectrum, s=shape)
    return signal / signal.std()


def _noisy_halves(signal, generator):
    return (
        signal + torch.randn(signal.shape, generator=generator),
        signal + torch.randn(signal.shape, generator=generator),
    )


@pytest.mark.slow
def test_noise2noise_2d_beats_averaging_halves():
    generator = torch.Generator().manual_seed(0)
    truth = _smooth_signal((4, 128, 128), generator)
    a, b = _noisy_halves(truth, generator)
    config = Noise2NoiseConfig(
        patch_sidelength=32,
        depth=2,
        base_channels=16,
        n_steps=400,
        validation_fraction=0.25,
        validation_interval=100,
    )
    model = train_noise2noise_2d(a, b, config=config)
    denoised = (denoise_image_2d(a, model) + denoise_image_2d(b, model)) / 2

    baseline_error = torch.mean(((a + b) / 2 - truth) ** 2)
    denoised_error = torch.mean((denoised - truth) ** 2)
    assert denoised_error < 0.5 * baseline_error


@pytest.mark.slow
def test_noise2noise_3d_beats_averaging_halves():
    generator = torch.Generator().manual_seed(0)
    truth = _smooth_signal((32, 64, 64), generator)
    a, b = _noisy_halves(truth, generator)
    config = Noise2NoiseConfig(
        patch_sidelength=16,
        depth=2,
        base_channels=8,
        n_steps=300,
        validation_fraction=0.25,
        validation_interval=100,
    )
    model = train_noise2noise_3d(a, b, config=config)
    denoised = (denoise_volume_3d(a, model) + denoise_volume_3d(b, model)) / 2

    baseline_error = torch.mean(((a + b) / 2 - truth) ** 2)
    denoised_error = torch.mean((denoised - truth) ** 2)
    assert denoised_error < 0.5 * baseline_error
