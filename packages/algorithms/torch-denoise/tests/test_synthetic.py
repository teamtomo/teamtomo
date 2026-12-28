"""End-to-end training on synthetic data with a known ground truth."""

import pytest
import torch
from torch_grid_utils import fftfreq_norm

from torch_denoise import (
    MissingWedgeConfig,
    Noise2NoiseConfig,
    denoise_image_2d,
    denoise_volume_3d,
    fill_missing_wedge_3d,
    train_missing_wedge_3d,
    train_noise2noise_2d,
    train_noise2noise_3d,
)
from torch_denoise._wedge import _apply_fourier_mask, _measured_mask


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


def _random_rods(shape, n_rods, generator):
    """Randomly placed and oriented Gaussian rods with unit standard deviation."""
    axes = [torch.arange(length, dtype=torch.float32) for length in shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    rods = torch.zeros(shape)
    for _ in range(n_rods):
        center = torch.rand(3, generator=generator) * torch.tensor(shape)
        orientation, _ = torch.linalg.qr(torch.randn((3, 3), generator=generator))
        offsets = (grid - center) @ orientation / torch.tensor([1.5, 1.5, 5.0])
        rods += torch.exp(-0.5 * torch.sum(offsets**2, dim=-1))
    return (rods - rods.mean()) / rods.std()


@pytest.mark.slow
def test_missing_wedge_is_filled_3d():
    """Signal is recovered at frequencies which the input doesn't hold."""
    tilt_range = (-60, 50)
    generator = torch.Generator().manual_seed(0)
    truth = _random_rods((48, 48, 64), n_rods=60, generator=generator)
    measured = _measured_mask(tuple(truth.shape), tilt_range)
    a, b = (
        _apply_fourier_mask(half, measured) for half in _noisy_halves(truth, generator)
    )
    config = MissingWedgeConfig(
        patch_sidelength=24,
        batch_size=4,
        depth=2,
        base_channels=8,
        n_steps=300,
        validation_fraction=0,
    )
    model = train_missing_wedge_3d(a, b, tilt_range, config=config)
    filled = sum(
        fill_missing_wedge_3d(half, model, tilt_range=tilt_range) for half in (a, b)
    )

    def wedge_correlation(volume):
        in_wedge = torch.stack(
            [_apply_fourier_mask(v, ~measured).flatten() for v in (volume, truth)]
        )
        return float(torch.nn.functional.cosine_similarity(*in_wedge, dim=0))

    assert abs(wedge_correlation(a + b)) < 0.05
    assert wedge_correlation(filled) > 0.6
