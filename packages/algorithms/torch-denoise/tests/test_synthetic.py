"""End-to-end training on synthetic data with a known ground truth."""

import pytest
import torch
from torch_grid_utils import fftfreq_norm

from torch_denoise import (
    MissingWedgeConfig,
    Noise2NoiseConfig,
    TomogramCTF,
    denoise_image_2d,
    denoise_volume_3d,
    fill_missing_wedge_3d,
    train_missing_wedge_3d,
    train_noise2noise_2d,
    train_noise2noise_3d,
)
from torch_denoise._ctf import _transfer_function
from torch_denoise._wedge import _apply_fourier_filter, _measured_mask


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
        _apply_fourier_filter(half, measured)
        for half in _noisy_halves(truth, generator)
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
            [_apply_fourier_filter(v, ~measured).flatten() for v in (volume, truth)]
        )
        return float(torch.nn.functional.cosine_similarity(*in_wedge, dim=0))

    assert abs(wedge_correlation(a + b)) < 0.05
    assert wedge_correlation(filled) > 0.6


@pytest.mark.slow
def test_ctf_is_corrected_3d():
    """Amplitudes are restored around the first zero of the CTF, also in the wedge."""
    tilt_range = (-60, 50)
    ctf = TomogramCTF(pixel_spacing=5.0, defocus_um=5.5, phase_flipped=False)
    generator = torch.Generator().manual_seed(0)
    truth = _random_rods((48, 48, 64), n_rods=60, generator=generator)
    shape = tuple(truth.shape)
    measured = _measured_mask(shape, tilt_range)
    transfer = _transfer_function(shape, ctf, correct_below_first_peak=True)
    a, b = (
        _apply_fourier_filter(truth, transfer * measured)
        + _apply_fourier_filter(0.1 * noise, measured)
        for noise in torch.randn((2, *shape), generator=generator)
    )
    config = MissingWedgeConfig(
        patch_sidelength=24,
        batch_size=4,
        depth=2,
        base_channels=8,
        n_steps=300,
        validation_fraction=0,
    )
    model = train_missing_wedge_3d(a, b, tilt_range, config=config, ctf=ctf)
    average = (a + b) / 2
    corrected = sum(
        fill_missing_wedge_3d(half, model, tilt_range, ctf=ctf) / 2 for half in (a, b)
    )

    frequencies = fftfreq_norm(image_shape=shape, rfft=True)
    around_zero = (transfer.abs() < 0.3) & (frequencies > 0.1) & (frequencies < 0.2)

    def amplitude(volume, region):
        """Amplitude relative to the truth of what correlates with the truth."""
        x, t = (torch.fft.rfftn(v)[around_zero & region] for v in (volume, truth))
        return float((x * t.conj()).real.sum() / t.abs().square().sum())

    def correlation(volume):
        return float(torch.corrcoef(torch.stack([volume, truth]).flatten(1))[0, 1])

    assert amplitude(average, measured) < 0.02
    assert amplitude(corrected, measured) > 0.1
    assert amplitude(corrected, ~measured) > 0.1
    assert correlation(corrected) > correlation(average) + 0.2
