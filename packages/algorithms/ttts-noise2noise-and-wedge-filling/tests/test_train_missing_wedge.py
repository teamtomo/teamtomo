"""Training, with the end-to-end checks on synthetic data with a known truth."""

import pytest
import torch
from torch_grid_utils import fftfreq_norm

from ttts_noise2noise_and_wedge_filling import (
    MissingWedgeConfig,
    MissingWedgeModel,
    fill_missing_wedge_3d,
    train_missing_wedge_3d,
)
from ttts_noise2noise_and_wedge_filling._ctf import _transfer_function
from ttts_noise2noise_and_wedge_filling._wedge import (
    _apply_fourier_filter,
    _edge_beams,
    _measured_mask,
)

TINY_CONFIG = MissingWedgeConfig(
    patch_sidelength=8,
    batch_size=4,
    n_steps=6,
    depth=2,
    base_channels=4,
    validation_fraction=0.25,
    validation_interval=3,
    n_validation_patches=8,
)
OPTIONS = {"pixel_spacing": 6.5, "phase_flipped": False}


def _noisy_halves(shape):
    signal = torch.rand(shape)
    return signal + torch.randn_like(signal), signal + torch.randn_like(signal)


@pytest.mark.parametrize("one_for_all", [True, False])
def test_training_reports_progress(make_tilt_series, one_for_all):
    a, b = _noisy_halves((2, 16, 16, 40))
    calls = []
    model = train_missing_wedge_3d(
        a,
        b,
        make_tilt_series()
        if one_for_all
        else [make_tilt_series(-60, 60), make_tilt_series(-69, 45)],
        **OPTIONS,
        config=TINY_CONFIG,
        callback=lambda *args: calls.append(args),
    )
    assert type(model) is MissingWedgeModel
    assert model.config == TINY_CONFIG
    assert [step for step, _, _ in calls] == [3, 6]


def test_training_on_a_sequence_counts_every_volume(make_tilt_series):
    """One tilt series per volume, also when tensors hold several of them."""
    a, b = _noisy_halves((2, 16, 16, 40))
    c, d = _noisy_halves((12, 18, 32))
    train_missing_wedge_3d(
        [a, c], [b, d], [make_tilt_series()] * 3, **OPTIONS, config=TINY_CONFIG
    )


def test_training_rejects_wrong_number_of_tilt_series(make_tilt_series):
    a, b = _noisy_halves((2, 16, 16, 40))
    with pytest.raises(ValueError, match="one tilt series"):
        train_missing_wedge_3d(
            a, b, [make_tilt_series()] * 3, **OPTIONS, config=TINY_CONFIG
        )


def test_training_is_deterministic_given_seed(make_tilt_series):
    a, b = _noisy_halves((16, 16, 40))
    states = [
        train_missing_wedge_3d(
            a, b, make_tilt_series(), **OPTIONS, config=TINY_CONFIG
        ).network.state_dict()
        for _ in range(2)
    ]
    assert all(torch.equal(states[0][name], states[1][name]) for name in states[0])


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


def _train_on_rods(tilt_series, pixel_spacing, noise_std):
    """The truth, the average of its noisy halves and what a network makes of them."""
    options = {"pixel_spacing": pixel_spacing, "phase_flipped": False}
    generator = torch.Generator().manual_seed(0)
    truth = _random_rods((48, 48, 64), n_rods=60, generator=generator)
    shape = tuple(truth.shape)
    measured = _measured_mask(shape, _edge_beams(tilt_series))
    transfer = _transfer_function(shape, tilt_series, **options)
    data = _apply_fourier_filter(truth, transfer)
    halves = [
        _apply_fourier_filter(data + noise_std * noise, measured)
        for noise in torch.randn((2, *shape), generator=generator)
    ]
    config = MissingWedgeConfig(
        patch_sidelength=24,
        batch_size=4,
        depth=2,
        base_channels=8,
        n_steps=300,
        validation_fraction=0,
    )
    model = train_missing_wedge_3d(*halves, tilt_series, **options, config=config)
    filled = sum(
        fill_missing_wedge_3d(half, model, tilt_series, **options) for half in halves
    )
    return truth, sum(halves) / 2, filled / 2, measured, transfer


@pytest.mark.slow
def test_missing_wedge_is_filled(make_tilt_series):
    """Signal is recovered at frequencies which the input doesn't hold."""
    truth, average, filled, measured, _ = _train_on_rods(
        make_tilt_series(-60, 50), pixel_spacing=6.5, noise_std=1.0
    )

    def wedge_correlation(volume):
        in_wedge = torch.stack(
            [_apply_fourier_filter(v, ~measured).flatten() for v in (volume, truth)]
        )
        return float(torch.nn.functional.cosine_similarity(*in_wedge, dim=0))

    assert abs(wedge_correlation(average)) < 0.05
    assert wedge_correlation(filled) > 0.6


@pytest.mark.slow
def test_ctf_is_corrected(make_tilt_series):
    """Amplitudes are restored around the first zero of the CTF, also in the wedge."""
    truth, average, corrected, measured, transfer = _train_on_rods(
        make_tilt_series(-60, 50, defocus_um=5.5), pixel_spacing=5.0, noise_std=0.1
    )
    frequencies = fftfreq_norm(image_shape=tuple(truth.shape), rfft=True)
    around_zero = (transfer.abs() < 0.3) & (frequencies < 0.2)

    def amplitude(volume, region):
        """Amplitude relative to the truth of what correlates with the truth."""
        x, t = (torch.fft.rfftn(v)[around_zero & region] for v in (volume, truth))
        return float((x * t.conj()).real.sum() / t.abs().square().sum())

    assert amplitude(average, measured) < 0.02
    assert amplitude(corrected, measured) > 0.1
    assert amplitude(corrected, ~measured) > 0.1
