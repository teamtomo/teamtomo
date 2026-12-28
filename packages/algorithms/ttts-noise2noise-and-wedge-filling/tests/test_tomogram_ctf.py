import pytest
import torch
from torch_ctf import calculate_ctf_1d
from torch_noise2noise_denoising import PatchPairs

from ttts_noise2noise_and_wedge_filling import MissingWedgeConfig, TomogramCTF
from ttts_noise2noise_and_wedge_filling._ctf import _transfer_function
from ttts_noise2noise_and_wedge_filling._loss import _MissingWedgeLoss, _rotate_each
from ttts_noise2noise_and_wedge_filling._wedge import (
    _apply_fourier_filter,
    _measured_mask,
)

FIRST_PEAK, FIRST_ZERO = 0.151, 0.216  # cycles/voxel, for the CTF below


def _ctf(phase_flipped):
    return TomogramCTF(pixel_spacing=6.5, defocus_um=4.5, phase_flipped=phase_flipped)


@pytest.mark.parametrize("n", [63, 64])
@pytest.mark.parametrize("phase_flipped", [True, False])
def test_transfer_function_is_the_ctf_beyond_its_first_peak(n, phase_flipped):
    """Along every axis, with the sign that keeps the contrast, and 1 below the peak."""
    ctf = -calculate_ctf_1d(
        defocus=4.5,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0,
        pixel_size=6.5,
        n_samples=n // 2 + 1,
        oversampling_factor=1,
        image_sidelength=n,
    )
    frequencies = torch.fft.rfftfreq(n)
    assert ctf[frequencies < FIRST_ZERO].min() > 0
    assert ctf[(frequencies > FIRST_ZERO) & (frequencies < 0.3)].max() < 0
    expected = torch.where(frequencies < FIRST_PEAK, 1.0, ctf)
    if phase_flipped:
        expected = expected.abs()
    transfer = _transfer_function((n, n, n), _ctf(phase_flipped))
    half = n // 2 + 1
    for along_axis in (transfer[:half, 0, 0], transfer[0, :half, 0], transfer[0, 0]):
        assert torch.allclose(along_axis, expected, atol=1e-4)


class _Oracle:
    """Stands in for the network: returns known answers and records its inputs."""

    def __init__(self, answers):
        self.answers = iter(answers)
        self.inputs = []

    def __call__(self, inputs):
        self.inputs.append(inputs)
        return next(self.answers)


def test_missing_wedge_loss_asks_for_the_signal_without_the_ctf():
    """The answer without the CTF costs nothing, whether phases were flipped or not."""
    n, tilt_range = 16, (-69, 45)
    ctfs = [_ctf(phase_flipped=True), _ctf(phase_flipped=False)]
    config = MissingWedgeConfig(patch_sidelength=n)
    loss_function = _MissingWedgeLoss(
        [tilt_range] * 2, ctfs, config, torch.device("cpu")
    )
    signal = torch.rand((2, 1, n, n, n))
    measured = _measured_mask((n, n, n), tilt_range)
    transfer = torch.stack([_transfer_function((n, n, n), ctf) for ctf in ctfs])
    transfer = transfer[:, None]
    data = _apply_fourier_filter(signal, transfer * measured)
    pairs = PatchPairs(data, data, torch.tensor([0, 1]))

    def loss(answer_filter):
        generator = torch.Generator().manual_seed(0)
        rotation_indices = torch.randint(20, (2,), generator=generator)
        rotated_signal = _rotate_each(signal, loss_function.rotations[rotation_indices])
        network = _Oracle(
            [signal, _apply_fourier_filter(rotated_signal, answer_filter)]
        )
        value = loss_function(network, pairs, torch.Generator().manual_seed(0))
        return float(value), rotated_signal, network.inputs

    value, rotated_signal, inputs = loss(answer_filter=1)
    assert value == pytest.approx(0, abs=1e-9)
    for network_input, volume in zip(inputs, (signal, rotated_signal), strict=True):
        expected = _apply_fourier_filter(volume, transfer.abs() * measured)
        assert torch.allclose(network_input, expected, atol=1e-5)
    assert loss(answer_filter=transfer.abs())[0] > 1e-3
