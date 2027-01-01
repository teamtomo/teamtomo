import pytest
import torch
from torch_cryo_image_models import calculate_ctf_at_points
from torch_ctf import calculate_ctf_1d
from torch_fourier_slice import project_3d_to_2d
from torch_grid_utils import fftfreq_norm
from torch_noise2noise import PatchPairs
from torch_reconstruct_tomogram import reconstruct_subvolume

from ttts_noise2noise_and_wedge_filling import MissingWedgeConfig
from ttts_noise2noise_and_wedge_filling._ctf import _transfer_function
from ttts_noise2noise_and_wedge_filling._loss import _MissingWedgeLoss, _rotate_each
from ttts_noise2noise_and_wedge_filling._wedge import (
    _apply_fourier_filter,
    _edge_beams,
    _measured_mask,
)

PIXEL_SPACING, DEFOCUS_UM = 6.5, 4.5
FIRST_PEAK, FIRST_ZERO = 0.151, 0.216  # cycles/voxel, for this pixel size and defocus


@pytest.mark.parametrize("n", [63, 64])
@pytest.mark.parametrize("phase_flipped", [True, False])
def test_transfer_function_is_the_ctf_beyond_its_first_peak(
    make_tilt_series, n, phase_flipped
):
    """Along every axis, with the sign that keeps the contrast, and 1 below the peak."""
    ctf = -calculate_ctf_1d(
        defocus=DEFOCUS_UM,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0,
        pixel_size=PIXEL_SPACING,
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
    transfer = _transfer_function(
        (n, n, n), make_tilt_series(), PIXEL_SPACING, phase_flipped
    )
    half = n // 2 + 1
    for along_axis in (transfer[:half, 0, 0], transfer[0, :half, 0], transfer[0, 0]):
        assert torch.allclose(along_axis, expected, atol=1e-4)


def test_transfer_function_takes_the_mean_defocus_at_the_tomogram_centre(
    make_tilt_series,
):
    """Not at the stage origin, which can be at another height."""
    expected = _transfer_function((32, 32, 32), make_tilt_series(), 6.5, False)
    # the tomogram centre is 2000 Å below the stage origin when it is not tilted
    stage2tomo = torch.eye(4)
    stage2tomo[0, 3] = 2000
    tilt_series = make_tilt_series(stage2tomo=stage2tomo)
    deeper = 0.2 * torch.cos(torch.deg2rad(tilt_series.tilt_angles))
    tilt_series.ctf.defocus_um = DEFOCUS_UM - deeper + torch.linspace(-0.3, 0.3, 41)
    transfer = _transfer_function((32, 32, 32), tilt_series, 6.5, False)
    assert torch.allclose(transfer, expected, atol=1e-4)


def test_transfer_function_needs_an_underfocused_ctf(make_tilt_series):
    with pytest.raises(ValueError, match="mean defocus"):
        _transfer_function((8, 8, 8), make_tilt_series(defocus_um=-3.0), 6.5, False)
    tilt_series = make_tilt_series()
    tilt_series.ctf = None
    with pytest.raises(ValueError, match="CTF"):
        _transfer_function((8, 8, 8), tilt_series, 6.5, False)


@pytest.mark.parametrize("ctf_weighting", [True, False])
def test_phases_are_flipped_in_ctf_weighted_reconstructions(
    make_tilt_series, ctf_weighting
):
    """The transfer function has the signs of what a reconstruction holds."""
    n = 64
    tilt_series = make_tilt_series(pixel_spacing=PIXEL_SPACING)
    truth = torch.randn((n, n, n), generator=torch.Generator().manual_seed(0))
    projections = project_3d_to_2d(
        truth, tilt_series.projection_matrices[:, :3, :3], pad_factor=1
    )
    centre = torch.zeros((1, 3))
    ctfs = calculate_ctf_at_points(tilt_series, centre, (n, n), PIXEL_SPACING)[0]
    volume = reconstruct_subvolume(
        tilt_series,
        centre[0],
        sidelength=n,
        images=torch.fft.irfft2(torch.fft.rfft2(projections) * ctfs, s=(n, n)),
        preprocess=False,
        edge_taper=0,
        ctf_weighting=ctf_weighting,
    )
    transfer = _transfer_function(
        (n, n, n), tilt_series, PIXEL_SPACING, phase_flipped=ctf_weighting
    )
    x, t = torch.fft.rfftn(volume), torch.fft.rfftn(truth)
    frequencies = fftfreq_norm((n, n, n), rfft=True)

    def contrast(low, high):
        shell = (frequencies > low) & (frequencies < high)
        transferred = float((x * t.conj()).real[shell].sum())
        return transferred * float(transfer[shell].sum())

    before, after = contrast(0.1, 0.19), contrast(0.25, 0.28)
    assert before * after > 0
    # dense features are dark in images and bright after weighting by the CTF
    assert (before > 0) == ctf_weighting


class _Oracle:
    """Stands in for the network: returns known answers and records its inputs."""

    def __init__(self, answers):
        self.answers = iter(answers)
        self.inputs = []

    def __call__(self, inputs):
        self.inputs.append(inputs)
        return next(self.answers)


@pytest.mark.parametrize("phase_flipped", [True, False])
def test_missing_wedge_loss_asks_for_the_signal_without_the_ctf(
    make_tilt_series, phase_flipped
):
    """The answer without the CTF costs nothing, whether phases were flipped or not."""
    n = 16
    shape = (n, n, n)
    tilt_series = [make_tilt_series(-69, 45, defocus_um=d) for d in (4.5, 3.5)]
    loss_function = _MissingWedgeLoss(
        tilt_series,
        PIXEL_SPACING,
        phase_flipped,
        MissingWedgeConfig(patch_sidelength=n),
        torch.device("cpu"),
    )
    signal = torch.rand((2, 1, n, n, n))
    measured = _measured_mask(shape, _edge_beams(tilt_series[0]))
    transfer = torch.stack(
        [
            _transfer_function(shape, series, PIXEL_SPACING, phase_flipped)
            for series in tilt_series
        ]
    )[:, None]
    assert (transfer.min() < 0) == (not phase_flipped)
    data = _apply_fourier_filter(signal, transfer * measured)
    pairs = PatchPairs(data, data, torch.tensor([0, 1]), torch.eye(3).expand(2, 3, 3))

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
