import pytest
import torch
from torch_ctf import CTF, calculate_ctf_2d
from torch_fourier_filter.dose_weight import critical_exposure
from torch_grid_utils import fftfreq_norm

from torch_cryo_image_models import (
    Exposure,
    TiltSeries,
    extract_particle_images,
    whiten_tilt_images,
)

ANGLES, PIXEL, SIZE, BOX = [-40.0, 0.0, 40.0], 4.0, 256, 128
POINTS = torch.tensor([[250.0, 60.0, -50.0], [-250.0, -70.0, 30.0]])


def tilt_series(voltage=300.0, **kwargs):
    ctf = CTF(torch.tensor([1.5, 2.0, 2.5]), voltage, 2.7, 0.07, 0.0)
    shifts = torch.tensor([[7.0, -3.0], [0.0, 0.0], [-5.0, 9.0]])
    return TiltSeries(ANGLES, 5.0, shifts, ctf=ctf, **kwargs)


def ctf_at(defocus):
    return calculate_ctf_2d(
        defocus=defocus, astigmatism=0.0, astigmatism_angle=0.0, voltage=300.0,
        spherical_aberration=2.7, amplitude_contrast=0.07, phase_shift=0.0,
        pixel_size=PIXEL, image_shape=(SIZE, SIZE), rfft=True, fftshift=False,
    )  # fmt: skip


@pytest.mark.parametrize("local_shift", [0.0, 12.0])
def test_image_of_a_point_is_its_transfer_function(local_shift):
    """Each point is cut out centred, with the CTF of its own height."""
    ts = tilt_series(local_shifts_2d=lambda yx: torch.full_like(yx, local_shift))
    tilt = torch.deg2rad(ts.tilt_angles)
    k = torch.fft.fftfreq(SIZE)
    for z, y, x in POINTS.tolist():
        height = z * tilt.cos() - x * tilt.sin()
        yx = ts.project_points(torch.tensor([[z, y, x]]))[0] / PIXEL + SIZE // 2
        phase = k[:, None] * yx[:, 0, None, None]
        phase = phase + k[: SIZE // 2 + 1].abs() * yx[:, 1, None, None]
        dft = ctf_at(ts.ctf.defocus_um - 1e-4 * height)
        images = torch.fft.irfftn(dft * torch.exp(-2j * torch.pi * phase), dim=(1, 2))

        found = extract_particle_images(
            images, ts, torch.tensor([[z, y, x]]), BOX, 16.0, PIXEL
        )
        assert found.pixel_spacing == pytest.approx(PIXEL * BOX / found.box)
        assert found.pixel_spacing < 8.0 < 1.2 * found.pixel_spacing
        assert (found.transfer != 0).flatten(2).any(2).all()
        error = (found.dft * BOX - found.transfer).abs().max()
        assert error < 0.02 * found.transfer.abs().max()


def test_points_near_the_edge_have_no_weight():
    ts = tilt_series()
    edge = torch.tensor([[0.0, 0.0, 0.0], [0.0, SIZE // 2 * PIXEL, 0.0]])
    images = torch.randn(3, SIZE, SIZE)
    found = extract_particle_images(images, ts, edge, BOX, 16.0, PIXEL)
    assert (found.transfer != 0).flatten(1).any(1).tolist() == [True, False]


@pytest.mark.parametrize("voltage, damage", [(300.0, 1.0), (200.0, 1.25)])
def test_dose_at_the_middle_of_each_exposure(voltage, damage):
    exposures = [
        Exposure(pixel_spacing=1.0, n_frames=2, dose_per_frame=1.5, pre_exposure=d)
        for d in (60.0, 0.0, 30.0)
    ]
    images = torch.randn(3, SIZE, SIZE)
    with_dose, without = (
        extract_particle_images(
            images, tilt_series(voltage, exposures=e), POINTS, BOX, 16.0, PIXEL
        ).transfer
        for e in (exposures, None)
    )
    used = without.abs() > 0.1
    # the log of the dose filter is proportional to the dose at each frequency
    log = torch.where(used, with_dose / without, 1.0).log()
    ratio = (log[:, 0] / log[:, 1])[used[:, 0] & used[:, 1]]
    assert torch.allclose(ratio, torch.tensor(61.5 / 1.5), rtol=1e-3)
    box = with_dose.shape[-2]
    frequency = fftfreq_norm((box, box), rfft=True) * box / (PIXEL * BOX)
    expected = -61.5 * damage / (2 * critical_exposure(frequency))
    assert torch.allclose(log[0, 0][used[0, 0]], expected[used[0, 0]], rtol=1e-3)


def test_what_would_leave_nothing_is_an_error():
    images = torch.randn(3, SIZE, SIZE)
    with pytest.raises(ValueError, match="no detail between them"):
        extract_particle_images(
            images, tilt_series(), POINTS, BOX, 30.0, PIXEL, low_resolution=20.0
        )
    bare = TiltSeries(ANGLES, 5.0, torch.zeros(3, 2))
    with pytest.raises(ValueError, match="ctf is not set"):
        extract_particle_images(images, bare, POINTS, BOX, 16.0, PIXEL)


def test_whitened_images_have_flat_spectra():
    k = torch.fft.fftfreq(200)[:, None] ** 2 + torch.fft.rfftfreq(240) ** 2
    noise = torch.randn(2, 200, 240, generator=torch.Generator().manual_seed(0))
    coloured = torch.fft.irfftn(
        torch.fft.rfftn(noise, dim=(1, 2)) / (0.05 + k), dim=(1, 2)
    )
    images, filters = whiten_tilt_images(5 + 3 * coloured)
    power = torch.fft.rfftn(images, dim=(1, 2), norm="ortho").abs() ** 2
    for low, high in ((0.02, 0.1), (0.1, 0.3), (0.3, 0.5)):
        band = (k.sqrt() > low) & (k.sqrt() < high)
        assert torch.allclose(power[:, band].mean(1), torch.ones(2), atol=0.1)
    assert filters.shape == (2, 100)
