import pytest
import torch
from torch_cryo_image_models import ParticleImages
from torch_fourier_shell_correlation import fourier_shell_correlation
from torch_fourier_slice import (
    extract_central_slices_rfft_3d,
    prepare_volume_for_slicing,
)
from torch_grid_utils import coordinate_grid
from torch_so3 import uniform_grid_with_max_error

from ttts_particle_averaging import ParticleAverage

BOX, N_TILTS = 32, 9


@pytest.fixture(scope="module")
def data():
    """A map, and images of it through CTF-like filters that differ in every image."""
    torch.manual_seed(0)
    zyx = coordinate_grid((BOX,) * 3).float() - BOX // 2
    centres = torch.tensor([[0, 0, 0], [6, 0, 0], [0, 7, 0], [0, 7, 5], [-4, -5, 3.0]])
    volume = sum(torch.exp(-(zyx - c).square().sum(-1) / 6) for c in centres)
    rotations = uniform_grid_with_max_error(25.0).float()
    rotations = rotations[torch.randperm(len(rotations))[:60]]
    angles = torch.deg2rad(torch.linspace(-60, 60, N_TILTS))
    c, s, o = angles.cos(), angles.sin(), 0 * angles
    projections = torch.stack([c, o, -s, o, o + 1, o, s, o, c], -1).view(-1, 3, 3)
    poses = projections[None] @ rotations[:, None]
    slices = extract_central_slices_rfft_3d(
        prepare_volume_for_slicing(volume) / BOX,
        poses.reshape(-1, 3, 3).mT,
        output_shape=(BOX, BOX),
    ).view(60, N_TILTS, BOX, BOX // 2 + 1)
    k = torch.fft.fftfreq(BOX)[:, None] ** 2 + torch.fft.rfftfreq(BOX) ** 2
    defocus = 20 + 40 * torch.rand(60, N_TILTS, 1, 1)
    transfer = torch.sin(defocus * k + 0.1) * (k < 0.48**2)
    scale = torch.linspace(0.3, 1.7, N_TILTS)
    noise = torch.fft.rfftn(torch.randn(60, N_TILTS, BOX, BOX), dim=(-2, -1)) / BOX
    dft = slices * transfer * scale[:, None, None] + 0.02 * noise
    return volume, ParticleImages(dft, transfer, projections, 5.0), rotations, scale


def test_average_of_batches_recovers_the_map(data):
    volume, images, rotations, scale = data
    average = ParticleAverage(BOX)
    for batch in torch.arange(60).split(25):
        average.insert(images[batch], rotations[batch], scale)
    found = average.solve()
    # beyond shell 9 the map has less signal than the noise
    assert fourier_shell_correlation(found, volume)[1:10].min() > 0.98
    # contrast and scale are those of the map, whatever the CTF and tilt scales were
    slope = (found * volume).sum() / volume.square().sum()
    assert slope == pytest.approx(1, abs=0.05)


def test_fsc_filters_the_average(data):
    _, images, rotations, scale = data
    average = ParticleAverage(BOX)
    average.insert(images, rotations, scale)
    # smooth, because a sharp cut-off rings beyond the box
    fsc = torch.exp(-((torch.arange(BOX // 2 + 1) / 6) ** 4))
    power = torch.fft.rfftn(average.solve(fsc)).abs().square()
    unfiltered = torch.fft.rfftn(average.solve()).abs().square()
    k = torch.fft.fftfreq(BOX, 1 / BOX)
    r = (k[:, None, None] ** 2 + k[:, None] ** 2 + k[: BOX // 2 + 1] ** 2).sqrt()
    assert power[r > 11].sum() < 0.3 * unfiltered[r > 11].sum()
    assert power[r < 3].sum() == pytest.approx(unfiltered[r < 3].sum().item(), rel=0.05)


def test_images_must_have_the_box_of_the_average(data):
    _, images, rotations, scale = data
    small = images.band_pass(16.0, torch.inf)
    assert small.box < BOX
    with pytest.raises(ValueError, match="full resolution"):
        ParticleAverage(BOX).insert(small, rotations, scale)
