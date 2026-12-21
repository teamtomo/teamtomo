"""Tests for multislice through a tilted specimen."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch_affine_utils.transforms_3d import Ry, Rz, T
from torch_ctf import calculate_ctf_2d
from torch_grid_utils import dft_center
from torch_scattering import interaction_parameter, multislice
from torch_transform_image import affine_transform_image_3d

from torch_simulate_image import tilted_multislice

PIXEL_SIZE = 2.0
VOLTAGE = 300.0


@pytest.fixture
def specimen() -> torch.Tensor:
    """Random blobs of a few volts, with vacuum around them."""
    generator = torch.Generator().manual_seed(0)
    volume = torch.zeros(24, 32, 32)
    volume[8:16, 10:22, 10:22] = 5 * torch.rand(8, 12, 12, generator=generator)
    return volume


def _tilt_in_box(
    volume: torch.Tensor, tilt: float, detector_rotation: float = 0.0
) -> torch.Tensor:
    """Resample the volume tilted inside its own box: the reference route."""
    centre = dft_center(volume.shape, rfft=False, fftshift=True)
    rotation = Rz(detector_rotation) @ Ry(tilt)
    matrix = torch.inverse(T(centre) @ rotation @ T(-centre))
    return affine_transform_image_3d(volume, matrices=matrix, interpolation="trilinear")


def _image(wave: torch.Tensor, defocus_um: float) -> torch.Tensor:
    ctf = calculate_ctf_2d(
        defocus=defocus_um,
        astigmatism=0.0,
        astigmatism_angle=0.0,
        voltage=VOLTAGE,
        spherical_aberration=2.7,
        amplitude_contrast=0.0,
        phase_shift=0.0,
        pixel_size=PIXEL_SIZE,
        image_shape=tuple(wave.shape),
        rfft=False,
        fftshift=False,
        return_complex_ctf=True,
    )
    return torch.fft.ifft2(torch.fft.fft2(wave) * ctf).abs() ** 2


def test_zero_tilt_is_multislice(specimen):
    wave, exit_z = tilted_multislice(specimen, 0.0, PIXEL_SIZE, VOLTAGE, padding=0)
    expected = multislice(specimen, pixel_size=PIXEL_SIZE, voltage=VOLTAGE)
    assert torch.allclose(wave, expected, atol=1e-5)
    # one slice past the last of 24, counted from the centre slice 12
    assert exit_z == 12 * PIXEL_SIZE


@pytest.mark.parametrize(
    ("tilt", "detector_rotation"), [(-60.0, 0.0), (0.0, 20.0), (25.0, -30.0)]
)
def test_point_lands_where_the_stage_geometry_puts_it(tilt, detector_rotation):
    """A blob at zyx offset v from the centre images at the yx of
    ``Rz(detector_rotation) @ Ry(tilt) @ v``; points on y stay on y."""
    n, offset = 32, torch.tensor([4.0, 6.0, -5.0])
    grid = torch.stack(
        torch.meshgrid(*[torch.arange(n, dtype=torch.float32)] * 3, indexing="ij"),
        dim=-1,
    )
    distance_squared = ((grid - (n // 2 + offset)) ** 2).sum(dim=-1)
    blob = 5 * torch.exp(-distance_squared / (2 * 1.5**2))

    wave, _ = tilted_multislice(
        blob, tilt, PIXEL_SIZE, VOLTAGE, detector_rotation_deg=detector_rotation
    )
    peak = torch.tensor(divmod(wave.angle().argmax().item(), n), dtype=torch.float32)
    rotation = (Rz(detector_rotation) @ Ry(tilt))[:3, :3]
    expected = n // 2 + (rotation @ offset)[1:]
    assert torch.allclose(peak, expected, atol=1.0)


@pytest.mark.parametrize(("tilt", "detector_rotation"), [(30.0, 0.0), (-45.0, 10.0)])
def test_matches_tilting_in_the_box_when_nothing_clips(
    specimen, tilt, detector_rotation
):
    """With the specimen well inside the box, both routes see the same slices."""
    wave, exit_z = tilted_multislice(
        specimen,
        tilt,
        PIXEL_SIZE,
        VOLTAGE,
        detector_rotation_deg=detector_rotation,
        padding=0,
    )
    tilted = _tilt_in_box(specimen, tilt, detector_rotation)
    expected = multislice(tilted, pixel_size=PIXEL_SIZE, voltage=VOLTAGE)
    expected_exit_z = (specimen.shape[0] - specimen.shape[0] // 2) * PIXEL_SIZE
    # compare images focused on the same plane, the volume centre
    image = _image(wave, 1.0 + exit_z / 1e4)
    expected_image = _image(expected, 1.0 + expected_exit_z / 1e4)
    assert torch.allclose(image, expected_image, atol=2e-3)


@pytest.mark.parametrize("tilt", [0.0, 40.0])
def test_exit_plane_keeps_centre_defocus(specimen, tilt):
    """Vacuum above and below moves the exit plane, not the image at the
    centre-referenced defocus."""
    padded = F.pad(specimen, (0, 0, 0, 0, 10, 10))
    wave, exit_z = tilted_multislice(specimen, tilt, PIXEL_SIZE, VOLTAGE)
    wave_padded, exit_z_padded = tilted_multislice(padded, tilt, PIXEL_SIZE, VOLTAGE)
    assert exit_z_padded > exit_z
    image = _image(wave, 1.5 + exit_z / 1e4)
    image_padded = _image(wave_padded, 1.5 + exit_z_padded / 1e4)
    assert torch.allclose(image, image_padded, atol=1e-4)


@pytest.mark.parametrize("tilt", [-60.0, 35.0])
def test_tilted_slab_gives_uniform_phase(tilt):
    """A uniform layer gains phase over its tilted path, 1 / cos(tilt) times
    the untilted phase, equally at every pixel, edges included; tilting
    inside the box cuts that path short."""
    potential, depth = 4.0, 16
    slab = torch.full((depth, 32, 32), potential)
    untilted_phase = interaction_parameter(VOLTAGE) * potential * depth * PIXEL_SIZE

    wave, _ = tilted_multislice(slab, tilt, PIXEL_SIZE, VOLTAGE, fill_value=potential)
    expected_phase = untilted_phase / math.cos(math.radians(tilt))
    assert torch.allclose(wave.angle(), torch.full((32, 32), expected_phase), rtol=2e-3)
    assert torch.allclose(wave.abs(), torch.ones(32, 32), atol=2e-3)

    in_box = _tilt_in_box(slab - potential, tilt) + potential
    clipped = multislice(in_box, PIXEL_SIZE, VOLTAGE)
    assert clipped.angle().mean() < 0.9 * expected_phase


def test_padding_matches_periodic_result_away_from_the_edges(specimen):
    wave, _ = tilted_multislice(specimen, 30.0, PIXEL_SIZE, VOLTAGE, padding=0)
    padded, _ = tilted_multislice(specimen, 30.0, PIXEL_SIZE, VOLTAGE)
    assert padded.shape == wave.shape
    centre = (slice(8, -8), slice(8, -8))
    assert torch.allclose(padded[centre], wave[centre], atol=1e-3)


def test_complex_potential_absorbs(specimen):
    absorbing = specimen * (1 + 0.1j)
    wave, _ = tilted_multislice(absorbing, 30.0, PIXEL_SIZE, VOLTAGE)
    assert wave.abs().min() < 1


def test_gradient_reaches_the_potential(specimen):
    specimen.requires_grad_(True)
    wave, _ = tilted_multislice(specimen, 30.0, PIXEL_SIZE, VOLTAGE)
    _image(wave, 1.0).var().backward()
    assert specimen.grad is not None
    assert torch.isfinite(specimen.grad).all()
    assert specimen.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"potential": torch.zeros(4, 4)}, "shape"),
        ({"tilt_deg": 90.0}, "tilt_deg"),
        ({"pixel_size": 0.0}, "pixel_size"),
        ({"padding": -1}, "padding"),
        ({"subslices": 0}, "subslices"),
    ],
)
def test_invalid_input_raises(kwargs, match):
    arguments = {
        "potential": torch.zeros(4, 8, 8),
        "tilt_deg": 0.0,
        "pixel_size": PIXEL_SIZE,
        "voltage": VOLTAGE,
    } | kwargs
    with pytest.raises(ValueError, match=match):
        tilted_multislice(**arguments)
