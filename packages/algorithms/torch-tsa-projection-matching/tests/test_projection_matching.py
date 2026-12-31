import pytest
import torch
from torch_image_interpolation import insert_into_image_2d
from torch_cryo_image_models import TiltSeries

from torch_tsa_projection_matching import (
    align_by_projection_matching,
    backproject,
    splat,
)
from torch_tsa_projection_matching import projection_matching as pm

SIZE = 64
SPACING = 20.0
TILT_ANGLES = torch.arange(-60.0, 61.0, 3.0)
AXIS = 85.0

needs_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs an MPS device"
)


def render(geometry, points_zyx, amplitudes, sigma_px, spacing=SPACING):
    projected = geometry.project_points(points_zyx) / spacing
    center = torch.tensor([SIZE // 2, SIZE // 2]).float()
    images = []
    for t in range(projected.shape[1]):
        image, _ = insert_into_image_2d(
            amplitudes,
            coordinates=projected[:, t] + center,
            image=torch.zeros(SIZE, SIZE),
        )
        images.append(image)
    images = torch.stack(images)
    fy = torch.fft.fftfreq(SIZE)[:, None]
    fx = torch.fft.rfftfreq(SIZE)[None, :]
    blur = torch.exp(-2 * (torch.pi * sigma_px) ** 2 * (fy**2 + fx**2))
    return torch.fft.irfft2(torch.fft.rfft2(images) * blur, s=(SIZE, SIZE))


def geometry_with(shifts, spacing=SPACING):
    return TiltSeries(
        tilt_angles=TILT_ANGLES,
        tilt_axis_angle=torch.tensor(AXIS),
        sample_translations=shifts,
        pixel_spacing=spacing,
    )


def rigid_free_rms(a, b):
    th = torch.deg2rad(TILT_ANGLES).double()
    basis = torch.stack([torch.ones_like(th), torch.cos(th), torch.sin(th)], -1)
    d = (a - b).double()
    coef = torch.linalg.lstsq(basis, d).solution
    return float(torch.sqrt(((d - basis @ coef) ** 2).mean()))


def test_splat_is_adjoint_of_backproject():
    g = torch.Generator().manual_seed(0)
    volume = torch.randn(8, 20, 24, generator=g)
    image = torch.randn(18, 22, generator=g)
    positions = torch.rand(8, 20, 24, 2, generator=g) * torch.tensor([17.0, 21.0])
    lhs = (splat(volume, positions, (18, 22)) * image).sum()
    rhs = (volume * backproject(image, positions)).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-4)


@needs_mps
def test_splat_on_mps_matches_cpu_above_2_24_voxels():
    """Boolean-mask indexing fails on MPS above 2**24 elements."""
    g = torch.Generator().manual_seed(0)
    shape = (70, 500, 500)
    volume = torch.randn(shape, generator=g)
    positions = torch.rand(*shape, 2, generator=g) * 120 - 10  # some outside
    expected = splat(volume, positions, (90, 100))
    result = splat(volume.to("mps"), positions.to("mps"), (90, 100)).cpu()
    assert torch.allclose(result, expected, atol=1e-5 * float(expected.abs().max()))


def test_projection_matching_recovers_shifts():
    g = torch.Generator().manual_seed(1)
    n = len(TILT_ANGLES)
    true_shifts = torch.randn(n, 2, generator=g) * 100
    n_points = 4000
    points = torch.empty(n_points, 3)
    points[:, 0] = (torch.rand(n_points, generator=g) - 0.5) * 600
    points[:, 1:] = (torch.rand(n_points, 2, generator=g) - 0.5) * 2.2 * SIZE * SPACING
    images = render(
        geometry_with(true_shifts), points, torch.randn(n_points, generator=g), 1.0
    )
    images += 0.05 * torch.randn(images.shape, generator=g)
    start = geometry_with(true_shifts + torch.randn(n, 2, generator=g) * 50)
    start_error = rigid_free_rms(start.sample_translations, true_shifts)
    result = align_by_projection_matching(
        images, start, thickness=1000.0, lowpass_angstroms=60.0
    )
    error = rigid_free_rms(result.tilt_series.sample_translations, true_shifts)
    assert start_error > 30.0
    assert error < 5.0  # A, a quarter of a pixel
    assert result.correlation.min() > 0.2
    assert result.shift_updates.shape[1:] == (n, 2)


@pytest.mark.parametrize("spacing", [20.0, 5.0])
def test_highpass_removes_the_mean_at_any_pixel_spacing(monkeypatch, spacing):
    """The falloff below the high-pass cutoff must end at or above zero frequency."""
    filters = []

    def record(images, low, high, falloff):
        filters.append((low, high, falloff))
        return images

    monkeypatch.setattr(pm, "preprocess_tilt_series_images", record)
    geometry = geometry_with(torch.zeros(len(TILT_ANGLES), 2))
    geometry.pixel_spacing = spacing
    images = torch.randn(len(TILT_ANGLES), 32, 32)
    align_by_projection_matching(images, geometry, thickness=200.0, n_iterations=1)
    assert filters  # called once per batch of images, with the same filter
    for low, _, falloff in filters:
        assert low == pytest.approx(spacing / 800.0)
        assert 0 < falloff <= low


@pytest.mark.parametrize("spacing", [20.0, 10.0])
def test_slab_is_found_at_any_pixel_spacing(monkeypatch, spacing):
    """Noise at fine detail must not stretch the slab when the pixels are small."""
    g = torch.Generator().manual_seed(0)
    n_points = 4000
    points = torch.empty(n_points, 3)
    points[:, 0] = 300.0 + (torch.rand(n_points, generator=g) - 0.5) * 600
    points[:, 1:] = (torch.rand(n_points, 2, generator=g) - 0.5) * 2.2 * SIZE * spacing
    geometry = geometry_with(torch.zeros(len(TILT_ANGLES), 2), spacing)
    amplitudes = torch.randn(n_points, generator=g)
    images = render(geometry, points, amplitudes, 30.0 / spacing, spacing)
    images = images / images.std() + 5.0 * torch.randn(images.shape, generator=g)
    slabs = []
    fit_slab = pm._fit_slab

    def record(*args, **kwargs):
        slabs.append(fit_slab(*args, **kwargs))
        return slabs[-1]

    monkeypatch.setattr(pm, "_fit_slab", record)
    align_by_projection_matching(images, geometry, thickness=4000.0, n_iterations=1)
    [(center, thickness)] = slabs
    # the specimen spans z = 0-600 A and the slab adds a 100 A margin
    assert center - thickness / 2 == pytest.approx(-100.0, abs=150.0)
    assert center + thickness / 2 == pytest.approx(700.0, abs=150.0)
