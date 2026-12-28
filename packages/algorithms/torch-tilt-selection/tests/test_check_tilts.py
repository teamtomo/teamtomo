import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch_ctf import calculate_ctf_2d
from torch_ctf_estimation import OpticalParams

from torch_tilt_selection import (
    TiltMeasurements,
    _measure,
    check_tilts,
    fit_reference,
    measure_tilts,
)
from torch_tilt_selection._ctf import CTFFit, fit_ctf
from torch_tilt_selection._half_correlation import correlate_half_images
from torch_tilt_selection._ice import ice_fraction
from torch_tilt_selection._robust import fit_robust_line, rolling_median
from torch_tilt_selection._transmission import fit_beer_lambert

PIXEL_SPACING = 4.0
TILT_ANGLES = torch.arange(-50.0, 51.0, 10.0)
BAD = 7  # the image at +20° is the one that is corrupted


def smooth_noise(shape, sigma, generator):
    """Noise with unit variance and features about `sigma` pixels wide."""
    fy, fx = (torch.fft.fftfreq(n) for n in shape)
    envelope = torch.exp(-2 * (math.pi * sigma) ** 2 * (fy[:, None] ** 2 + fx**2))
    noise = torch.randn(shape, generator=generator)
    noise = torch.fft.ifft2(torch.fft.fft2(noise) * envelope).real
    return noise / noise.std()


def simulate_halves(shape=(512, 640), pretilt=0.0, noise=0.3):
    """Half images of a slab with a dense region, tilted about the y axis."""
    generator = torch.Generator().manual_seed(0)
    h, w = shape
    density = 0.04 * smooth_noise((h, 3 * w), 4, generator)
    y = torch.linspace(-1, 1, h)[:, None]
    x = torch.linspace(-3, 3, 3 * w)
    density += 0.5 * ((y - 0.2) ** 2 + (x + 0.4) ** 2 < 0.04)
    halves = []
    for angle in TILT_ANGLES - pretilt:
        cosine = torch.cos(torch.deg2rad(angle))
        grid_x = torch.linspace(-1, 1, w) / cosine / 3
        grid = torch.stack(
            [grid_x.expand(h, w), torch.linspace(-1, 1, h)[:, None].expand(h, w)],
            dim=-1,
        )
        projection = F.grid_sample(density[None, None], grid[None], align_corners=True)
        signal = torch.exp(-(0.5 + projection[0, 0]) / cosine)
        halves.append(signal * (1 + noise * torch.randn(2, h, w, generator=generator)))
    return torch.stack(halves, dim=1)


def darken(halves):
    halves[:, BAD] *= 0.6


def block(halves):
    halves[:, BAD, :, -150:] *= 0.1


def add_ice(halves):
    generator = torch.Generator().manual_seed(1)
    ice = smooth_noise((halves.shape[-2], 200), 2, generator)
    halves[:, BAD, :, -200:] *= 1 + 0.5 * ice


def add_ice_everywhere(halves):
    """Ice that has no clean region next to it, so its contrast does not stand out."""
    generator = torch.Generator().manual_seed(1)
    ice = smooth_noise(halves.shape[-2:], 2, generator)
    halves[:, BAD] *= torch.exp(0.4 * ice * (ice.abs() > 1.5))


def shift(halves):
    halves[:, BAD] = halves[:, BAD].roll((100, 100), dims=(-2, -1))


def lose_signal(halves):
    generator = torch.Generator().manual_seed(1)
    image = halves[:, BAD]
    image[:] = image.mean() + image.std() * torch.randn(
        image.shape, generator=generator
    )


def smear(halves):
    """Average the signal, but not the noise, over 80 Å along x."""
    generator = torch.Generator().manual_seed(1)
    image = halves[:, BAD].mean(dim=0)
    smeared = F.avg_pool1d(F.pad(image[:, None], (10, 10), mode="reflect"), 21, 1)
    noise = torch.randn(halves[:, BAD].shape, generator=generator)
    halves[:, BAD] = smeared[:, 0] * (1 + 0.3 * noise)


@pytest.fixture
def perfect_ctf(monkeypatch):
    """Skip the CTF fit, which takes a second per image, and say that it is good."""
    good = CTFFit(0.9, 3.0, float("nan"), 0j)
    monkeypatch.setattr(_measure, "fit_ctf", lambda image, optical_params: good)


def measure(halves, tilt_angles=TILT_ANGLES, tilt_axis_angle=0.0):
    return measure_tilts(
        halves.sum(dim=0),
        tilt_angles,
        tilt_axis_angle,
        PIXEL_SPACING,
        half_images=tuple(halves),
        device="cpu",
    )


def good_measurements(n=21, **changes) -> TiltMeasurements:
    """Measurements of a tilt series in which everything is as expected."""
    angles = torch.linspace(-60, 60, n)
    extra_path = 1 / torch.cos(torch.deg2rad(angles)) - 1
    snr = torch.exp(1 - extra_path)
    measurements = TiltMeasurements(
        tilt_angles=angles,
        pretilt_deg=0.0,
        darkness=torch.zeros(n),
        occluded_fraction=torch.zeros(n),
        contaminated_fraction=torch.zeros(n),
        icy_fraction=torch.zeros(n),
        displacement=torch.zeros(n),
        half_correlation=snr / (2 + snr),
        half_correlation_harmonic=torch.zeros(n, dtype=torch.complex64),
        ctf_correlation=0.9 - 0.2 * extra_path,
        defocus_um=3 + 0.01 * angles,
        ctf_tilt_deg=angles.abs(),
        astigmatism=torch.full((n,), 0.1 + 0.1j),
    )
    return replace(measurements, **changes)


def with_value(tensor, index, value):
    tensor = tensor.clone()
    tensor[index] = value
    return tensor


@pytest.mark.parametrize("shape", [(512, 640), (513, 601)])
@pytest.mark.parametrize("tilt_axis_angle", [0.0, 90.0])
def test_good_tilt_series_passes(perfect_ctf, shape, tilt_axis_angle):
    halves = simulate_halves(shape)
    if tilt_axis_angle == 90:
        halves = halves.mT
    checks = check_tilts(measure(halves, tilt_axis_angle=tilt_axis_angle))
    assert checks.failed == [[]] * len(TILT_ANGLES)
    assert checks.verdict == "use"


@pytest.mark.parametrize(
    "corrupt, expected",
    [
        (darken, "dark"),
        (block, "occluded"),
        (add_ice, "contaminated"),
        (add_ice, "icy"),
        (add_ice_everywhere, "icy"),
        (shift, "moved"),
        (lose_signal, "weak"),
        (smear, "blurred"),
    ],
)
def test_finds_bad_image(perfect_ctf, corrupt, expected):
    halves = simulate_halves()
    corrupt(halves)
    checks = check_tilts(measure(halves))
    assert expected in checks.failed[BAD]
    assert (~checks.keep).nonzero().flatten().tolist() == [BAD]


def test_order_and_scale_of_images_do_not_matter(perfect_ctf):
    halves = simulate_halves()
    shift(halves)
    expected = check_tilts(measure(halves)).severity
    order = torch.randperm(len(TILT_ANGLES), generator=torch.Generator().manual_seed(0))
    shuffled = measure(100 * halves[:, order], TILT_ANGLES[order])
    torch.testing.assert_close(
        check_tilts(shuffled).severity, expected[order], atol=1e-2, rtol=0
    )


def test_images_without_halves(perfect_ctf):
    images = simulate_halves().sum(dim=0)
    images[BAD] = 0
    measurements = measure_tilts(images, TILT_ANGLES, 0.0, PIXEL_SPACING, device="cpu")
    assert measurements.half_correlation.isnan().all()
    checks = check_tilts(measurements)
    assert not checks.weak.any() and not checks.blurred.any()
    assert (~checks.keep).nonzero().flatten().tolist() == [BAD]


def test_low_signal_only_shows_with_a_reference():
    good = good_measurements()
    weak = good_measurements(half_correlation=0.1 * good.half_correlation)
    reference = fit_reference([good, good, weak])
    assert check_tilts(weak).keep.all()
    assert check_tilts(good, reference).keep.all()
    checks = check_tilts(weak, reference)
    assert (checks.weak >= 1).all()
    assert checks.verdict == "exclude"


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"defocus_um": 5.0}, False),
        ({"ctf_correlation": 0.3}, False),
        ({"defocus_um": 5.0, "ctf_correlation": 0.3}, True),
        ({"defocus_um": 5.0, "ctf_tilt_deg": 50.0}, True),
    ],
)
def test_ctf_criteria_must_agree_if_there_are_halves(changes, expected):
    good = good_measurements()
    bad = replace(
        good, **{k: with_value(getattr(good, k), 10, v) for k, v in changes.items()}
    )
    assert check_tilts(bad).failed[10] == (["ctf"] if expected else [])
    no_halves = replace(
        bad, half_correlation=torch.full_like(good.half_correlation, torch.nan)
    )
    checks = check_tilts(no_halves)
    assert checks.failed[10] == ["ctf"]
    assert checks.keep.sum() == len(checks.keep) - 1


def test_astigmatism_direction_matters():
    """The same amount of astigmatism along another axis is a change too."""
    good = good_measurements()
    bad = replace(good, astigmatism=with_value(good.astigmatism, 3, -0.1 - 0.1j))
    assert check_tilts(bad).failed[3] == ["astigmatic"]


@pytest.mark.parametrize(
    "n_bad, n_borderline, expected",
    [
        (0, 0, "use"),
        (4, 0, "use"),
        (5, 0, "check"),
        (0, 5, "check"),
        (11, 0, "exclude"),
    ],
)
def test_verdict(n_bad, n_borderline, expected):
    darkness = torch.zeros(21)
    darkness[:n_bad] = 1.0
    darkness[n_bad : n_bad + n_borderline] = 0.2
    assert check_tilts(good_measurements(darkness=darkness)).verdict == expected


def test_ice_has_bright_and_dark_speckles():
    """Unlike gold beads, which are only dark."""
    generator = torch.Generator().manual_seed(0)
    images = 1 + 0.1 * torch.randn(3, 256, 301, generator=generator)
    images[1, 64:128, 100:204] *= 1 + 0.4 * smooth_noise((64, 104), 2, generator)
    beads = (torch.arange(256)[:, None] % 16 < 2) & (torch.arange(301) % 16 < 2)
    images[2][beads] *= 0.7
    fraction = ice_fraction(images.clamp(min=0.1))
    assert fraction[0] < 0.02 and fraction[2] < 0.02
    assert fraction[1] > 0.05


def test_ice_in_an_image_with_a_high_exposure():
    """Texture that the noise usually hides is not ice at 20 times the exposure."""
    generator = torch.Generator().manual_seed(0)
    texture = smooth_noise((256, 256), 2, generator)
    texture = 0.06 * texture * (texture.abs() > 1.5)
    noise = torch.randn(5, 256, 256, generator=generator)
    exposure = torch.tensor([1.0, 1, 20, 1, 1])[:, None, None]
    images = exposure * (1 + texture) + 0.3 * exposure.sqrt() * noise
    images = images.clamp(min=0.1)
    assert ice_fraction(images[2:3]) > 0.1
    assert ice_fraction(images).max() < 0.02


@pytest.mark.parametrize("pretilt", [-12.0, 0.0, 9.0])
def test_fit_beer_lambert(pretilt):
    angles = torch.arange(-60.0, 61.0, 3.0)
    expected = 2 - 0.7 / torch.cos(torch.deg2rad(angles - pretilt))
    log_intensity = with_value(expected, [5, 20], 0.0)
    fitted, fitted_pretilt = fit_beer_lambert(log_intensity, angles)
    assert fitted_pretilt == pretilt
    torch.testing.assert_close(fitted, expected, atol=1e-3, rtol=0)


def test_fit_beer_lambert_does_not_brighten_with_tilt():
    angles = torch.arange(-60.0, 61.0, 3.0)
    log_intensity = 0.5 / torch.cos(torch.deg2rad(angles))
    fitted, _ = fit_beer_lambert(log_intensity, angles)
    torch.testing.assert_close(fitted, fitted[:1].expand_as(fitted))


@pytest.mark.parametrize("shape", [(1024, 1024), (301, 401)])
def test_correlate_half_images(shape):
    """White signal and noise of variances s and n have a correlation of s / (s + n)."""
    signal, *noise = torch.randn(3, *shape, generator=torch.Generator().manual_seed(0))
    halves = [signal + 0.5 * n for n in noise]
    correlation, harmonic = correlate_half_images(*halves, pixel_spacing=PIXEL_SPACING)
    assert float(correlation) == pytest.approx(0.8, abs=0.03)
    assert abs(complex(harmonic)) < 0.05


@pytest.mark.parametrize("dim, sign", [(-1, -1), (-2, 1)])
def test_correlate_smeared_half_images(dim, sign):
    """Smearing along x removes signal at 0°, and along y at 90°."""
    generator = torch.Generator().manual_seed(0)
    signal, *noise = torch.randn(3, 1024, 1024, generator=generator)
    signal = sum(signal.roll(i, dims=dim) for i in range(20)) / 20**0.5
    halves = [signal + 0.5 * n for n in noise]
    _, harmonic = correlate_half_images(*halves, pixel_spacing=PIXEL_SPACING)
    assert sign * float(harmonic.real) > 0.15
    assert abs(float(harmonic.imag)) < 0.05


def test_fit_robust_line():
    x = torch.linspace(0, 1, 30)
    y = 1 + 2 * x
    y[::5] = 10.0
    y[1] = torch.nan
    intercept, slope, _ = fit_robust_line(x, y)
    torch.testing.assert_close(torch.stack([intercept, slope]), torch.tensor([1.0, 2]))
    # too few points for a slope
    intercept, slope, _ = fit_robust_line(x[:5], y[5:10])
    assert (float(intercept), float(slope)) == (float(y[5:10].median()), 0.0)


def test_rolling_median():
    x = torch.tensor([1.0, 9.0, 2.0, torch.nan, 3.0, torch.nan])
    torch.testing.assert_close(
        rolling_median(x, window=3, min_values=2),
        torch.tensor([5.0, 2.0, 5.5, 2.5, torch.nan, torch.nan]),
        equal_nan=True,
    )


def test_fit_ctf():
    shape = (1024, 1024)
    ctf = calculate_ctf_2d(
        defocus=2.5,
        astigmatism=0.2,
        astigmatism_angle=30.0,
        voltage=300.0,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0.0,
        pixel_size=2.0,
        image_shape=shape,
        rfft=True,
        fftshift=False,
    )
    signal, noise = torch.randn(2, *shape, generator=torch.Generator().manual_seed(0))
    image = torch.fft.irfft2(torch.fft.rfft2(signal) * ctf, s=shape) + 0.2 * noise
    fit = fit_ctf(image, OpticalParams(pixel_spacing_angstroms=2.0))
    assert fit.correlation > 0.6
    assert fit.defocus_um == pytest.approx(2.5, abs=0.1)
    expected = 0.2 * complex(math.cos(math.pi / 3), math.sin(math.pi / 3))
    assert abs(fit.astigmatism - expected) < 0.1


def test_fit_ctf_of_blank_image():
    fit = fit_ctf(torch.zeros(512, 512), OpticalParams(pixel_spacing_angstroms=2.0))
    assert all(value != value for value in fit)


@pytest.mark.parametrize(
    "images, kwargs, message",
    [
        (torch.ones(256, 256), {}, "images must be"),
        (torch.ones(2, 256, 256), {}, "at least 3 images"),
        (torch.ones(4, 200, 256), {}, "at least 256 pixels"),
        (torch.ones(4, 256, 256), {"tilt_angles": torch.zeros(3)}, "one tilt angle"),
        (torch.ones(4, 256, 256), {"pixel_spacing": 30.0}, "must resolve"),
        (
            torch.ones(4, 256, 256),
            {"half_images": (torch.ones(4, 256, 256), torch.ones(4, 128, 128))},
            "same shape",
        ),
        (torch.zeros(4, 256, 256), {}, "electron counts"),
    ],
)
def test_invalid_images(perfect_ctf, images, kwargs, message):
    arguments = {
        "tilt_angles": torch.zeros(len(images)),
        "tilt_axis_angle": 0.0,
        "pixel_spacing": 2.0,
        **kwargs,
    }
    with pytest.raises(ValueError, match=message):
        measure_tilts(images, **arguments, device="cpu")


def test_reference_needs_measurements():
    with pytest.raises(ValueError, match="at least one"):
        fit_reference([])
