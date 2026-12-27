import pytest
import torch
from torch_grid_utils import fftfreq_grid

from torch_fourier_shell_correlation import (
    FSCSums,
    directional_fsc,
    fourier_ring_correlation,
    fourier_shell_correlation,
    fsc_auc,
    fsc_frequencies,
    fsc_from_sums,
    fsc_resolution,
    fsc_sums,
)

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available():
    DEVICES.append("mps")

# torch's MPS rfftn emits this deprecation warning internally
pytestmark = pytest.mark.filterwarnings(
    "ignore:An output with one or more elements was resized:UserWarning"
)


def test_fsc_frequencies():
    frequencies = fsc_frequencies(10, pixel_spacing=2.0)
    expected = torch.arange(6) / (10 * 2.0)
    assert torch.allclose(frequencies, expected)
    assert frequencies[-1] == pytest.approx(1 / 4)  # Nyquist at 2 * pixel spacing
    # shells match the length of the curves from fourier_shell_correlation
    curve = fourier_shell_correlation(torch.rand(11, 11, 11), torch.rand(11, 11, 11))
    assert fsc_frequencies(11).shape == curve.shape


def test_fsc_resolution_known_crossing():
    # sidelength 10, 2 Å pixels: shell k at k / 20 Å^-1
    curve = torch.tensor([1.0, 0.9, 0.5, 0.1, 0.0, 0.0])
    # 0.3 is halfway between shells 2 and 3 -> 2.5 / 20 Å^-1 -> 8 Å
    assert fsc_resolution(curve, pixel_spacing=2.0, threshold=0.3) == pytest.approx(8)
    # 0.143 crossing: 2 + (0.5 - 0.143) / 0.4 shells
    expected = 20 / (2 + (0.5 - 0.143) / 0.4)
    assert fsc_resolution(curve, pixel_spacing=2.0) == pytest.approx(expected)


def test_fsc_resolution_first_crossing():
    """The first crossing counts, even if the curve recovers later."""
    curve = torch.tensor([1.0, 0.9, 0.2, 0.8, 0.1, 0.0])
    expected = 20 / (1 + (0.9 - 0.5) / (0.9 - 0.2))
    assert fsc_resolution(curve, 2.0, threshold=0.5) == pytest.approx(expected)


def test_fsc_resolution_never_crosses():
    curve = torch.ones(6)
    assert fsc_resolution(curve, pixel_spacing=2.0) == pytest.approx(4.0)
    # odd sidelength: last shell is just below Nyquist
    assert fsc_resolution(curve, 2.0, sidelength=11) == pytest.approx(22 / 5)
    with pytest.raises(ValueError):
        fsc_resolution(curve, 2.0, sidelength=12)


def test_fsc_resolution_below_at_first_shell():
    """Interpolates from the DC shell (FSC = 1) to shell 1."""
    curve = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # 0.5 is halfway between DC and shell 1 -> 0.5 / 20 Å^-1 -> 40 Å
    assert fsc_resolution(curve, 2.0, threshold=0.5) == pytest.approx(40.0)


def test_fsc_resolution_rejects_batched_curve():
    with pytest.raises(ValueError):
        fsc_resolution(torch.ones(2, 6), 1.0)


@pytest.mark.parametrize("device", DEVICES[1:])
def test_fsc_resolution_device(device):
    curve = torch.tensor([1.0, 0.9, 0.5, 0.1, 0.0, 0.0], device=device)
    assert fsc_resolution(curve, 2.0, threshold=0.3) == pytest.approx(8)


@pytest.mark.parametrize("device", DEVICES)
def test_fsc_auc(device):
    curve = torch.tensor([1.0, 1.0, 0.5, -0.5, 0.0], device=device)
    auc = fsc_auc(curve)
    assert auc.device.type == device
    assert auc.item() == pytest.approx((1.0 + 0.5) / 4)  # DC excluded, negative -> 0
    assert fsc_auc(torch.ones(6)).item() == pytest.approx(1.0)
    # batched
    assert fsc_auc(torch.stack([curve, curve])).shape == (2,)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ndim", [2, 3])
def test_fsc_from_sums_matches_fsc(device, ndim):
    torch.manual_seed(0)
    shape = (12, 12, 12) if ndim == 3 else (16, 12)
    a = torch.rand(shape, device=device)
    b = a + 0.5 * torch.rand(shape, device=device)
    expected = (
        fourier_shell_correlation(a, b) if ndim == 3 else fourier_ring_correlation(a, b)
    )
    sums = fsc_sums(a, b, ndim=ndim)
    assert sums.cross.device.type == device
    assert torch.allclose(fsc_from_sums(sums), expected, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_fsc_sums_accumulate(device):
    torch.manual_seed(0)
    a = torch.rand(6, 10, 10, 10, device=device)
    b = a + torch.rand(6, 10, 10, 10, device=device)
    whole = fsc_sums(a, b)
    halves = fsc_sums(a[:3], b[:3]) + fsc_sums(a[3:], b[3:])
    assert isinstance(halves, FSCSums)
    for name in ("cross", "power_a", "power_b"):
        assert torch.allclose(getattr(halves, name), getattr(whole, name), rtol=1e-5)
    assert torch.allclose(fsc_from_sums(halves), fsc_from_sums(whole), atol=1e-6)


def test_fsc_sums_power_weighting():
    """Pooled FSC weights each pair by its power, unlike averaging the curves."""
    torch.manual_seed(0)
    a = torch.rand(10, 10, 10)
    strong, weak = 100 * a, torch.rand(10, 10, 10)
    pooled = fsc_from_sums(fsc_sums(strong, strong) + fsc_sums(weak, -weak))
    assert torch.all(pooled[1:] > 0.99)  # the strong, perfectly correlated pair wins


def test_fsc_sums_broadcast():
    a = torch.rand(3, 8, 8)
    b = torch.rand(8, 8)
    pooled = fsc_sums(a, b, ndim=2)
    expanded = fsc_sums(a, b.expand(3, 8, 8), ndim=2)
    assert torch.allclose(pooled.power_b, expanded.power_b)


@pytest.mark.parametrize("device", DEVICES)
def test_directional_fsc(device):
    torch.manual_seed(0)
    n = 16
    k = fftfreq_grid((n, n, n), rfft=True, device=device)
    mask = k[..., 0].abs() > k[..., 2].abs()  # z-dominant directions

    a = torch.rand(n, n, n, device=device)
    noise = torch.rand(n, n, n, device=device)
    # b matches a in z-dominant directions and is noise elsewhere
    a_fft, noise_fft = torch.fft.rfftn(a), torch.fft.rfftn(noise)
    b = torch.fft.irfftn(torch.where(mask, a_fft, noise_fft), s=(n, n, n))

    fsc_in = directional_fsc(a, b, weight=mask)
    fsc_out = directional_fsc(a, b, weight=~mask)
    assert fsc_in.shape == (n // 2 + 1,)
    assert fsc_in.device.type == device
    assert torch.all(fsc_in[1:] > 0.99)
    assert torch.all(fsc_out[1:] < 0.6)

    # a weight of all ones gives the ordinary FSC
    ones = torch.ones_like(mask, dtype=torch.float32)
    assert torch.allclose(
        directional_fsc(a, b, weight=ones), fourier_shell_correlation(a, b), atol=1e-5
    )


def test_directional_fsc_bad_weight_shape():
    a = torch.rand(8, 8, 8)
    with pytest.raises(ValueError, match="weight must have the shape"):
        directional_fsc(a, a, weight=torch.ones(8, 8, 8))
