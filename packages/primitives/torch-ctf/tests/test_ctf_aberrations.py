"""Tests for aberration helpers and Zernike handling."""

import pytest
import torch

from torch_ctf import (
    apply_even_zernikes,
    apply_odd_zernikes,
    beam_tilt_to_zernike_coeffs,
    calculate_ctf_2d,
    calculate_relativistic_electron_wavelength,
    resolve_odd_zernikes,
)
from torch_ctf._ctf_core import _build_freq_grid


def test_negative_astigmatism_equals_positive_at_angle_plus_90():
    """Negative astigmatism is valid: the same CTF as +|astig| at angle + 90."""
    common = {
        "defocus": 2.0,
        "voltage": 300.0,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.07,
        "phase_shift": 0.0,
        "pixel_size": 2.0,
        "image_shape": (32, 32),
        "rfft": True,
        "fftshift": False,
    }
    negative = calculate_ctf_2d(astigmatism=-0.3, astigmatism_angle=20.0, **common)
    positive = calculate_ctf_2d(astigmatism=0.3, astigmatism_angle=110.0, **common)
    assert torch.all(torch.isfinite(negative))
    assert torch.allclose(negative, positive, atol=1e-4)


def test_astigmatism_gradient_finite_at_zero():
    """The CTF is differentiable in astigmatism at zero astigmatism."""
    astigmatism = torch.tensor(0.0, requires_grad=True)
    ctf = calculate_ctf_2d(
        defocus=2.0,
        astigmatism=astigmatism,
        astigmatism_angle=20.0,
        voltage=300.0,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0.0,
        pixel_size=2.0,
        image_shape=(32, 32),
        rfft=True,
        fftshift=False,
    )
    ctf.sum().backward()
    assert torch.isfinite(astigmatism.grad)


def test_resolve_odd_zernikes_zernike_only():
    """Test resolve_odd_zernikes with only Zernike coefficients."""
    odd_zernike_coeffs = {"Z31c": torch.tensor(0.1), "Z31s": torch.tensor(0.2)}
    voltage_kv = torch.tensor(300.0)
    spherical_aberration_mm = torch.tensor(2.7)

    result = resolve_odd_zernikes(
        beam_tilt_mrad=None,
        odd_zernike_coeffs=odd_zernike_coeffs,
        voltage_kv=voltage_kv,
        spherical_aberration_mm=spherical_aberration_mm,
    )

    assert isinstance(result, dict)
    assert result["Z31c"] == odd_zernike_coeffs["Z31c"]
    assert result["Z31s"] == odd_zernike_coeffs["Z31s"]


def test_resolve_odd_zernikes_both():
    """Test resolve_odd_zernikes with both beam tilt and Zernike coefficients."""
    beam_tilt_mrad = torch.tensor([[1.0, 2.0]])
    odd_zernike_coeffs = {"Z31c": torch.tensor(0.1), "Z31s": torch.tensor(0.2)}
    voltage_kv = torch.tensor(300.0)
    spherical_aberration_mm = torch.tensor(2.7)

    with pytest.warns(RuntimeWarning, match="Both beam tilt and Zernike"):
        result = resolve_odd_zernikes(
            beam_tilt_mrad=beam_tilt_mrad,
            odd_zernike_coeffs=odd_zernike_coeffs,
            voltage_kv=voltage_kv,
            spherical_aberration_mm=spherical_aberration_mm,
        )

    # Zernike coefficients should override beam tilt
    assert isinstance(result, dict)
    assert result["Z31c"] == odd_zernike_coeffs["Z31c"]
    assert result["Z31s"] == odd_zernike_coeffs["Z31s"]


def test_resolve_odd_zernikes_none():
    """Test resolve_odd_zernikes with no inputs."""
    result = resolve_odd_zernikes(
        beam_tilt_mrad=None,
        odd_zernike_coeffs=None,
        voltage_kv=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
    )

    assert result is None


def test_apply_odd_zernikes():
    """Each odd coefficient, a float or a tensor, scales its own polynomial."""
    rho = torch.linspace(0, 1, 10)[:, None].expand(10, 10)
    theta = torch.linspace(0, 2 * torch.pi, 10).expand(10, 10)
    result = apply_odd_zernikes(
        odd_zernikes={
            "Z31c": 0.1,
            "Z31s": torch.tensor(0.2),
            "Z33c": torch.tensor(0.3),
            "Z33s": 0.4,
        },
        rho=rho,
        theta=theta,
        voltage_kv=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
    )
    coma = 0.1 * torch.cos(theta) + 0.2 * torch.sin(theta)
    trefoil = 0.3 * torch.cos(3 * theta) + 0.4 * torch.sin(3 * theta)
    assert torch.allclose(result, rho**3 * (coma + trefoil), atol=1e-6)


def test_apply_odd_zernikes_invalid():
    """Test applying invalid Zernike coefficient raises error."""
    odd_zernikes = {"Z99": torch.tensor(0.1)}
    rho = torch.ones((10, 10)) * 0.5
    theta = torch.linspace(0, 2 * torch.pi, 100).reshape(10, 10)

    with pytest.raises(ValueError, match="Unknown odd Zernike"):
        apply_odd_zernikes(
            odd_zernikes=odd_zernikes,
            rho=rho,
            theta=theta,
            voltage_kv=torch.tensor(300.0),
            spherical_aberration_mm=torch.tensor(2.7),
        )


def test_apply_even_zernikes():
    """Each even coefficient, a float or a tensor, adds its own polynomial."""
    rho = torch.linspace(0, 1, 10)[:, None].expand(10, 10)
    theta = torch.linspace(0, 2 * torch.pi, 10).expand(10, 10)
    result = apply_even_zernikes(
        even_zernikes={
            "Z42c": torch.tensor(0.1),
            "Z42s": 0.2,
            "Z44c": 0.3,
            "Z44s": torch.tensor(0.4),
            "Z60": 0.5,
        },
        total_phase_shift=torch.full((10, 10), 0.6),
        rho=rho,
        theta=theta,
    )
    two_fold = 0.1 * torch.cos(2 * theta) + 0.2 * torch.sin(2 * theta)
    four_fold = 0.3 * torch.cos(4 * theta) + 0.4 * torch.sin(4 * theta)
    expected = 0.6 + rho**4 * (two_fold + four_fold) + 0.5 * rho**6
    assert torch.allclose(result, expected, atol=1e-6)


def test_apply_even_zernikes_invalid():
    """Test applying invalid even Zernike coefficient raises error."""
    even_zernikes = {"Z99": 0.1}  # plain float
    total_phase_shift = torch.ones((10, 10)) * 0.5
    rho = torch.ones((10, 10)) * 0.5
    theta = torch.linspace(0, 2 * torch.pi, 100).reshape(10, 10)

    with pytest.raises(ValueError, match="Unknown even Zernike"):
        apply_even_zernikes(
            even_zernikes=even_zernikes,
            total_phase_shift=total_phase_shift,
            rho=rho,
            theta=theta,
        )


def test_apply_odd_zernikes_none():
    """Test applying odd Zernike coefficients with None returns zeros."""
    rho = torch.ones((10, 10)) * 0.5
    theta = torch.linspace(0, 2 * torch.pi, 100).reshape(10, 10)

    result = apply_odd_zernikes(
        odd_zernikes=None,
        rho=rho,
        theta=theta,
        voltage_kv=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
    )

    assert result.shape == (10, 10)
    assert torch.allclose(result, torch.zeros_like(rho))


def test_apply_odd_zernikes_with_beam_tilt():
    """Test applying odd Zernike coefficients with beam_tilt_mrad parameter."""
    rho = torch.ones((10, 10)) * 0.5
    theta = torch.linspace(0, 2 * torch.pi, 100).reshape(10, 10)
    beam_tilt_mrad = torch.tensor([[1.0, 2.0]])

    result = apply_odd_zernikes(
        odd_zernikes=None,
        rho=rho,
        theta=theta,
        voltage_kv=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
        beam_tilt_mrad=beam_tilt_mrad,
    )

    assert result.shape == (10, 10)
    assert torch.all(torch.isfinite(result))
    # Should not be all zeros when beam tilt is provided
    assert not torch.allclose(result, torch.zeros_like(rho))


def test_apply_odd_zernikes_type_error():
    """Test applying odd Zernike coefficients with invalid type raises TypeError."""
    odd_zernikes = {"Z31c": "invalid"}  # string instead of float/tensor
    rho = torch.ones((10, 10)) * 0.5
    theta = torch.linspace(0, 2 * torch.pi, 100).reshape(10, 10)

    with pytest.raises(
        TypeError, match=r"Zernike coefficient must be float or torch\.Tensor"
    ):
        apply_odd_zernikes(
            odd_zernikes=odd_zernikes,
            rho=rho,
            theta=theta,
            voltage_kv=torch.tensor(300.0),
            spherical_aberration_mm=torch.tensor(2.7),
        )


def test_resolve_odd_zernikes_beam_tilt_with_trefoil():
    """Test resolve_odd_zernikes with beam tilt and trefoil coefficients."""
    beam_tilt_mrad = torch.tensor([[1.0, 2.0]])
    odd_zernike_coeffs = {
        "Z33c": torch.tensor(0.1),
        "Z33s": torch.tensor(0.2),
    }
    voltage_kv = torch.tensor(300.0)
    spherical_aberration_mm = torch.tensor(2.7)

    result = resolve_odd_zernikes(
        beam_tilt_mrad=beam_tilt_mrad,
        odd_zernike_coeffs=odd_zernike_coeffs,
        voltage_kv=voltage_kv,
        spherical_aberration_mm=spherical_aberration_mm,
    )

    assert isinstance(result, dict)
    # Should have both beam tilt coefficients and trefoil
    assert "Z31c" in result
    assert "Z31s" in result
    assert "Z33c" in result
    assert "Z33s" in result
    assert result["Z33c"] == odd_zernike_coeffs["Z33c"]
    assert result["Z33s"] == odd_zernike_coeffs["Z33s"]


def test_beam_tilt_to_zernike_coeffs():
    """Tilts (x, y) give 2 pi Cs lambda^2 tilt as (Z31c, Z31s), for each image."""
    result = beam_tilt_to_zernike_coeffs(
        beam_tilt_mrad=torch.tensor([[1.0, 2.0], [0.5, -1.5]]),
        voltage_kv=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
    )
    wavelength = 0.0196875  # Angstrom, at 300 kV
    per_mrad = 2 * torch.pi * 2.7e7 * wavelength**2 * 1e-3
    torch.testing.assert_close(
        result,
        {
            "Z31c": per_mrad * torch.tensor([1.0, 0.5]),
            "Z31s": per_mrad * torch.tensor([2.0, -1.5]),
        },
        rtol=1e-4,
        atol=0,
    )


def test_zernike_phase_is_grid_independent():
    """A fixed physical beam tilt must give the same aberration on any grid.

    The Zernike radial coordinate carries physical units (cycles/Angstrom), so
    the phase at a given spatial frequency must not depend on the box size or
    pixel size used to evaluate it.
    """
    voltage_kv = torch.tensor(300.0, dtype=torch.float64)
    spherical_aberration_mm = torch.tensor(2.7, dtype=torch.float64)
    tilt_mrad = 0.5
    beam_tilt_mrad = torch.tensor([tilt_mrad, 0.0], dtype=torch.float64)

    wavelength = (
        calculate_relativistic_electron_wavelength(voltage_kv * 1e3).double() * 1e10
    )
    k = 0.2  # cycles/Angstrom, inside every grid below
    expected = (
        2
        * torch.pi
        * (spherical_aberration_mm * 1e7)
        * wavelength**2
        * (tilt_mrad * 1e-3)
        * k**3
    )

    coeffs = beam_tilt_to_zernike_coeffs(
        beam_tilt_mrad=beam_tilt_mrad,
        voltage_kv=voltage_kv,
        spherical_aberration_mm=spherical_aberration_mm,
    )

    for image_shape, pixel_size in [((128, 128), 1.5), ((256, 256), 1.0)]:
        _, _, rho, _ = _build_freq_grid(
            image_shape=image_shape,
            pixel_size=pixel_size,
            rfft=False,
            fftshift=True,
            device=torch.device("cpu"),
        )
        # rho is a physical frequency grid, so it reaches the corner frequency
        expected_rho_max = 0.5 * (2**0.5) / pixel_size
        assert torch.isclose(rho.max(), torch.tensor(expected_rho_max), rtol=1e-3)

        phase = apply_odd_zernikes(
            odd_zernikes=coeffs,
            rho=torch.tensor(k, dtype=torch.float64),
            theta=torch.tensor(0.0, dtype=torch.float64),
            voltage_kv=voltage_kv,
            spherical_aberration_mm=spherical_aberration_mm,
        )
        assert torch.allclose(phase, expected, rtol=1e-5)


def test_odd_zernike_matches_relion_convention():
    """Coefficients follow RELION's rlnOddZernike convention.

    RELION evaluates Zernike polynomials against unnormalized spatial
    frequency in cycles/Angstrom (see ObservationModel::getGammaOffset), so a
    coefficient in rad * Angstrom**n must produce coeff * k**n * trig(m*theta).
    """
    image_shape, pixel_size = (32, 32), 1.4
    z33c = 1.0e4  # rad * Angstrom**3

    _, _, rho, theta = _build_freq_grid(
        image_shape=image_shape,
        pixel_size=pixel_size,
        rfft=False,
        fftshift=True,
        device=torch.device("cpu"),
    )
    phase = apply_odd_zernikes(
        odd_zernikes={"Z33c": torch.tensor(z33c)},
        rho=rho,
        theta=theta,
        voltage_kv=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
    )

    # independently derived physical frequencies, as RELION computes them
    freq = torch.fft.fftshift(torch.fft.fftfreq(image_shape[0], d=pixel_size))
    ky, kx = torch.meshgrid(freq, freq, indexing="ij")
    k_physical = torch.sqrt(kx**2 + ky**2)
    expected = z33c * k_physical**3 * torch.cos(3 * torch.atan2(ky, kx))

    assert torch.allclose(phase, expected, atol=1e-4)


def test_apply_odd_zernikes_per_image_coefficients():
    """A per-image odd coefficient broadcasts an unbatched grid up to a batch."""
    rho = torch.full((10, 10), 0.5)
    theta = torch.linspace(0, 2 * torch.pi, 100).reshape(10, 10)
    coeffs = torch.tensor([0.1, 0.2, 0.3]).view(3, 1, 1)

    result = apply_odd_zernikes(
        odd_zernikes={"Z33c": coeffs},
        rho=rho,
        theta=theta,
        voltage_kv=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
    )

    assert result.shape == (3, 10, 10)
    for i, coeff in enumerate(coeffs.flatten()):
        expected = apply_odd_zernikes(
            odd_zernikes={"Z33c": coeff},
            rho=rho,
            theta=theta,
            voltage_kv=torch.tensor(300.0),
            spherical_aberration_mm=torch.tensor(2.7),
        )
        assert torch.allclose(result[i], expected)


def test_apply_even_zernikes_per_image_coefficients():
    """A per-image even coefficient broadcasts an unbatched phase shift."""
    rho = torch.full((10, 10), 0.5)
    theta = torch.linspace(0, 2 * torch.pi, 100).reshape(10, 10)
    total_phase_shift = torch.zeros((10, 10))
    coeffs = torch.tensor([0.1, 0.2, 0.3]).view(3, 1, 1)

    result = apply_even_zernikes(
        even_zernikes={"Z44c": coeffs},
        total_phase_shift=total_phase_shift,
        rho=rho,
        theta=theta,
    )

    assert result.shape == (3, 10, 10)
    expected = coeffs * rho**4 * torch.cos(4 * theta)
    assert torch.allclose(result, expected)


def test_calculate_ctf_2d_per_image_zernikes():
    """Per-image Zernikes through the 2D CTF match per-image scalar calls."""
    defocus = torch.tensor([1.0, 1.5, 2.0])
    trefoil = torch.tensor([0.05, 0.10, 0.15])
    kwargs = {
        "astigmatism": torch.zeros(3),
        "astigmatism_angle": torch.zeros(3),
        "voltage": 300.0,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.1,
        "phase_shift": 0.0,
        "pixel_size": 1.0,
        "image_shape": (32, 32),
        "rfft": False,
        "fftshift": False,
    }

    batched = calculate_ctf_2d(
        defocus=defocus,
        odd_zernike_coeffs={"Z33c": trefoil.view(3, 1, 1)},
        **kwargs,
    )

    assert batched.shape == (3, 32, 32)
    single_kwargs = {
        **kwargs,
        "astigmatism": torch.zeros(1),
        "astigmatism_angle": torch.zeros(1),
    }
    for i in range(3):
        single = calculate_ctf_2d(
            defocus=defocus[i].expand(1),
            odd_zernike_coeffs={"Z33c": trefoil[i]},
            **single_kwargs,
        )
        assert torch.allclose(batched[i], single[0], atol=1e-6)
