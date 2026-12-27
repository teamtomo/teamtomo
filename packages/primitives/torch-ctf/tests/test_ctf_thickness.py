"""Tests for sample-thickness CTF variants."""

import pytest
import torch

from torch_ctf import calculate_total_phase_shift
from torch_ctf.ctf_thickness import (
    calculate_ctf_thickness_1d,
    calculate_ctf_thickness_2d,
    calculate_ctf_thickness_lpp,
    calculate_ctf_with_thickness,
)


def test_ctf_thickness_1d_power_spectrum_small_t_matches_sin_squared_chi():
    """Power spectrum with t->0: half*(1-cos(2*chi)) = sin^2(chi)."""
    t_small = 1e-25
    kwargs = {
        "defocus": 1.5,
        "voltage": 300.0,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.1,
        "phase_shift": 0.0,
        "pixel_size": 8.0,
        "n_samples": 32,
        "oversampling_factor": 1,
    }
    ctf = calculate_ctf_thickness_1d(True, t_small, **kwargs)
    g2 = (torch.linspace(0, 0.5, 32, dtype=torch.float32) / 8.0) ** 2
    chi = calculate_total_phase_shift(
        defocus_um=torch.tensor(1.5),
        voltage_kv=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
        phase_shift_degrees=torch.tensor(0.0),
        amplitude_contrast_fraction=torch.tensor(0.1),
        fftfreq_grid_angstrom_squared=g2,
    )
    expected = 0.5 * (1.0 - torch.cos(2.0 * chi))
    assert torch.allclose(ctf, expected, atol=1e-5)


def test_ctf_thickness_router_matches_explicit_1d():
    kwargs = {
        "defocus": 1.5,
        "voltage": 300.0,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.1,
        "phase_shift": 0.0,
        "pixel_size": 8.0,
        "n_samples": 16,
        "oversampling_factor": 1,
    }
    a = calculate_ctf_thickness_1d(False, 100.0, **kwargs)
    b = calculate_ctf_with_thickness("1d", False, 100.0, **kwargs)
    assert torch.allclose(a, b)


def test_ctf_thickness_lpp_shape_and_formulations_differ():
    common = {
        "defocus": 1.5,
        "astigmatism": 0,
        "astigmatism_angle": 0,
        "voltage": 300,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.1,
        "pixel_size": 8,
        "image_shape": (10, 10),
        "rfft": False,
        "fftshift": False,
        "NA": 0.1,
        "laser_wavelength_angstrom": 5000.0,
        "focal_length_angstrom": 1e6,
        "laser_xy_angle_deg": 0.0,
        "laser_xz_angle_deg": 0.0,
        "laser_long_offset_angstrom": 0.0,
        "laser_trans_offset_angstrom": 0.0,
        "laser_polarization_angle_deg": 0.0,
        "peak_phase_deg": 90.0,
    }
    t_angstrom = 200.0
    amp = calculate_ctf_thickness_lpp(False, t_angstrom, **common)
    ps = calculate_ctf_thickness_lpp(True, t_angstrom, **common)
    assert amp.shape == (10, 10)
    assert ps.shape == (10, 10)
    assert torch.all(torch.isfinite(amp))
    assert torch.all(torch.isfinite(ps))
    assert not torch.allclose(amp, ps, atol=1e-3)


def test_ctf_thickness_2d_power_spectrum_ignores_beam_tilt():
    """Power-spectrum CTF is real and unchanged by beam tilt / odd Zernikes."""
    common = {
        "return_power_spectrum": True,
        "sample_thickness_angstrom": 150.0,
        "defocus": 1.5,
        "astigmatism": 0.0,
        "astigmatism_angle": 0.0,
        "voltage": 300.0,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.1,
        "phase_shift": 0.0,
        "pixel_size": 8.0,
        "image_shape": (12, 12),
        "rfft": False,
        "fftshift": False,
    }
    base = calculate_ctf_thickness_2d(**common)
    with_tilt = calculate_ctf_thickness_2d(
        **common,
        beam_tilt_mrad=torch.tensor([[1.5, -0.5]]),
        odd_zernike_coeffs={"Z31c": torch.tensor(0.05)},
    )
    assert torch.allclose(base, with_tilt)
    assert not torch.is_complex(base)


def test_ctf_thickness_invalid_geometry():
    with pytest.raises(ValueError, match="geometry must be"):
        calculate_ctf_with_thickness(
            "3d",
            False,
            100.0,
            defocus=1.5,
            voltage=300.0,
            spherical_aberration=2.7,
            amplitude_contrast=0.1,
            phase_shift=0.0,
            pixel_size=8.0,
            n_samples=8,
            oversampling_factor=1,
        )


def test_ctf_thickness_router_2d_matches_explicit():
    """Cover geometry '2d' dispatch (lines 561-562)."""
    kwargs_2d = {
        "defocus": 1.5,
        "astigmatism": 0.0,
        "astigmatism_angle": 0.0,
        "voltage": 300.0,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.1,
        "phase_shift": 0.0,
        "pixel_size": 8.0,
        "image_shape": (8, 8),
        "rfft": False,
        "fftshift": False,
    }
    a = calculate_ctf_thickness_2d(False, 50.0, **kwargs_2d)
    b = calculate_ctf_with_thickness("2d", False, 50.0, **kwargs_2d)
    assert torch.allclose(a, b)


def test_ctf_thickness_router_lpp_matches_explicit():
    """Cover geometry 'lpp' dispatch (line 567)."""
    common_lpp = {
        "defocus": 1.5,
        "astigmatism": 0,
        "astigmatism_angle": 0,
        "voltage": 300,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.1,
        "pixel_size": 8,
        "image_shape": (10, 10),
        "rfft": False,
        "fftshift": False,
        "NA": 0.1,
        "laser_wavelength_angstrom": 5000.0,
        "focal_length_angstrom": 1e6,
        "laser_xy_angle_deg": 0.0,
        "laser_xz_angle_deg": 0.0,
        "laser_long_offset_angstrom": 0.0,
        "laser_trans_offset_angstrom": 0.0,
        "laser_polarization_angle_deg": 0.0,
        "peak_phase_deg": 90.0,
    }
    a = calculate_ctf_thickness_lpp(False, 100.0, **common_lpp)
    b = calculate_ctf_with_thickness("lpp", False, 100.0, **common_lpp)
    assert torch.allclose(a, b)


@pytest.mark.parametrize("n", [20, 21])
def test_ctf_thickness_1d_image_sidelength_matches_2d_rfft_row(n):
    """With image_sidelength the 1D power spectrum is the ky=0 row of the 2D one."""
    common = {
        "defocus": 1.5,
        "voltage": 300.0,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.07,
        "phase_shift": 0.0,
        "pixel_size": 1.5,
    }
    ps_1d = calculate_ctf_thickness_1d(
        True,
        800.0,
        **common,
        n_samples=n // 2 + 1,
        oversampling_factor=1,
        image_sidelength=n,
    )
    ps_2d = calculate_ctf_thickness_2d(
        True,
        800.0,
        **common,
        astigmatism=0.0,
        astigmatism_angle=0.0,
        image_shape=(n, n),
        rfft=True,
        fftshift=False,
    )
    assert torch.allclose(ps_1d, ps_2d[0], atol=1e-6)
