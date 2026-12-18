"""Astigmatism search and the start of the 2D fits it sets."""

import importlib

import pytest
import torch
from torch_ctf import calculate_ctf_2d

from torch_ctf_estimation.estimate_ctf import estimate_ctf
from torch_ctf_estimation.estimate_ctf_2d.search_astigmatism_2d import (
    MIN_START_ASTIGMATISM_UM,
    search_astigmatism_2d,
    start_astigmatism_um,
)
from torch_ctf_estimation.models import CTFFittingParams, OpticalParams

# The package re-exports the estimate_ctf function under the module's name.
estimate_ctf_module = importlib.import_module("torch_ctf_estimation.estimate_ctf")

PIXEL_A = 1.4
DEFOCUS_UM = 1.2
# torch-ctf astigmatism (half of defocus_u - defocus_v): u - v = 300 A. Below the
# 2D fits' default start of 0.05 um, where they used to collapse to 0.
ASTIG_UM = 0.015


def _ctf(shape: tuple[int, int], angle_deg: float) -> torch.Tensor:
    return calculate_ctf_2d(
        defocus=DEFOCUS_UM,
        astigmatism=ASTIG_UM,
        astigmatism_angle=angle_deg,
        voltage=300.0,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0.0,
        pixel_size=PIXEL_A,
        image_shape=shape,
        rfft=True,
        fftshift=False,
    )


def _astigmatic_image(shape: tuple[int, int], angle_deg: float) -> torch.Tensor:
    """White noise filtered by an astigmatic CTF, plus a white noise floor."""
    gen = torch.Generator().manual_seed(3)
    noise = torch.randn(shape, generator=gen)
    signal = torch.fft.irfft2(torch.fft.rfft2(noise) * _ctf(shape, angle_deg), s=shape)
    return signal + 0.3 * torch.randn(shape, generator=gen)


def _optical() -> OpticalParams:
    return OpticalParams(
        pixel_spacing_angstroms=PIXEL_A,
        voltage_kev=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast_fraction=0.07,
        target_pixel_spacing_angstroms=PIXEL_A,
    )


def _fitting(**overrides) -> CTFFittingParams:
    params = {
        "defocus_grid_resolution": (1, 1, 1),
        "frequency_fit_range_angstroms": (30.0, 5.0),
        "defocus_range_microns": (0.3, 3.0),
        "patch_sidelength": 256,
        "optimize_envelope_1d": False,
        "n_iterations_2d": 100,
    }
    params.update(overrides)
    return CTFFittingParams(**params)


def _uv_and_angle(result2d) -> tuple[float, float]:
    u_minus_v_a = (float(result2d.defocus_u) - float(result2d.defocus_v)) * 1.0e4
    return u_minus_v_a, float(result2d.astigmatism_angle) % 180.0


@pytest.mark.parametrize("angle_deg", [20.0, 110.0])
def test_search_recovers_model_spectrum(angle_deg):
    shape = (256, 256)
    gen = torch.Generator().manual_seed(1)
    spectrum = _ctf(shape, angle_deg) ** 2
    spectrum = spectrum + 0.2 * torch.rand(spectrum.shape, generator=gen)
    astig_um, found_angle, cc = search_astigmatism_2d(
        patch_power_spectra=spectrum[None, None, None],
        defocus_um=DEFOCUS_UM,
        phase_shift_deg=0.0,
        frequency_fit_range_angstroms=(30.0, 5.0),
        pixel_spacing_angstroms=PIXEL_A,
        voltage_kev=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast_fraction=0.07,
        max_astigmatism_um=0.25,
        astigmatism_step_um=0.0025,
    )
    assert astig_um == pytest.approx(ASTIG_UM, abs=0.0006)
    assert found_angle == pytest.approx(angle_deg, abs=1.5)
    assert cc > 0.5


def test_search_rejects_bad_steps():
    spectrum = torch.ones(1, 1, 1, 64, 33)
    kwargs = {
        "patch_power_spectra": spectrum,
        "defocus_um": DEFOCUS_UM,
        "phase_shift_deg": 0.0,
        "frequency_fit_range_angstroms": (30.0, 5.0),
        "pixel_spacing_angstroms": PIXEL_A,
        "voltage_kev": 300.0,
        "spherical_aberration_mm": 2.7,
        "amplitude_contrast_fraction": 0.07,
    }
    with pytest.raises(ValueError):
        search_astigmatism_2d(
            max_astigmatism_um=0.0, astigmatism_step_um=0.01, **kwargs
        )
    with pytest.raises(ValueError):
        search_astigmatism_2d(max_astigmatism_um=0.1, astigmatism_step_um=0.0, **kwargs)


def test_start_astigmatism_never_zero():
    """The 2D fits replace a start of 0 with 0.05 um, so 0 is raised instead."""
    assert start_astigmatism_um(0.0) == MIN_START_ASTIGMATISM_UM
    assert start_astigmatism_um(0.02) == 0.02


def test_fitting_params_astigmatism_defaults():
    params = _fitting()
    assert params.astigmatism_search is True
    assert params.astigmatism_search_max_angstroms == 5000.0
    assert params.astigmatism_search_step_angstroms == 50.0
    assert params.astigmatism_lr_angstroms == 20.0
    assert params.astigmatism_angle_lr == 0.01


@pytest.mark.parametrize(
    ("shape", "angle_deg"),
    [((768, 768), 30.0), ((768, 1088), 120.0)],
)
def test_estimate_ctf_recovers_small_astigmatism(shape, angle_deg):
    """300 A of u - v, below the old 1,000 A start, on square and non-square images.

    Without the search the 2D fit returned 0 A here.
    """
    _mean_ps, _result1d, result2d = estimate_ctf(
        _astigmatic_image(shape, angle_deg),
        _optical(),
        _fitting(),
        device=torch.device("cpu"),
    )
    u_minus_v_a, angle = _uv_and_angle(result2d)
    assert u_minus_v_a == pytest.approx(2.0e4 * ASTIG_UM, abs=30.0)
    assert angle == pytest.approx(angle_deg, abs=3.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_1d_defocus_for_spatial": True, "use_equiphase_for_1d_spatial": False},
        {
            "defocus_grid_resolution": (1, 2, 2),
            "defocus_model": "linear",
            "linear_fix_defocus_0_from_1x1": True,
        },
    ],
    ids=["1d_spatial", "linear_1x1"],
)
def test_estimate_ctf_1x1_routes_start_from_search(overrides):
    """The 1x1 fits (1D-spatial and linear defocus_0) also start from the search."""
    _mean_ps, _result1d, result2d = estimate_ctf(
        _astigmatic_image((768, 768), 30.0),
        _optical(),
        _fitting(**overrides),
        device=torch.device("cpu"),
    )
    u_minus_v_a, angle = _uv_and_angle(result2d)
    assert u_minus_v_a == pytest.approx(2.0e4 * ASTIG_UM, abs=30.0)
    assert angle == pytest.approx(30.0, abs=3.0)


def test_search_off_keeps_the_old_start(monkeypatch):
    """With astigmatism_search False the search is not run."""

    def _fail(**_kwargs):
        raise AssertionError("search_astigmatism_2d should not run")

    monkeypatch.setattr(estimate_ctf_module, "search_astigmatism_2d", _fail)
    _mean_ps, _result1d, result2d = estimate_ctf(
        _astigmatic_image((512, 512), 30.0),
        _optical(),
        _fitting(astigmatism_search=False, n_iterations_2d=5),
        device=torch.device("cpu"),
    )
    assert result2d.astigmatism is not None
