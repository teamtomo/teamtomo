import importlib

import pytest
import torch

from torch_ctf_estimation.estimate_ctf import (
    CTFEstimationResult,
    estimate_ctf_and_thickness,
)
from torch_ctf_estimation.models import (
    CTFFittingParams,
    OpticalParams,
    ThicknessParams,
)


def default_optical_params(**overrides):
    """Build OpticalParams with test defaults; overrides merged in."""
    p = {
        "pixel_spacing_angstroms": 1.0,
        "voltage_kev": 300.0,
        "spherical_aberration_mm": 2.7,
        "amplitude_contrast_fraction": 0.1,
    }
    p.update(overrides)
    return OpticalParams(**p)


def default_fitting_params(**overrides):
    """Build CTFFittingParams with fast test defaults; overrides merged in."""
    p = {
        "defocus_grid_resolution": (1, 2, 2),
        "frequency_fit_range_angstroms": (30.0, 5.0),
        "defocus_range_microns": (0.5, 3.0),
        "patch_sidelength_angstroms": 384.0,
        "n_iterations_2d": 5,
    }
    p.update(overrides)
    return CTFFittingParams(**p)


def default_thickness_params(**overrides):
    """Build ThicknessParams with fast test defaults; overrides merged in."""
    p = {
        "refine_dim": "none",
        "thickness_range_angstroms": (300.0, 1000.0),
        "thickness_step_angstroms": 350.0,
        "n_iterations": 3,
    }
    p.update(overrides)
    return ThicknessParams(**p)


def test_estimate_ctf_and_thickness_grid_search_only():
    """refine_dim='none' runs the 1D thickness grid search but no joint refine."""
    image = torch.randn(512, 512)
    optical = default_optical_params()
    fitting = default_fitting_params()
    thickness = default_thickness_params(refine_dim="none")

    result = estimate_ctf_and_thickness(
        image, optical, fitting, thickness, device=torch.device("cpu")
    )
    assert isinstance(result, CTFEstimationResult)
    assert result.thickness1d is not None
    assert 300.0 <= result.thickness1d.thickness_angstroms <= 1000.0
    assert result.thickness_joint is None


def test_estimate_ctf_and_thickness_refine_thickness_only():
    """refine_dim='thickness' refines thickness only, defocus stays at the 2D mean."""
    image = torch.randn(512, 512)
    optical = default_optical_params()
    fitting = default_fitting_params()
    thickness = default_thickness_params(refine_dim="thickness")

    result = estimate_ctf_and_thickness(
        image, optical, fitting, thickness, device=torch.device("cpu")
    )
    assert result.thickness1d is not None
    assert result.thickness_joint is not None
    assert 300.0 <= result.thickness_joint.thickness_angstroms <= 1000.0


def test_estimate_ctf_and_thickness_refine_1d():
    """refine_dim='1d' jointly refines scalar defocus and thickness."""
    image = torch.randn(512, 512)
    optical = default_optical_params()
    fitting = default_fitting_params()
    thickness = default_thickness_params(refine_dim="1d")

    result = estimate_ctf_and_thickness(
        image, optical, fitting, thickness, device=torch.device("cpu")
    )
    assert result.thickness_joint is not None
    assert result.result2d.defocus_u is not None
    assert result.result2d.defocus_v is not None
    assert result.result2d.defocus_u - result.result2d.defocus_v == pytest.approx(
        2 * result.result2d.astigmatism
    )


def test_estimate_ctf_and_thickness_refine_2d():
    """refine_dim='2d' jointly refines the 2D defocus field and thickness."""
    image = torch.randn(512, 512)
    optical = default_optical_params()
    fitting = default_fitting_params()
    thickness = default_thickness_params(refine_dim="2d")

    result = estimate_ctf_and_thickness(
        image, optical, fitting, thickness, device=torch.device("cpu")
    )
    assert result.thickness_joint is not None
    assert result.thickness_joint.mean_thickness is not None


def test_estimate_ctf_and_thickness_use_equiphase():
    """use_equiphase runs the equiphase-averaged 1D thickness path without error."""
    image = torch.randn(512, 512)
    optical = default_optical_params()
    fitting = default_fitting_params()
    thickness = default_thickness_params(refine_dim="none", use_equiphase=True)

    result = estimate_ctf_and_thickness(
        image, optical, fitting, thickness, device=torch.device("cpu")
    )
    assert result.thickness1d is not None


def test_estimate_ctf_and_thickness_use_tilt_corrected_ps():
    """use_tilt_corrected_ps runs the tilt-corrected mean PS path without error."""
    image = torch.randn(4, 256, 256)
    optical = default_optical_params()
    fitting = default_fitting_params(
        defocus_grid_resolution=(4, 1, 1),
        patch_sidelength_angstroms=192.0,
    )
    thickness = default_thickness_params(refine_dim="none", use_tilt_corrected_ps=True)

    result = estimate_ctf_and_thickness(
        image, optical, fitting, thickness, device=torch.device("cpu")
    )
    assert result.thickness1d is not None


class _DeviceSeen(Exception):
    """Raised by a stub to report the device it was called with."""


def test_estimate_ctf_and_thickness_defaults_to_image_device(monkeypatch):
    """With device=None, computation runs on the input image's device."""
    module = importlib.import_module("torch_ctf_estimation.estimate_ctf")

    def record_device(image, optics, fitting, laser, device, **kwargs):
        raise _DeviceSeen(device)

    # A hard-coded CUDA default would be chosen if CUDA were available.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(module, "_estimate_defocus", record_device)
    with pytest.raises(_DeviceSeen) as seen:
        estimate_ctf_and_thickness(
            torch.randn(64, 64),
            default_optical_params(),
            default_fitting_params(),
            default_thickness_params(),
        )
    assert seen.value.args[0] == torch.device("cpu")


@pytest.mark.parametrize("use_equiphase", [False, True])
def test_estimate_ctf_and_thickness_whole_image_non_square(use_equiphase):
    """The 1D thickness path takes the real (h, w) of a non-square image."""
    image = torch.randn(96, 160)
    result = estimate_ctf_and_thickness(
        image,
        default_optical_params(pixel_spacing_angstroms=3.0),
        default_fitting_params(
            defocus_grid_resolution=(1, 1, 1),
            frequency_fit_range_angstroms=(40.0, 6.0),
            patch_sidelength_angstroms=-1,
        ),
        default_thickness_params(refine_dim="1d", use_equiphase=use_equiphase),
        device=torch.device("cpu"),
    )
    n_1d = min(96, 160) // 2 + 1
    assert result.thickness1d.frequencies_1d.shape == (n_1d,)
    assert result.thickness1d.powerspectrum_1d.shape == (n_1d,)


def test_thickness_fit_range_sets_the_fitting_pixel_spacing():
    """A thickness fit range finer than the defocus one is reached too."""
    result = estimate_ctf_and_thickness(
        torch.randn(512, 512),
        default_optical_params(),
        default_fitting_params(
            defocus_grid_resolution=(1, 1, 1),
            frequency_fit_range_angstroms=(30.0, 7.0),
        ),
        default_thickness_params(frequency_fit_range_angstroms=(30.0, 4.0)),
        device=torch.device("cpu"),
    )
    assert result.pixel_spacing_angstroms == pytest.approx(2.0)


def test_nyquist_warning_names_the_thickness_fit_range():
    """Only the range that goes past Nyquist is named in the warning."""
    with pytest.warns(UserWarning) as record:
        estimate_ctf_and_thickness(
            torch.randn(512, 512),
            default_optical_params(pixel_spacing_angstroms=2.0),
            default_fitting_params(
                defocus_grid_resolution=(1, 1, 1),
                frequency_fit_range_angstroms=(30.0, 5.0),
            ),
            default_thickness_params(frequency_fit_range_angstroms=(30.0, 3.0)),
            device=torch.device("cpu"),
        )
    messages = [str(w.message) for w in record]
    assert len(messages) == 1
    assert messages[0].startswith(
        "ThicknessParams.frequency_fit_range_angstroms extends to 3 Å"
    )
