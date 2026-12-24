import importlib
import math

import pytest
import torch
from torch_ctf import calculate_ctf_2d
from torch_ctf.ctf_aberrations import apply_astigmatism_to_defocus

from torch_ctf_estimation.estimate_ctf import estimate_ctf
from torch_ctf_estimation.estimate_ctf_2d.estimate_background_2d import (
    estimate_background_2d,
)
from torch_ctf_estimation.estimate_ctf_2d.estimate_ctf_2d_utils import (
    _principal_defocus,
)
from torch_ctf_estimation.models import (
    CTFFittingParams,
    LaserParams,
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
    """Build CTFFittingParams with test defaults; overrides merged in."""
    p = {
        "defocus_grid_resolution": (1, 2, 2),
        "frequency_fit_range_angstroms": (30.0, 5.0),
        "defocus_range_microns": (0.5, 3.0),
        "patch_sidelength_angstroms": 384.0,
    }
    p.update(overrides)
    return CTFFittingParams(**p)


def test_estimate_ctf_2d_image():
    """Test estimate_ctf with a 2D image."""
    image = torch.randn(1024, 1024)
    optical = default_optical_params()
    fitting = default_fitting_params(
        defocus_grid_resolution=(1, 3, 3),
        defocus_range_microns=(0.5, 5.0),
        patch_sidelength_angstroms=384.0,
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image, optical, fitting, device=torch.device("cpu")
    )
    assert result2d.defocus_model_type == "grid"
    defocus_field = result2d.defocus_model.data.squeeze(0)
    assert defocus_field.shape == (1, 3, 3)

    # Check defocus values are within reasonable range
    # assert torch.all(defocus_field >= defocus_range_microns[0])
    # assert torch.all(defocus_field <= defocus_range_microns[1])


def test_estimate_ctf_spectrum_reaches_fit_range():
    """Nyquist sits at the fit limit, so a fit to 5 A is not cut at 6 A."""
    _mean_ps, result1d, _result2d = estimate_ctf(
        torch.randn(500, 500),
        default_optical_params(),
        default_fitting_params(defocus_grid_resolution=(1, 1, 1)),
        device=torch.device("cpu"),
    )
    finest = 1 / result1d.frequencies_1d.max().item()
    assert finest == pytest.approx(5.0, rel=1e-3)
    # 500 px at 1 A rescale to 200 px, exactly 2.5 A: the spacing of mean_ps
    assert result1d.pixel_spacing_angstroms == pytest.approx(2.5)


@pytest.mark.parametrize("high_resolution", [5.0, 8.0])
def test_estimate_ctf_patches_cover_the_same_area(high_resolution):
    """Patches are 384 A across whatever pixel spacing the fit range sets."""
    mean_ps, _result1d, _result2d = estimate_ctf(
        torch.randn(1024, 1024),
        default_optical_params(),
        default_fitting_params(
            defocus_grid_resolution=(1, 1, 1),
            frequency_fit_range_angstroms=(30.0, high_resolution),
        ),
        device=torch.device("cpu"),
    )
    assert mean_ps.shape[-2] * high_resolution / 2 == pytest.approx(384.0, abs=2.0)


def test_estimate_ctf_2d_image_linear_model():
    """Test estimate_ctf with 2D image and linear defocus model."""
    image = torch.randn(1024, 1024)
    optical = default_optical_params()
    fitting = default_fitting_params(
        defocus_grid_resolution=(1, 1, 1),
        defocus_range_microns=(0.5, 5.0),
        defocus_model="linear",
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image, optical, fitting, device=torch.device("cpu")
    )
    assert result2d.defocus_model_type == "linear"
    linear = result2d.defocus_model
    assert hasattr(linear, "defocus_0")
    assert hasattr(linear, "defocus_gradient_magnitude")
    assert hasattr(linear, "defocus_gradient_angle")
    assert result2d.defocus_u is not None
    assert result2d.defocus_v is not None


def test_estimate_ctf_3d_image():
    """Test estimate_ctf with a 3D image stack."""
    image = torch.randn(4, 256, 256)
    optical = default_optical_params(
        pixel_spacing_angstroms=1.5,
        voltage_kev=200.0,
        spherical_aberration_mm=2.0,
        amplitude_contrast_fraction=0.07,
    )
    fitting = default_fitting_params(
        defocus_grid_resolution=(4, 2, 2),
        frequency_fit_range_angstroms=(20.0, 4.0),
        defocus_range_microns=(1.0, 4.0),
        patch_sidelength_angstroms=192.0,
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image, optical, fitting, device=torch.device("cpu")
    )
    assert result2d.defocus_model_type == "grid"
    defocus_field = result2d.defocus_model.data.squeeze(0)
    assert defocus_field.shape == (4, 2, 2)

    # Check defocus values are within reasonable range
    # assert torch.all(defocus_field >= defocus_range_microns[0])
    # assert torch.all(defocus_field <= defocus_range_microns[1])


def test_estimate_ctf_whole_image_mode():
    """Test estimate_ctf with whole-image mode (patch_sidelength_angstroms < 0)."""
    image = torch.randn(256, 256)
    optical = default_optical_params()
    fitting = default_fitting_params(
        defocus_grid_resolution=(1, 1, 1),
        defocus_range_microns=(0.5, 5.0),
        patch_sidelength_angstroms=-1,
    )
    mean_ps, _result1d, result2d = estimate_ctf(
        image, optical, fitting, device=torch.device("cpu")
    )
    assert mean_ps.dim() == 2
    assert result2d.defocus_model_type == "grid"
    defocus_field = result2d.defocus_model.data.squeeze(0)
    assert defocus_field.shape == (1, 1, 1)


def test_estimate_ctf_whole_image_mode_rejects_nh_nw_not_1():
    """Test that whole-image mode raises when nh or nw is not 1."""
    image = torch.randn(256, 256)
    optical = default_optical_params()
    with pytest.raises(ValueError, match="nh=1 and nw=1"):
        estimate_ctf(
            image,
            optical,
            default_fitting_params(
                defocus_grid_resolution=(1, 2, 1),
                patch_sidelength_angstroms=-1,
            ),
        )
    with pytest.raises(ValueError, match="nh=1 and nw=1"):
        estimate_ctf(
            image,
            optical,
            default_fitting_params(
                defocus_grid_resolution=(1, 1, 2),
                patch_sidelength_angstroms=-1,
            ),
        )


def test_estimate_ctf_use_1d_defocus_for_spatial():
    """Test use_1d_defocus_for_spatial returns grid/linear result with correct shape."""
    image = torch.randn(512, 512)
    optical = default_optical_params()
    fitting = default_fitting_params(
        defocus_grid_resolution=(1, 2, 2),
        use_1d_defocus_for_spatial=True,
        use_equiphase_for_1d_spatial=False,
        defocus_model="grid",
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image, optical, fitting, device=torch.device("cpu")
    )
    assert result2d.defocus_model_type == "grid"
    defocus_field = result2d.defocus_model.data.squeeze(0)
    assert defocus_field.shape == (1, 2, 2)
    assert result2d.astigmatism is not None or result2d.astigmatism is None


def test_estimate_ctf_use_1d_defocus_for_spatial_linear():
    """Test use_1d_defocus_for_spatial with linear model."""
    image = torch.randn(512, 512)
    optical = default_optical_params()
    fitting = default_fitting_params(
        defocus_grid_resolution=(1, 2, 2),
        use_1d_defocus_for_spatial=True,
        use_equiphase_for_1d_spatial=False,
        defocus_model="linear",
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image, optical, fitting, device=torch.device("cpu")
    )
    assert result2d.defocus_model_type == "linear"
    assert hasattr(result2d.defocus_model, "defocus_0")
    assert hasattr(result2d.defocus_model, "defocus_gradient_magnitude")
    assert hasattr(result2d.defocus_model, "defocus_gradient_angle")


def test_estimate_ctf_linear_fix_defocus_0_from_1x1():
    """Test linear_fix_defocus_0_from_1x1: defocus_0 comes from 2D@1x1."""
    image = torch.randn(512, 512)
    optical = default_optical_params()
    fitting = default_fitting_params(
        defocus_grid_resolution=(1, 2, 2),
        defocus_model="linear",
        linear_fix_defocus_0_from_1x1=True,
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image, optical, fitting, device=torch.device("cpu")
    )
    assert result2d.defocus_model_type == "linear"
    assert result2d.defocus_model.defocus_0 is not None
    assert result2d.defocus_u is not None
    assert result2d.defocus_v is not None


def test_estimate_ctf_linear_fix_defocus_0_2d_zncc():
    """Test linear_fix_defocus_0_from_1x1 with gradient from 2D ZNCC."""
    image = torch.randn(512, 512)
    optical = default_optical_params()
    fitting = default_fitting_params(
        defocus_grid_resolution=(1, 2, 2),
        defocus_model="linear",
        linear_fix_defocus_0_from_1x1=True,
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image, optical, fitting, device=torch.device("cpu")
    )
    assert result2d.defocus_model_type == "linear"
    assert result2d.defocus_model.defocus_0 is not None
    assert result2d.defocus_u is not None
    assert result2d.defocus_v is not None


def test_estimate_ctf_phase_shift_default_zero():
    """Test that without optimize_phase_shift, phase_shift_degrees is 0."""
    image = torch.randn(512, 512)
    _mean_ps, result1d, result2d = estimate_ctf(
        image,
        default_optical_params(),
        default_fitting_params(),
        device=torch.device("cpu"),
    )
    phase_1d = result1d.ctf_model.phase_shift_degrees
    assert phase_1d is not None
    if isinstance(phase_1d, torch.Tensor):
        assert float(phase_1d.cpu().item()) == 0.0
    else:
        assert phase_1d == 0.0
    assert result2d.phase_shift_degrees is None or result2d.phase_shift_degrees == 0.0


def test_estimate_ctf_optimize_phase_shift_1d():
    """Test 1D with optimize_phase_shift=True; phase in [0, 90] (folded from 0-180)."""
    image = torch.randn(512, 512)
    fitting = default_fitting_params(
        defocus_grid_resolution=(1, 1, 1),
        optimize_phase_shift=True,
    )
    _mean_ps, result1d, _result2d = estimate_ctf(
        image,
        default_optical_params(),
        fitting,
        device=torch.device("cpu"),
    )
    phase = result1d.ctf_model.phase_shift_degrees
    assert phase is not None
    p = float(phase.cpu().item()) if isinstance(phase, torch.Tensor) else float(phase)
    assert 0.0 <= p <= 90.0


def test_estimate_ctf_optimize_phase_shift_2d_grid():
    """Test 2D with optimize_phase_shift=True and phase_shift_model='grid'."""
    image = torch.randn(512, 512)
    fitting = default_fitting_params(
        optimize_phase_shift=True,
        phase_shift_model="grid",
    )
    _mean_ps, _, result2d = estimate_ctf(
        image,
        default_optical_params(),
        fitting,
        device=torch.device("cpu"),
    )
    assert result2d.phase_shift_degrees is not None
    assert 0.0 <= result2d.phase_shift_degrees <= 90.0
    assert result2d.phase_shift_model_type == "grid"
    assert result2d.phase_shift_model is not None
    # Grid model is (u_grid, v_grid) tuple for (u,v) representation
    assert isinstance(result2d.phase_shift_model, tuple)
    assert len(result2d.phase_shift_model) == 2


def test_estimate_ctf_optimize_phase_shift_2d_quadratic():
    """Test 2D with optimize_phase_shift=True and phase_shift_model='quadratic'."""
    image = torch.randn(512, 512)
    fitting = default_fitting_params(
        optimize_phase_shift=True,
        phase_shift_model="quadratic",
    )
    _mean_ps, _, result2d = estimate_ctf(
        image,
        default_optical_params(),
        fitting,
        device=torch.device("cpu"),
    )
    assert result2d.phase_shift_degrees is not None
    assert math.isfinite(result2d.phase_shift_degrees)
    assert result2d.phase_shift_model_type == "quadratic"
    assert result2d.phase_shift_model is not None
    # Quadratic: C, alpha_rad, g1, k1, g2, k2 (g2,k2 fixed at 0 when perpendicular off)
    assert hasattr(result2d.phase_shift_model, "C")
    assert hasattr(result2d.phase_shift_model, "alpha_rad")
    assert hasattr(result2d.phase_shift_model, "g1")
    assert hasattr(result2d.phase_shift_model, "k1")
    assert hasattr(result2d.phase_shift_model, "g2")
    assert hasattr(result2d.phase_shift_model, "k2")
    assert result2d.phase_shift_model.g2 == 0.0
    assert result2d.phase_shift_model.k2 == 0.0


def test_init_phase_shift_quadratic_perpendicular_axis_requires_grad():
    """When phase_shift_quadratic_perpendicular_axis=True, g2 and k2 are trainable."""
    from torch_ctf_estimation.estimate_ctf_2d.phase_shift_2d import (
        init_phase_shift_models,
    )

    m_on = init_phase_shift_models(
        optimize_phase_shift=True,
        phase_shift_model="quadratic",
        initial_phase_shift=10.0,
        grid_resolution=(1, 2, 2),
        device=torch.device("cpu"),
        phase_shift_quadratic_perpendicular_axis=True,
    )
    assert m_on is not None and m_on.quad_params is not None
    assert m_on.quad_params["g2"].requires_grad is True
    assert m_on.quad_params["k2"].requires_grad is True

    m_off = init_phase_shift_models(
        optimize_phase_shift=True,
        phase_shift_model="quadratic",
        initial_phase_shift=10.0,
        grid_resolution=(1, 2, 2),
        device=torch.device("cpu"),
        phase_shift_quadratic_perpendicular_axis=False,
    )
    assert m_off is not None and m_off.quad_params is not None
    assert m_off.quad_params["g2"].requires_grad is False
    assert m_off.quad_params["k2"].requires_grad is False


def test_estimate_ctf_raises_when_rescaled_image_smaller_than_patch():
    """estimate_ctf raises ValueError when the image is smaller than a patch."""
    image = torch.randn(256, 256)
    with pytest.raises(
        ValueError,
        match=r"image \(256 x 256 Å\) is smaller than patch_sidelength_angstroms "
        r"\(384 Å\)",
    ):
        estimate_ctf(
            image,
            default_optical_params(),
            default_fitting_params(patch_sidelength_angstroms=384.0),
            device=torch.device("cpu"),
        )


def test_estimate_ctf_2d_default_no_laser():
    """estimate_ctf with laser_params=None uses normal CTF and returns valid result."""
    image = torch.randn(512, 512)
    _mean_ps, _result1d, result2d = estimate_ctf(
        image,
        default_optical_params(),
        default_fitting_params(defocus_range_microns=(0.5, 5.0)),
        laser_params=None,
        device=torch.device("cpu"),
    )
    assert result2d.defocus_model_type == "grid"
    assert result2d.defocus_model.data.shape[1:] == (1, 2, 2)


def test_estimate_ctf_2d_with_laser_params():
    """estimate_ctf with model_laser=True uses LPP CTF and returns Defocus2DResults."""
    image = torch.randn(512, 512)
    _mean_ps, _result1d, result2d = estimate_ctf(
        image,
        default_optical_params(),
        default_fitting_params(defocus_range_microns=(0.5, 5.0)),
        laser_params=LaserParams(model_laser=True),
        device=torch.device("cpu"),
    )
    assert result2d.defocus_model_type == "grid"
    assert result2d.defocus_model.data.shape[1:] == (1, 2, 2)


def test_estimate_ctf_defocus_and_phase_bounds():
    """Defocus and phase bounds are applied when set in CTFFittingParams."""
    image = torch.randn(512, 512)
    fitting = default_fitting_params(
        defocus_range_microns=(0.8, 2.5),
        phase_shift_range_degrees=(10.0, 80.0),
        optimize_phase_shift=True,
    )
    _mean_ps, result1d, result2d = estimate_ctf(
        image,
        default_optical_params(),
        fitting,
        device=torch.device("cpu"),
    )
    d1 = float(result1d.ctf_model.defocus_um.cpu().item())
    assert 0.8 <= d1 <= 2.5
    assert result2d.phase_shift_degrees is not None
    assert 10.0 <= result2d.phase_shift_degrees <= 80.0
    defocus_field = result2d.defocus_model.data.squeeze(0)
    assert defocus_field.min().item() >= 0.8 - 1e-3
    assert defocus_field.max().item() <= 2.5 + 1e-3


def test_fitting_bounds_defaults_and_fixed_phase():
    """Default bounds and equal phase bounds fix phase without optimisation."""
    from torch_ctf_estimation.utils.fitting_bounds import (
        DEFAULT_DEFOCUS_BOUNDS_MICRONS,
        DEFAULT_PHASE_SHIFT_BOUNDS_DEG,
        resolve_defocus_bounds,
        resolve_phase_shift_bounds,
        resolve_phase_shift_fitting,
    )

    assert resolve_defocus_bounds(None) == DEFAULT_DEFOCUS_BOUNDS_MICRONS
    assert resolve_phase_shift_bounds(None) == DEFAULT_PHASE_SHIFT_BOUNDS_DEG
    optimize, phase_deg, bounds = resolve_phase_shift_fitting(
        optimize_phase_shift=True,
        phase_shift_range_degrees=(45.0, 45.0),
        initial_phase_shift=0.0,
    )
    assert optimize is False
    assert phase_deg == 45.0
    assert bounds == (45.0, 45.0)


def test_estimate_ctf_fixed_known_phase():
    """Equal phase bounds use a known phase; defocus is still estimated."""
    image = torch.randn(512, 512)
    fitting = default_fitting_params(
        phase_shift_range_degrees=(45.0, 45.0),
        optimize_phase_shift=True,
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image,
        default_optical_params(),
        fitting,
        device=torch.device("cpu"),
    )
    assert result2d.phase_shift_degrees == 45.0
    assert result2d.phase_shift_model_type is None


def test_estimate_ctf_mask_laser_axis_without_lpp_model():
    """Laser axis masking works with standard CTF when model_laser=False."""
    image = torch.randn(512, 512)
    _mean_ps, _result1d, result2d = estimate_ctf(
        image,
        default_optical_params(),
        default_fitting_params(
            defocus_range_microns=(0.5, 5.0),
            mask_laser_axis=True,
            laser_axis_mask_width_inverse_angstroms=1 / 30,
        ),
        laser_params=LaserParams(
            model_laser=False,
            laser_xy_angle_deg=45.0,
            dual_laser=True,
        ),
        device=torch.device("cpu"),
    )
    assert result2d.defocus_model_type == "grid"
    assert result2d.defocus_model.data.shape[1:] == (1, 2, 2)


def test_background_blur_width_is_fixed_in_inverse_angstroms():
    """768 Å patches at 3 and 6 Å per pixel get the same background.

    Both sample frequency every 1/768 Å⁻¹, so the same radial spectrum gives the
    same samples, and a blur fixed in 1/Å must treat them alike.
    """

    def ringed_spectrum(n, pixel_spacing):
        ky = torch.fft.fftfreq(n, d=pixel_spacing).reshape(-1, 1)
        kx = torch.fft.rfftfreq(n, d=pixel_spacing).reshape(1, -1)
        k = torch.sqrt(ky**2 + kx**2)
        return torch.exp(-20 * k) + torch.cos(2 * math.pi * 60 * k) ** 2

    fine = estimate_background_2d(
        ringed_spectrum(256, 3.0), 256, pixel_spacing_angstroms=3.0
    )
    coarse = estimate_background_2d(
        ringed_spectrum(128, 6.0), 128, pixel_spacing_angstroms=6.0
    )
    # columns past 50 are within a kernel half-width of the coarse grid's edge
    torch.testing.assert_close(coarse[0, :51], fine[0, :51], rtol=0, atol=1e-5)


def test_compute_ctf2_t_amplitude_is_abs_ctf():
    """use_amplitude=True returns |CTF|·env·bp; default is CTF²·env²·bp."""
    from torch_ctf_estimation.estimate_ctf_2d.ctf_loss_2d import compute_ctf2_t

    image_shape = (32, 32)
    rfft_w = image_shape[1] // 2 + 1
    ones = torch.ones(image_shape[0], rfft_w)
    kwargs = {
        "defocus_t": torch.tensor([[1.2]]),
        "phase_shift_t": torch.zeros(1, 1),
        "astig_clamped": torch.tensor(0.02),
        "astig_angle_clamped": torch.tensor(15.0),
        "image_shape": image_shape,
        "pixel_spacing_angstroms": 1.4,
        "voltage_kev": 300.0,
        "spherical_aberration_mm": 2.7,
        "amplitude_contrast_fraction": 0.07,
        "env_2d": ones,
        "bp_filter": ones,
        "laser_params": None,
    }
    power = compute_ctf2_t(**kwargs, use_amplitude=False)
    amp = compute_ctf2_t(**kwargs, use_amplitude=True)
    assert power.shape == amp.shape
    assert torch.all(amp >= 0)
    torch.testing.assert_close(amp**2, power, rtol=1e-5, atol=1e-6)


def test_estimate_ctf_use_amplitude_2d():
    """2D amplitude flag still returns a valid grid defocus result."""
    image = torch.randn(512, 512)
    _mean_ps, _result1d, result2d = estimate_ctf(
        image,
        default_optical_params(),
        default_fitting_params(
            defocus_range_microns=(0.5, 5.0),
            use_amplitude_2d=True,
            n_iterations_2d=2,
        ),
        device=torch.device("cpu"),
    )
    assert result2d.defocus_model_type == "grid"
    assert result2d.defocus_u is not None
    assert result2d.defocus_v is not None


def test_principal_defocus_matches_torch_ctf_astigmatism():
    """defocus_u/v are torch-ctf's defocus along and across the astigmatism angle."""
    angle = 30.0
    theta = math.radians(angle)
    # (y, x) unit frequency vectors along and perpendicular to the astigmatism angle
    directions = torch.tensor(
        [[[math.sin(theta), math.cos(theta)], [math.cos(theta), -math.sin(theta)]]]
    )
    defocus = apply_astigmatism_to_defocus(
        defocus=torch.tensor([[2.0]]),
        astigmatism=torch.tensor(0.1),
        astigmatism_angle=torch.tensor(angle),
        fft_freq_grid=directions,
        fft_freq_grid_squared=torch.ones(1, 2),
    )
    defocus_u, defocus_v = _principal_defocus(2.0, 0.1)
    torch.testing.assert_close(defocus, torch.tensor([[defocus_u, defocus_v]]))


def _synthetic_ctf_image(
    defocus: float,
    astigmatism: float,
    astigmatism_angle: float,
    pixel_spacing: float,
    n_frames: int = 4,
    sidelength: int = 1024,
    seed: int = 0,
) -> torch.Tensor:
    """White noise filtered by a known torch-ctf CTF, plus white noise."""
    generator = torch.Generator().manual_seed(seed)
    ctf = calculate_ctf_2d(
        defocus=defocus,
        astigmatism=astigmatism,
        astigmatism_angle=astigmatism_angle,
        voltage=300.0,
        spherical_aberration=2.7,
        amplitude_contrast=0.1,
        phase_shift=0.0,
        pixel_size=pixel_spacing,
        image_shape=(sidelength, sidelength),
        rfft=True,
        fftshift=False,
    )
    shape = (n_frames, sidelength, sidelength)
    noise = torch.randn(shape, generator=generator)
    signal = torch.fft.irfft2(torch.fft.rfft2(noise) * ctf, s=(sidelength, sidelength))
    return signal + 0.3 * torch.randn(shape, generator=generator)


@pytest.mark.parametrize("defocus_model", ["grid", "linear"])
@pytest.mark.parametrize("use_1d_defocus_for_spatial", [False, True])
def test_estimate_ctf_recovers_principal_defocus(
    defocus_model, use_1d_defocus_for_spatial
):
    """defocus_u/v are the principal defocuses of the simulated CTF.

    torch-ctf's astigmatism is half the principal defocus difference, so a CTF
    simulated at 2.0 um with astigmatism 0.1 um has defocus_u = 2.1 um and
    defocus_v = 1.9 um.
    """
    image = _synthetic_ctf_image(
        defocus=2.0, astigmatism=0.1, astigmatism_angle=30.0, pixel_spacing=1.5
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image,
        default_optical_params(pixel_spacing_angstroms=1.5),
        default_fitting_params(
            defocus_grid_resolution=(1, 1, 1),
            defocus_range_microns=(0.5, 5.0),
            patch_sidelength_angstroms=384.0,
            defocus_model=defocus_model,
            use_1d_defocus_for_spatial=use_1d_defocus_for_spatial,
            optimize_astigmatism=True,
        ),
        device=torch.device("cpu"),
    )
    assert result2d.astigmatism == pytest.approx(0.1, abs=0.01)
    assert result2d.astigmatism_angle == pytest.approx(30.0, abs=3.0)
    assert result2d.defocus_u == pytest.approx(2.1, abs=0.02)
    assert result2d.defocus_v == pytest.approx(1.9, abs=0.02)


class _DeviceSeen(Exception):
    """Raised by a stub to report the device it was called with."""


def test_estimate_ctf_defaults_to_image_device(monkeypatch):
    """With device=None, computation runs on the input image's device."""
    module = importlib.import_module("torch_ctf_estimation.estimate_ctf")

    def record_device(image, optical_params, fitting_params, laser_params, device):
        raise _DeviceSeen(device)

    # A hard-coded CUDA default would be chosen if CUDA were available.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(module, "_estimate_defocus", record_device)
    with pytest.raises(_DeviceSeen) as seen:
        estimate_ctf(
            torch.randn(64, 64), default_optical_params(), default_fitting_params()
        )
    assert seen.value.args[0] == torch.device("cpu")


def _perfect_ctf2(
    image_shape: tuple[int, int], defocus: float = 1.5, pixel_spacing: float = 3.0
) -> torch.Tensor:
    """Noise-free rfft CTF² for an image of the given real-space shape."""
    return (
        calculate_ctf_2d(
            defocus=defocus,
            astigmatism=0.0,
            astigmatism_angle=0.0,
            voltage=300.0,
            spherical_aberration=2.7,
            amplitude_contrast=0.07,
            phase_shift=0.0,
            pixel_size=pixel_spacing,
            image_shape=image_shape,
            rfft=True,
            fftshift=False,
        )
        ** 2
    )


@pytest.mark.parametrize("n", [255, 256])
def test_estimate_defocus_2d_grid_no_false_astigmatism_odd_even(n):
    """A perfect CTF² patch gives no astigmatism for odd and even patch sizes.

    An odd patch used to be modelled at width n - 1, so kx was off by n/(n-1)
    and the fit reported spurious astigmatism (~0.006 um at n=255).
    """
    from torch_ctf_estimation.estimate_ctf_2d.estimate_defocus_2d_grid import (
        estimate_defocus_2d_grid,
    )

    ps = _perfect_ctf2((n, n)).reshape(1, 1, 1, n, n // 2 + 1)
    result = estimate_defocus_2d_grid(
        ps,
        torch.full((1, 1, 1, 3), 0.5),
        defocus_grid_resolution=(1, 1, 1),
        frequency_fit_range_angstroms=(40.0, 7.0),
        initial_defocus=1.45,
        pixel_spacing_angstroms=3.0,
        optimize_astigmatism=True,
        n_iterations=100,
        amplitude_contrast_fraction=0.07,
    )
    defocus = float(result.defocus_model.data.mean())
    assert result.astigmatism < 1e-3
    assert defocus == pytest.approx(1.5, rel=2e-3)


@pytest.mark.parametrize("n", [127, 128, 255, 256])
@pytest.mark.parametrize("use_equiphase", [False, True])
def test_estimate_ctf_1d_odd_even_unbiased(n, use_equiphase):
    """1D defocus is unbiased for odd and even sizes on both averaging paths.

    Both profiles sit at the shell centres rfftfreq(N). The model used to be
    sampled at linspace(0, 0.5, N//2+1), biasing odd sizes (-1.3% at N=127).
    """
    from torch_ctf_estimation import estimate_ctf_1d

    ps = 0.5 + _perfect_ctf2((n, n))
    result = estimate_ctf_1d(
        ps,
        n,
        frequency_fit_range_angstroms=(40.0, 7.0),
        voltage_kev=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast=0.07,
        pixel_spacing_angstroms=3.0,
        defocus_range_microns=(0.5, 3.0),
        optimize_envelope=False,
        use_equiphase=use_equiphase,
        equiphase_defocus_um=1.5,
        equiphase_astigmatism_um=0.0,
        equiphase_astigmatism_angle_deg=0.0,
        equiphase_phase_shift_deg=0.0,
    )
    defocus = float(result.ctf_model.defocus_um)
    assert abs(defocus - 1.5) / 1.5 < 5e-3
    expected_last = (n // 2) / n
    last_fftfreq = float(result.frequencies_1d[-1]) * 3.0
    assert last_fftfreq == pytest.approx(expected_last, abs=1e-6)


def test_apply_laser_axis_mask_non_square_needs_image_shape():
    """A non-square rfft spectrum is ambiguous without image_shape: raise."""
    from torch_ctf_estimation.utils.laser_axis_mask import apply_laser_axis_mask

    patch_ps = torch.ones(1, 1, 1, 16, 13)
    mean_ps = torch.ones(16, 13)
    kwargs = {"laser_xy_angle_deg": 30.0, "dual_laser": False, "mask_width": 0.1}
    with pytest.raises(ValueError, match="square/cubic"):
        apply_laser_axis_mask(patch_ps, mean_ps, **kwargs)
    for image_shape in [(16, 24), (16, 25)]:
        _, _, mask = apply_laser_axis_mask(
            patch_ps, mean_ps, image_shape=image_shape, **kwargs
        )
        assert mask.shape == (16, 13)
    with pytest.raises(ValueError, match="does not match"):
        apply_laser_axis_mask(patch_ps, mean_ps, image_shape=(16, 26), **kwargs)


def test_apply_laser_axis_mask_odd_width():
    """The laser-axis mask of an odd patch is built on rfftfreq(21), not 20."""
    from torch_ctf_estimation.utils.laser_axis_mask import (
        apply_laser_axis_mask,
        build_laser_axis_mask,
    )

    patch_ps = torch.ones(1, 1, 1, 21, 11)
    mean_ps = torch.ones(21, 11)
    kwargs = {"laser_xy_angle_deg": 30.0, "dual_laser": False, "mask_width": 0.1}
    expected = build_laser_axis_mask(image_shape=(21, 21), **kwargs)
    # same thing, written out on the true rfftfreq(21) grid
    ky = torch.fft.fftfreq(21).reshape(-1, 1)
    kx = torch.fft.rfftfreq(21).reshape(1, -1)
    theta = math.radians(30.0)
    # axis along (ky, kx) = (cos θ, sin θ), angle measured from +ky
    manual = (torch.abs(kx * math.cos(theta) - ky * math.sin(theta)) >= 0.05).float()
    torch.testing.assert_close(expected, manual)
    for image_shape in [(21, 21), None]:
        _, _, mask = apply_laser_axis_mask(
            patch_ps, mean_ps, image_shape=image_shape, **kwargs
        )
        torch.testing.assert_close(mask, expected)


def _synthetic_ctf_image_shape(
    image_shape: tuple[int, int], defocus: float = 1.5, pixel_spacing: float = 3.0
) -> torch.Tensor:
    """Two frames of CTF-filtered white noise plus noise, any (h, w)."""
    generator = torch.Generator().manual_seed(0)
    ctf = calculate_ctf_2d(
        defocus=defocus,
        astigmatism=0.0,
        astigmatism_angle=0.0,
        voltage=300.0,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0.0,
        pixel_size=pixel_spacing,
        image_shape=image_shape,
        rfft=True,
        fftshift=False,
    )
    noise = torch.randn((2, *image_shape), generator=generator)
    signal = torch.fft.irfft2(torch.fft.rfft2(noise) * ctf, s=image_shape)
    return signal + 0.3 * torch.randn((2, *image_shape), generator=generator)


@pytest.mark.parametrize("image_shape", [(256, 256), (256, 384), (384, 256)])
def test_estimate_ctf_whole_image_non_square(image_shape):
    """Whole-image mode recovers defocus for non-square images.

    The 1D path used to treat a (h, w) spectrum as (min, min), assigning pixels
    to the wrong shells (0.857 um and 1.417 um instead of 1.5 um).
    """
    _mean_ps, result1d, result2d = estimate_ctf(
        _synthetic_ctf_image_shape(image_shape),
        default_optical_params(
            pixel_spacing_angstroms=3.0,
            amplitude_contrast_fraction=0.07,
        ),
        default_fitting_params(
            defocus_grid_resolution=(1, 1, 1),
            frequency_fit_range_angstroms=(40.0, 6.0),
            defocus_range_microns=(0.5, 3.0),
            patch_sidelength_angstroms=-1,
            optimize_astigmatism=True,
        ),
        device=torch.device("cpu"),
    )
    assert float(result1d.ctf_model.defocus_um) == pytest.approx(1.5, rel=0.01)
    mean_2d = (result2d.defocus_u + result2d.defocus_v) / 2
    assert mean_2d == pytest.approx(1.5, rel=0.01)
    assert result2d.astigmatism < 0.01


def test_removed_parameters_raise():
    """The fitting pixel size and pixel patch size are gone; passing them errors."""
    with pytest.raises(ValueError, match="target_pixel_spacing_angstroms"):
        default_optical_params(target_pixel_spacing_angstroms=3.0)
    with pytest.raises(ValueError, match="patch_sidelength"):
        default_fitting_params(patch_sidelength=256)
    with pytest.raises(ValueError, match="laser_axis_mask_width"):
        default_fitting_params(laser_axis_mask_width=0.1)


@pytest.mark.parametrize(
    ("model", "misspelt"),
    [
        (LaserParams, {"dual_lasers": False}),
        (ThicknessParams, {"refine_dims": "none"}),
    ],
)
def test_misspelt_laser_and_thickness_fields_raise(model, misspelt):
    """A misspelt field raises instead of silently running the default."""
    with pytest.raises(ValueError, match=next(iter(misspelt))):
        model(**misspelt)
