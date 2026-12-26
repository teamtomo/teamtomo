"""The linear defocus model must report a gradient that reproduces the fitted field."""

import importlib
import math

import pytest
import torch
from torch_ctf import calculate_ctf_2d

from torch_ctf_estimation.estimate_ctf import _tilt_corrected_mean_ps, estimate_ctf
from torch_ctf_estimation.estimate_ctf_2d import search_linear_gradient_2d
from torch_ctf_estimation.models import (
    CTFFittingParams,
    LinearDefocusModel,
    OpticalParams,
)
from torch_ctf_estimation.utils.patches import extract_ctf_patches

PIXEL_SPACING = 2.0
SIDELENGTH = 768
BLOCKS = 12
DEFOCUS_0 = 2.0
GRADIENT = 0.6  # µm per normalised unit

# the package re-exports the function under the module's name
estimate_ctf_module = importlib.import_module("torch_ctf_estimation.estimate_ctf")


def _linear_defocus(
    model_angle_deg: float, row: float, col: float, gradient: float = GRADIENT
) -> float:
    """Defocus of the package's linear model; row and col are normalised to [0, 1]."""
    angle = math.radians(model_angle_deg)
    projected = (row - 0.5) * math.cos(angle) + (col - 0.5) * math.sin(angle)
    return DEFOCUS_0 + gradient * projected


def _tilted_ctf_image(
    model_angle_deg: float,
    seed: int = 0,
    sidelength: int = SIDELENGTH,
    gradient: float = GRADIENT,
    noise_std: float = 0.3,
) -> torch.Tensor:
    """Noise filtered by a CTF whose defocus varies linearly, built block by block."""
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((sidelength, sidelength), generator=generator)
    spectrum = torch.fft.rfft2(noise)
    image = torch.zeros(sidelength, sidelength)
    block = sidelength // BLOCKS
    for i in range(BLOCKS):
        for j in range(BLOCKS):
            defocus = _linear_defocus(
                model_angle_deg, (i + 0.5) / BLOCKS, (j + 0.5) / BLOCKS, gradient
            )
            ctf = calculate_ctf_2d(
                defocus=defocus,
                astigmatism=0.0,
                astigmatism_angle=0.0,
                voltage=300.0,
                spherical_aberration=2.7,
                amplitude_contrast=0.1,
                phase_shift=0.0,
                pixel_size=PIXEL_SPACING,
                image_shape=(sidelength, sidelength),
                rfft=True,
                fftshift=False,
            )
            filtered = torch.fft.irfft2(spectrum * ctf, s=(sidelength, sidelength))
            rows = slice(i * block, (i + 1) * block)
            cols = slice(j * block, (j + 1) * block)
            image[rows, cols] = filtered[rows, cols]
    return image + noise_std * torch.randn(
        (sidelength, sidelength), generator=generator
    )


@pytest.mark.parametrize(
    ("angle_deg", "magnitude", "expected_angle", "expected_magnitude"),
    [
        (30.0, 1.0, 30.0, 1.0),
        (210.0, 1.0, 30.0, -1.0),
        (-30.0, 1.0, 150.0, -1.0),
        (-150.0, -2.0, 30.0, 2.0),
        (180.0, 0.5, 0.0, -0.5),
    ],
)
def test_fold_gradient_direction_keeps_the_same_field(
    angle_deg, magnitude, expected_angle, expected_magnitude
):
    """Folding into [0, 180) flips the magnitude so the gradient vector is unchanged."""
    from torch_ctf_estimation.estimate_ctf_2d.estimate_ctf_2d_utils import (
        _fold_gradient_direction,
    )

    angle, mag = _fold_gradient_direction(angle_deg, magnitude)
    assert angle == pytest.approx(expected_angle)
    assert mag == pytest.approx(expected_magnitude)
    assert 0.0 <= angle < 180.0

    # the folded pair describes the same gradient vector
    def vector(a, m):
        return (m * math.cos(math.radians(a)), m * math.sin(math.radians(a)))

    assert vector(angle, mag) == pytest.approx(vector(angle_deg, magnitude), abs=1e-9)


def test_linear_summary_averages_knots_as_vectors():
    """Knots whose angles straddle 0/180 degrees average to the shared gradient.

    Folding each knot and then averaging angles and magnitudes separately sent these
    knots to 90 degrees with zero magnitude.
    """
    from torch_cubic_spline_grids import CubicCatmullRomGrid1d

    from torch_ctf_estimation.estimate_ctf_2d.estimate_defocus_2d_linear import (
        _linear_final_scalars,
        _LinearDefocusParams,
    )

    angles = torch.deg2rad(torch.tensor([-2.0, -1.0, 1.0, 2.0]))
    params = _LinearDefocusParams(
        defocus_0_fixed=None,
        defocus_0_param=None,
        grad_mag_param=None,
        grad_angle_u=None,
        grad_angle_v=None,
        defocus_0_spline_1d=CubicCatmullRomGrid1d.from_grid_data(
            torch.full((4,), DEFOCUS_0)
        ),
        grad_mag_spline_1d=CubicCatmullRomGrid1d.from_grid_data(
            torch.full((4,), GRADIENT)
        ),
        grad_angle_u_spline_1d=CubicCatmullRomGrid1d.from_grid_data(torch.cos(angles)),
        grad_angle_v_spline_1d=CubicCatmullRomGrid1d.from_grid_data(torch.sin(angles)),
    )
    _d0, grad_mag, grad_angle, *_ = _linear_final_scalars(params, torch.tensor(0.0))
    expected_mag = GRADIENT * float(torch.cos(angles).mean())
    gradient = (
        grad_mag * math.cos(math.radians(grad_angle)),
        grad_mag * math.sin(math.radians(grad_angle)),
    )
    assert gradient == pytest.approx((expected_mag, 0.0), abs=1e-6)


@pytest.mark.parametrize("use_1d_defocus_for_spatial", [False, True])
@pytest.mark.parametrize("model_angle_deg", [60.0, -120.0])
def test_linear_model_reproduces_gradient_direction(
    model_angle_deg, use_1d_defocus_for_spatial
):
    """The returned model matches the true defocus at both ends of the gradient.

    Fitted directions outside [0, 180) used to be folded into that range without
    flipping the magnitude, which reversed the reported gradient. The per-patch 1D
    path used to refine every patch from the centre defocus without a search, so
    patches stayed near the centre and most of the gradient was lost.
    """
    image = _tilted_ctf_image(model_angle_deg)
    optical = OpticalParams(
        pixel_spacing_angstroms=PIXEL_SPACING,
        amplitude_contrast_fraction=0.1,
        target_pixel_spacing_angstroms=PIXEL_SPACING,
    )
    fitting = CTFFittingParams(
        defocus_grid_resolution=(1, 3, 3),
        frequency_fit_range_angstroms=(30.0, 5.0),
        defocus_range_microns=(0.5, 4.0),
        patch_sidelength=128,
        defocus_model="linear",
        optimize_astigmatism=False,
        use_1d_defocus_for_spatial=use_1d_defocus_for_spatial,
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image, optical, fitting, device=torch.device("cpu")
    )
    model = result2d.defocus_model
    assert 0.0 <= model.defocus_gradient_angle < 180.0
    angle = math.radians(model_angle_deg)
    fitted_angle = math.radians(model.defocus_gradient_angle)
    fitted_cos, fitted_sin = math.cos(fitted_angle), math.sin(fitted_angle)
    expected, fitted = [], []
    for sign in (1.0, -1.0):
        row = 0.5 + sign * 0.4 * math.cos(angle)
        col = 0.5 + sign * 0.4 * math.sin(angle)
        expected.append(_linear_defocus(model_angle_deg, row, col))
        fitted.append(
            model.defocus_0
            + model.defocus_gradient_magnitude
            * ((row - 0.5) * fitted_cos + (col - 0.5) * fitted_sin)
        )
    assert fitted == pytest.approx(expected, abs=0.06)


def _patch_positions(gh: int, gw: int) -> torch.Tensor:
    """``(1, gh, gw, 3)`` normalised positions ``(t, row, col)`` of a patch grid."""
    rows = torch.linspace(0.0, 1.0, gh + 2)[1:-1]
    cols = torch.linspace(0.0, 1.0, gw + 2)[1:-1]
    grid_rows, grid_cols = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack([torch.full_like(grid_rows, 0.5), grid_rows, grid_cols], dim=-1)[
        None
    ]


def _ctf2_patches(
    positions: torch.Tensor, model_angle_deg: float, sidelength: int = 128
) -> torch.Tensor:
    """Noise-free CTF^2 spectra ``(1, gh, gw, h, w // 2 + 1)`` at the local defocus."""
    _t, gh, gw, _ = positions.shape
    spectra = torch.empty(1, gh, gw, sidelength, sidelength // 2 + 1)
    for i in range(gh):
        for j in range(gw):
            _, row, col = positions[0, i, j].tolist()
            ctf = calculate_ctf_2d(
                defocus=_linear_defocus(model_angle_deg, row, col),
                astigmatism=0.0,
                astigmatism_angle=0.0,
                voltage=300.0,
                spherical_aberration=2.7,
                amplitude_contrast=0.1,
                phase_shift=0.0,
                pixel_size=PIXEL_SPACING,
                image_shape=(sidelength, sidelength),
                rfft=True,
                fftshift=False,
            )
            spectra[0, i, j] = ctf**2
    return spectra


def _search(spectra: torch.Tensor, positions: torch.Tensor):
    return search_linear_gradient_2d(
        patch_power_spectra=spectra,
        normalised_patch_positions=positions,
        defocus_um=DEFOCUS_0,
        # 1 um, so that GRADIENT is a tilt of 31 degrees (the search stops at 70)
        image_extent_angstroms=1.0e4,
        phase_shift_deg=0.0,
        frequency_fit_range_angstroms=(30.0, 8.0),
        pixel_spacing_angstroms=PIXEL_SPACING,
        voltage_kev=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast_fraction=0.1,
        image_shape=(spectra.shape[-2], spectra.shape[-2]),
    )


@pytest.mark.parametrize("model_angle_deg", [60.0, 240.0])
def test_search_returns_the_folded_linear_model(model_angle_deg):
    """The searched plane is in the linear model's convention: angle in [0, 180)."""
    positions = _patch_positions(3, 3)
    defocus_0, magnitude, angle = _search(
        _ctf2_patches(positions, model_angle_deg), positions
    )
    assert 0.0 <= angle < 180.0
    # 240 degrees folds to 60 with a negative magnitude
    assert magnitude * (1.0 if model_angle_deg < 180.0 else -1.0) > 0.0
    assert defocus_0 == pytest.approx(DEFOCUS_0, abs=0.02)
    # the same gradient vector, to within the search's 5 degree and 0.04 um steps
    fitted = (
        magnitude * math.cos(math.radians(angle)),
        magnitude * math.sin(math.radians(angle)),
    )
    expected = (
        GRADIENT * math.cos(math.radians(model_angle_deg)),
        GRADIENT * math.sin(math.radians(model_angle_deg)),
    )
    assert fitted == pytest.approx(expected, abs=0.08)


@pytest.mark.parametrize(("gh", "gw"), [(1, 7), (7, 1)])
def test_search_rejects_collinear_patches(gh, gw):
    """One row or column of patches only defines the gradient along that line."""
    positions = _patch_positions(gh, gw)
    with pytest.raises(ValueError, match="collinear"):
        _search(_ctf2_patches(positions, 30.0), positions)


def test_single_row_of_patches_skips_the_gradient_search(monkeypatch):
    """estimate_ctf only searches the plane when the patch grid is at least 2x2."""

    def _fail(**_kwargs):
        raise AssertionError("searched the gradient on a single row of patches")

    monkeypatch.setattr(estimate_ctf_module, "search_linear_gradient_2d", _fail)
    image = _tilted_ctf_image(30.0)[:160]  # one row of 128 px patches
    _mean_ps, _result1d, result2d = estimate_ctf(
        image,
        OpticalParams(
            pixel_spacing_angstroms=PIXEL_SPACING,
            amplitude_contrast_fraction=0.1,
            target_pixel_spacing_angstroms=PIXEL_SPACING,
        ),
        CTFFittingParams(
            defocus_grid_resolution=(1, 1, 1),
            frequency_fit_range_angstroms=(30.0, 5.0),
            defocus_range_microns=(0.5, 4.0),
            patch_sidelength=128,
            defocus_model="linear",
            n_iterations_2d=5,
        ),
        device=torch.device("cpu"),
    )
    assert result2d.defocus_model_type == "linear"
    _patches, centers, _shape, _whole = extract_ctf_patches(
        image[None], patch_sidelength=128, defocus_grid_resolution=(1, 1, 1)
    )
    assert centers.shape[1] == 1
    assert centers.shape[2] > 1


def test_zero_searched_gradient_keeps_the_fit_defaults(monkeypatch):
    """With no gradient found, the fit keeps its own gradient start and steps."""
    calls = []

    def _flat(**kwargs):
        return kwargs["defocus_um"], 0.0, 0.0

    def _spy(**kwargs):
        calls.append(kwargs)
        return real_estimate_ctf_2d(**kwargs)

    real_estimate_ctf_2d = estimate_ctf_module.estimate_ctf_2d
    monkeypatch.setattr(estimate_ctf_module, "search_linear_gradient_2d", _flat)
    monkeypatch.setattr(estimate_ctf_module, "estimate_ctf_2d", _spy)
    estimate_ctf(
        _tilted_ctf_image(30.0, gradient=0.0),
        OpticalParams(
            pixel_spacing_angstroms=PIXEL_SPACING,
            amplitude_contrast_fraction=0.1,
            target_pixel_spacing_angstroms=PIXEL_SPACING,
        ),
        CTFFittingParams(
            defocus_grid_resolution=(1, 3, 3),
            frequency_fit_range_angstroms=(30.0, 5.0),
            defocus_range_microns=(0.5, 4.0),
            patch_sidelength=128,
            defocus_model="linear",
            n_iterations_2d=5,
        ),
        device=torch.device("cpu"),
    )
    (kwargs,) = calls
    assert "defocus_gradient_angle_lr" not in kwargs
    assert "initial_defocus_gradient_magnitude" not in kwargs


def _quadratic_patches(
    positions: torch.Tensor,
    gradient: LinearDefocusModel,
    sidelength: int,
    axis_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Spectra ``d_local * |k|^2``, which rescale to ``d_0 * |k|^2``; and ``|k|^2``.

    Thin-specimen Thon rings depend on ``defocus * |k|^2``, so this is how a patch
    spectrum changes with defocus. Masked pixels hold -1, as the laser-axis strips do
    after background subtraction.
    """
    k2 = (torch.fft.fftfreq(sidelength)[:, None] ** 2) + (
        torch.fft.rfftfreq(sidelength)[None, :] ** 2
    )
    angle = math.radians(gradient.defocus_gradient_angle)
    offsets = positions[0, ..., 1:] - 0.5
    local = gradient.defocus_0 + gradient.defocus_gradient_magnitude * (
        offsets[..., 0] * math.cos(angle) + offsets[..., 1] * math.sin(angle)
    )
    spectra = local[..., None, None] * k2
    if axis_mask is not None:
        spectra = torch.where(axis_mask > 0.5, spectra, torch.full_like(spectra, -1.0))
    return spectra[None], k2


@pytest.mark.parametrize("magnitude", [0.6, 1.84])
@pytest.mark.parametrize("with_axis_mask", [False, True])
def test_tilt_corrected_mean_uses_only_valid_reads(magnitude, with_axis_mask):
    """Each rescaled patch counts only where it read real, unmasked data.

    Patches whose spectrum would be rescaled beyond a factor of 2 are left out
    (magnitude 1.84 puts a row of patches at 0.04 um, a factor of 3.5), reads
    beyond Nyquist are not clamped onto the edge, and reads of the laser-axis strips
    are left out, so every valid pixel of the mean is ``d_0 * |k|^2``.
    """
    sidelength = 64
    positions = _patch_positions(3, 3)
    gradient = LinearDefocusModel(
        defocus_0=0.5, defocus_gradient_magnitude=magnitude, defocus_gradient_angle=0.0
    )
    axis_mask = None
    if with_axis_mask:
        axis_mask = torch.ones(sidelength, sidelength // 2 + 1)
        axis_mask[:, :3] = 0.0
    spectra, k2 = _quadratic_patches(positions, gradient, sidelength, axis_mask)
    result = _tilt_corrected_mean_ps(
        patch_ps=spectra,
        positions=positions,
        gradient=gradient,
        defocus_bounds=(0.0, 10.0),
        axis_mask=axis_mask,
        patch_shape=(sidelength, sidelength),
    )
    assert result is not None
    valid = (result.mask > 0.5) & (k2 > 0.01)
    expected = gradient.defocus_0 * k2
    assert valid.float().mean() > 0.5
    torch.testing.assert_close(
        result.power_spectrum[valid], expected[valid], rtol=0.03, atol=0.0
    )
    if axis_mask is not None:
        assert not result.mask[axis_mask < 0.5].any()


def test_tilt_corrected_mean_falls_back_when_most_patches_are_near_focus():
    """Too few patches within a factor of 2 of the centre defocus gives None.

    The rows of patches sit at -1.5, 0.5 and 2.5 um. The first is clamped to the
    defocus bounds rather than folded to +1.5 um (which would be kept), and the last
    is rescaled by a factor of 0.45, so only one row of three is left.
    """
    positions = _patch_positions(3, 3)
    gradient = LinearDefocusModel(
        defocus_0=0.5, defocus_gradient_magnitude=8.0, defocus_gradient_angle=0.0
    )
    spectra, _k2 = _quadratic_patches(positions, gradient, 32, None)
    assert (
        _tilt_corrected_mean_ps(
            patch_ps=spectra,
            positions=positions,
            gradient=gradient,
            defocus_bounds=(0.0, 10.0),
            axis_mask=None,
            patch_shape=(32, 32),
        )
        is None
    )


@pytest.mark.parametrize(
    ("seed", "model_angle_deg", "noise_std", "fix_defocus_0_from_1x1", "axis_tol"),
    [
        pytest.param(0, 90.0, 4.0, False, 5.0, marks=pytest.mark.slow),
        pytest.param(1, 90.0, 4.0, False, 5.0, marks=pytest.mark.slow),
        (0, 90.0, 4.0, True, 5.0),
        (0, 62.0, 1.0, False, 1.0),
    ],
)
def test_steep_tilt_is_not_fitted_as_astigmatism(
    seed, model_angle_deg, noise_std, fix_defocus_0_from_1x1, axis_tol
):
    """A noisy image of a specimen tilted by 60 degrees, without astigmatism.

    The astigmatism search used to run on the patch-mean spectrum, which the defocus
    gradient smears: it returned a false astigmatism above 0.1 um, and the linear fit
    stayed near zero gradient (a specimen tilt of about 20 degrees). With
    ``linear_fix_defocus_0_from_1x1`` the 1x1 fit must not bring the smeared mean back.
    62 degrees is off the search's 5 degree grid, so the fit must refine the
    direction; it runs at lower noise, where the fit is accurate to well under the
    grid step (at noise 4 the axis scatters by about 4 degrees for any start).
    """
    sidelength = 1536
    tilt_deg = 60.0
    extent_um = (sidelength - 1) * PIXEL_SPACING * 1e-4
    image = _tilted_ctf_image(
        model_angle_deg,
        seed=seed,
        sidelength=sidelength,
        gradient=math.tan(math.radians(tilt_deg)) * extent_um,
        noise_std=noise_std,
    )
    _mean_ps, _result1d, result2d = estimate_ctf(
        image,
        OpticalParams(
            pixel_spacing_angstroms=PIXEL_SPACING,
            amplitude_contrast_fraction=0.1,
            target_pixel_spacing_angstroms=PIXEL_SPACING,
        ),
        CTFFittingParams(
            defocus_grid_resolution=(1, 1, 1),
            frequency_fit_range_angstroms=(40.0, 5.0),
            defocus_range_microns=(0.5, 6.0),
            defocus_model="linear",
            linear_fix_defocus_0_from_1x1=fix_defocus_0_from_1x1,
        ),
        device=torch.device("cpu"),
    )
    assert result2d.tilt_magnitude_deg == pytest.approx(tilt_deg, abs=3.0)
    assert result2d.astigmatism < 0.03
    # the model's gradient runs along (col, row) = (sin a, cos a); the tilt axis
    # angle is that direction measured from +x (columns) towards +y (rows)
    expected_axis = (90.0 - model_angle_deg) % 180.0
    axis_error = (result2d.tilt_axis_angle_deg - expected_axis + 90.0) % 180.0 - 90.0
    assert abs(axis_error) < axis_tol
