"""The linear defocus model must report a gradient that reproduces the fitted field."""

import math

import pytest
import torch
from torch_ctf import calculate_ctf_2d

from torch_ctf_estimation.estimate_ctf import estimate_ctf
from torch_ctf_estimation.models import CTFFittingParams, OpticalParams

PIXEL_SPACING = 2.0
SIDELENGTH = 768
BLOCKS = 12
DEFOCUS_0 = 2.0
GRADIENT = 0.6  # µm per normalised unit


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
@pytest.mark.parametrize("model_angle_deg", [60.0, 150.0, -30.0, -120.0])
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


@pytest.mark.parametrize("seed", [0, 1])
def test_steep_tilt_is_not_fitted_as_astigmatism(seed):
    """A noisy image of a specimen tilted by 60 degrees, without astigmatism.

    The astigmatism search used to run on the patch-mean spectrum, which the defocus
    gradient smears: it returned a false astigmatism above 0.1 um, and the linear fit
    stayed near zero gradient (a specimen tilt of about 20 degrees).
    """
    sidelength = 1536
    tilt_deg = 60.0
    extent_um = (sidelength - 1) * PIXEL_SPACING * 1e-4
    image = _tilted_ctf_image(
        90.0,
        seed=seed,
        sidelength=sidelength,
        gradient=math.tan(math.radians(tilt_deg)) * extent_um,
        noise_std=4.0,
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
        ),
        device=torch.device("cpu"),
    )
    assert result2d.tilt_magnitude_deg == pytest.approx(tilt_deg, abs=3.0)
    assert result2d.astigmatism < 0.03
