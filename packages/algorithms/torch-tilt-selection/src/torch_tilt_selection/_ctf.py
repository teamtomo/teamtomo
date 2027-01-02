"""Fit the contrast transfer function of one tilted image."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch_ctf_estimation import CTFFittingParams, estimate_ctf

if TYPE_CHECKING:
    from torch_ctf_estimation import OpticalParams

# finer limits are slower to fit and do not find more bad images
FIT_RANGE_ANGSTROMS = (40.0, 7.0)
DEFOCUS_RANGE_MICRONS = (0.5, 12.0)
PATCH_SIDELENGTH_ANGSTROMS = 1024.0


class CTFFit(NamedTuple):
    """What the fit of one image says about it.

    Attributes
    ----------
    correlation: float
        Correlation between the radial average of the power spectrum and the fit.
    defocus_um: float
        Mean defocus in µm.
    tilt_deg: float
        Tilt of the specimen in degrees, from the defocus gradient across the image.
    astigmatism: complex
        Astigmatism in µm, with twice its angle as the phase.
    """

    correlation: float
    defocus_um: float
    tilt_deg: float
    astigmatism: complex


def fit_ctf(image: torch.Tensor, optical_params: OpticalParams) -> CTFFit:
    """Fit an `(h, w)` image with a defocus that changes linearly across it."""
    if image.std() == 0:
        return CTFFit(*[float("nan")] * 4)
    field_of_view = min(image.shape) * optical_params.pixel_spacing_angstroms
    fitting_params = CTFFittingParams(
        defocus_grid_resolution=(1, 3, 3),
        frequency_fit_range_angstroms=FIT_RANGE_ANGSTROMS,
        defocus_range_microns=DEFOCUS_RANGE_MICRONS,
        patch_sidelength_angstroms=min(PATCH_SIDELENGTH_ANGSTROMS, field_of_view),
        defocus_model="linear",
        n_iterations_2d=30,
        early_stopping=True,
    )
    _, fit_1d, fit_2d = estimate_ctf(image, optical_params, fitting_params)
    # an astigmatism axis repeats every 180°, so its angle is doubled to average it
    astigmatism = torch.polar(
        torch.as_tensor(fit_2d.astigmatism).float().cpu(),
        torch.deg2rad(2 * torch.as_tensor(fit_2d.astigmatism_angle).float().cpu()),
    )
    return CTFFit(
        correlation=_or_nan(fit_1d.cross_correlation_final),
        defocus_um=float(fit_1d.ctf_model.defocus_um),
        tilt_deg=_or_nan(fit_2d.tilt_magnitude_deg),
        astigmatism=complex(astigmatism),
    )


def _or_nan(value: float | None) -> float:
    """NaN for a value that the fit did not give."""
    return float("nan") if value is None else float(value)
