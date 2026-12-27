"""Convenience 1D-then-2D(-then-thickness) CTF estimation from a real-space image.

These functions are default compositions of public primitives for notebooks,
tests, and downstream tools. They do not write files.

Chaining choices:

- Always fit 1D defocus on the mean spectrum first, then 2D (grid or linear).
- ``astigmatism_search`` (default True): grid-search astigmatism and angle on the
  patch-mean spectrum at the 1D defocus and start every 2D fit there with small
  steps, instead of at 1,000 A with 1,000 A steps.
  With the linear model the patch-mean spectrum is smeared by the defocus gradient,
  so the gradient is searched first and the search runs on the tilt-corrected mean.
- ``use_1d_defocus_for_spatial``: build the 2D field from per-patch 1D fits
  (useful for linear tilt or a spatial grid) instead of one 2D optimisation.
- `patch_sidelength_angstroms < 0`: whole-image mode (requires `nh=nw=1`).
- `mask_laser_axis` + `LaserParams`: zero FFT strips along the laser axis.
- `linear_fix_defocus_0_from_1x1`: seed linear `defocus_0` from a 1x1 2D fit.
- `estimate_ctf_and_thickness` additionally runs: 1D thickness grid search,
  then optional joint defocus+thickness refine (1D or 2D), controlled by
  `ThicknessParams.refine_dim`.
"""

import math
from typing import Any, NamedTuple

import torch
from torch_grid_utils import fftfreq_grid

from torch_ctf_estimation.estimate_ctf_1d import (
    estimate_ctf_1d,
    estimate_thickness_1d,
    fit_background_spline_1d,
    refine_defocus_and_thickness_1d,
)
from torch_ctf_estimation.estimate_ctf_2d import (
    estimate_ctf_2d,
    estimate_defocus_2d_at_1x1,
    refine_defocus_and_thickness_2d,
)
from torch_ctf_estimation.estimate_ctf_2d.estimate_background_2d import (
    estimate_background_2d,
)
from torch_ctf_estimation.estimate_ctf_2d.estimate_ctf_2d_utils import (
    _principal_defocus,
)
from torch_ctf_estimation.estimate_ctf_2d.search_astigmatism_2d import (
    search_astigmatism_2d,
    start_astigmatism_um,
)
from torch_ctf_estimation.estimate_ctf_2d.search_linear_gradient_2d import (
    search_linear_gradient_2d,
)
from torch_ctf_estimation.models import (
    CTFFittingParams,
    Defocus1DResults,
    Defocus2DResults,
    LaserParams,
    LinearDefocusModel,
    OpticalParams,
    Thickness1DResults,
    Thickness2DResults,
    ThicknessParams,
    linear_tilt_axis_and_magnitude_deg,
)
from torch_ctf_estimation.utils.defocus_field_from_1d import defocus_field_from_1d_fits
from torch_ctf_estimation.utils.fitting_bounds import (
    resolve_defocus_bounds,
    resolve_phase_shift_fitting,
)
from torch_ctf_estimation.utils.laser_axis_mask import apply_laser_axis_mask
from torch_ctf_estimation.utils.patches import (
    compute_patch_power_spectra,
    extract_ctf_patches,
    normalised_patch_positions,
)
from torch_ctf_estimation.utils.prepare_image import (
    fitting_pixel_spacing,
    prepare_image_for_ctf,
)
from torch_ctf_estimation.utils.tilt_corrected_ps import (
    tilt_corrected_mean_ps_2d,
    warp_rfft_power_isotropic,
)

# torch-ctf's astigmatism (um) is half of defocus_u - defocus_v; the search settings
# are in Angstroms of defocus_u - defocus_v.
_ASTIG_UM_TO_UV_A = 2.0e4

# Adam steps on the linear model's gradient (um per image length, and unit-vector
# components) when the fit starts from a searched gradient. The default angle
# step of 50 would throw that start away in the first iteration.
_WARM_GRADIENT_MAGNITUDE_LR = 0.01
_WARM_GRADIENT_ANGLE_LR = 0.01

# Patches whose spectrum would be rescaled by more than this factor either way are
# left out of the tilt-corrected mean: near focus the warp reads mostly the clamped
# Nyquist edge. If fewer than this fraction of the patches remain, the raw mean is
# used.
_MAX_WARP_SCALE = 2.0
_MIN_KEPT_PATCH_FRACTION = 0.5


class _AstigmatismStart(NamedTuple):
    """Start and Adam steps for the 2D fits' astigmatism (torch-ctf units)."""

    astigmatism_um: float
    angle_deg: float
    astigmatism_lr: float
    astigmatism_angle_lr: float


class _TiltCorrectedMean(NamedTuple):
    """Patch-mean spectrum rescaled to the centre defocus, and where it is valid."""

    power_spectrum: torch.Tensor  # (ph, pw) rfft
    mask: torch.Tensor  # (ph, pw), 1 where at least one patch read a valid pixel


def _tilt_corrected_mean_ps(
    *,
    patch_ps: torch.Tensor,
    positions: torch.Tensor,
    gradient: LinearDefocusModel,
    defocus_bounds: tuple[float, float],
    axis_mask: torch.Tensor | None,
    patch_shape: tuple[int, int],
) -> _TiltCorrectedMean | None:
    """Mean of the patch spectra, each rescaled to the centre defocus.

    Local defoci are clamped to ``defocus_bounds``, and patches whose rescaling
    factor is outside [1 / _MAX_WARP_SCALE, _MAX_WARP_SCALE] are left out. Each
    rescaled patch only counts where it read inside Nyquist and outside the laser
    axis mask, and the mean divides by that count per pixel. Returns None when
    too few patches remain.
    """
    ph, pw = patch_ps.shape[-2:]
    # the mean over frames: one specimen tilt, and far fewer spectra to resample
    patches = patch_ps.mean(dim=0).reshape(-1, ph, pw)
    offsets = positions[0].reshape(-1, 3)[:, 1:].to(patch_ps.dtype) - 0.5
    angle = math.radians(gradient.defocus_gradient_angle)
    projected = offsets[:, 0] * math.cos(angle) + offsets[:, 1] * math.sin(angle)
    lower, upper = defocus_bounds
    centre = min(max(gradient.defocus_0, lower), upper)
    if centre <= 0.0:
        return None
    local = (centre + gradient.defocus_gradient_magnitude * projected).clamp(
        min=max(lower, 1e-6), max=upper
    )
    scales = torch.sqrt(centre / local).tolist()
    keep = [
        i
        for i, scale in enumerate(scales)
        if 1.0 / _MAX_WARP_SCALE <= scale <= _MAX_WARP_SCALE
    ]
    if len(keep) < _MIN_KEPT_PATCH_FRACTION * len(scales):
        return None

    # input frequency of each output pixel, before the scale (cycles per pixel)
    frequencies = fftfreq_grid(patch_shape, rfft=True, device=patch_ps.device)
    max_frequency = frequencies.abs().amax(dim=-1).to(patch_ps.dtype)
    valid_in = (
        torch.ones_like(patches[0]) if axis_mask is None else axis_mask.to(patches)
    )
    total = torch.zeros_like(patches[0])
    count = torch.zeros_like(patches[0])
    for i in keep:
        warp = {
            "image_sidelength": ph,
            "pixel_spacing_angstroms": 1.0,
            "scale_factor": scales[i],
            "image_shape": patch_shape,
        }
        weight = (max_frequency * scales[i] <= 0.5).to(patches)
        # a bilinear read touching a masked pixel is left out
        weight = weight * (warp_rfft_power_isotropic(valid_in, **warp) > 1.0 - 1e-4)
        total = total + weight * warp_rfft_power_isotropic(patches[i], **warp)
        count = count + weight
    return _TiltCorrectedMean(
        power_spectrum=total / count.clamp(min=1.0),
        mask=(count > 0).to(patches),
    )


def _search_astigmatism_start(
    *,
    patch_ps: torch.Tensor,
    fitting_params: CTFFittingParams,
    optical_params: OpticalParams,
    laser_params: LaserParams | None,
    new_spacing: float,
    initial_defocus_2d: float,
    initial_phase_shift_2d: float,
    initial_envelope_B_2d: float,
    axis_mask: torch.Tensor | None,
    patch_shape: tuple[int, int],
) -> _AstigmatismStart | None:
    """Search the astigmatism start, or None when the search is off."""
    if not (fitting_params.optimize_astigmatism and fitting_params.astigmatism_search):
        return None
    astig_um, angle_deg, _cc = search_astigmatism_2d(
        patch_power_spectra=patch_ps,
        defocus_um=initial_defocus_2d,
        phase_shift_deg=initial_phase_shift_2d,
        frequency_fit_range_angstroms=fitting_params.frequency_fit_range_angstroms,
        pixel_spacing_angstroms=new_spacing,
        voltage_kev=optical_params.voltage_kev,
        spherical_aberration_mm=optical_params.spherical_aberration_mm,
        amplitude_contrast_fraction=optical_params.amplitude_contrast_fraction,
        max_astigmatism_um=(
            fitting_params.astigmatism_search_max_angstroms / _ASTIG_UM_TO_UV_A
        ),
        astigmatism_step_um=(
            fitting_params.astigmatism_search_step_angstroms / _ASTIG_UM_TO_UV_A
        ),
        envelope_B=initial_envelope_B_2d,
        laser_params=laser_params,
        axis_mask=axis_mask,
        use_amplitude=fitting_params.use_amplitude_2d,
        image_shape=patch_shape,
    )
    return _AstigmatismStart(
        astigmatism_um=start_astigmatism_um(astig_um),
        angle_deg=angle_deg,
        astigmatism_lr=fitting_params.astigmatism_lr_angstroms / _ASTIG_UM_TO_UV_A,
        astigmatism_angle_lr=fitting_params.astigmatism_angle_lr,
    )


def _astigmatism_kwargs(start: _AstigmatismStart | None) -> dict[str, float]:
    """Keyword arguments for the 2D fits from a search start (empty if none)."""
    if start is None:
        return {}
    return {
        "initial_astigmatism": start.astigmatism_um,
        "initial_astigmatism_angle": start.angle_deg,
        "astigmatism_lr": start.astigmatism_lr,
        "astigmatism_angle_lr": start.astigmatism_angle_lr,
    }


def _patch_sidelength_pixels(
    fitting_params: CTFFittingParams, image_hw: tuple[int, int], spacing: float
) -> int:
    """Patch side length in pixels at the fitting spacing (-1 for the whole image).

    Checks the patch against the image here, so errors name
    `patch_sidelength_angstroms` and give sizes in Å.
    """
    sidelength_angstroms = fitting_params.patch_sidelength_angstroms
    if sidelength_angstroms < 0:
        nt, nh, nw = fitting_params.defocus_grid_resolution
        if nh != 1 or nw != 1:
            raise ValueError(
                "Whole-image mode (patch_sidelength_angstroms < 0) needs "
                "defocus_grid_resolution with nh=1 and nw=1, "
                f"got (nt={nt}, nh={nh}, nw={nw})."
            )
        return -1
    sidelength = max(round(sidelength_angstroms / spacing), 1)
    h, w = image_hw
    if h < sidelength or w < sidelength:
        raise ValueError(
            f"The image ({h * spacing:.0f} x {w * spacing:.0f} Å) is smaller than "
            f"patch_sidelength_angstroms ({sidelength_angstroms:g} Å). Use a larger "
            "image or a smaller patch_sidelength_angstroms."
        )
    return sidelength


def _scalar(value: Any) -> float:
    """Convert a tensor or number to float."""
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


class CTFEstimationResult(NamedTuple):
    """Outputs of `estimate_ctf_and_thickness`.

    Attributes
    ----------
    mean_ps : torch.Tensor
        Mean rFFT power spectrum over all patches, shape `(ph, pw // 2 + 1)`
        (laser-axis masked when masking is enabled).
    result1d : Defocus1DResults
        1D defocus fit on the mean power spectrum.
    result2d : Defocus2DResults
        2D defocus fit. When `refine_dim` is `"1d"` or `"2d"`, its defocus
        fields are updated by the joint defocus/thickness refinement.
    thickness1d : Thickness1DResults or None
        Result of the 1D thickness grid search.
    thickness_joint : Thickness1DResults or Thickness2DResults or None
        Result of the joint thickness refinement: `Thickness1DResults` for
        `refine_dim` `"thickness"` or `"1d"`, `Thickness2DResults` for `"2d"`,
        and None for `"none"`.
    pixel_spacing_angstroms : float
        Pixel spacing in Å used for fitting, after Fourier rescaling to put
        Nyquist at the high-resolution limit of the fit range.
    """

    mean_ps: torch.Tensor
    result1d: Defocus1DResults
    result2d: Defocus2DResults
    thickness1d: Thickness1DResults | None
    thickness_joint: Thickness1DResults | Thickness2DResults | None
    pixel_spacing_angstroms: float


class _DefocusPipeline(NamedTuple):
    """Intermediate state shared by defocus-only and defocus+thickness chains."""

    mean_ps: torch.Tensor
    result1d: Defocus1DResults
    result2d: Defocus2DResults
    patch_ps_power: torch.Tensor  # background-subtracted, always power (not amplitude)
    positions: torch.Tensor
    pixel_spacing_angstroms: float
    patch_shape: tuple[int, int]  # real-space (h, w) of each patch
    bg_mean: Any | None
    axis_mask: torch.Tensor | None
    phase_shift_deg: float


def _estimate_defocus(
    image: torch.Tensor,
    optical_params: OpticalParams,
    fitting_params: CTFFittingParams,
    laser_params: LaserParams | None,
    device: torch.device,
    thickness_fit_range_angstroms: tuple[float, float] | None = None,
) -> _DefocusPipeline:
    """Run the shared 1D-then-2D defocus chain, keeping intermediates for thickness.

    The thickness fit reuses these power spectra, so its fit range (if given) also
    limits how far the image can be downsampled.
    """
    fit_limits = {
        "CTFFittingParams.frequency_fit_range_angstroms": (
            fitting_params.frequency_fit_range_angstroms[1]
        )
    }
    if thickness_fit_range_angstroms is not None:
        fit_limits["ThicknessParams.frequency_fit_range_angstroms"] = (
            thickness_fit_range_angstroms[1]
        )
    target_spacing = min(
        fitting_pixel_spacing(
            finest_resolution_angstroms=limit,
            pixel_spacing_angstroms=optical_params.pixel_spacing_angstroms,
            fit_range_name=name,
        )
        for name, limit in fit_limits.items()
    )
    image, new_spacing = prepare_image_for_ctf(
        image,
        pixel_spacing_angstroms=optical_params.pixel_spacing_angstroms,
        target_pixel_spacing_angstroms=target_spacing,
        device=device,
    )
    t, h, w = image.shape

    patches, patch_centers, patch_shape, _use_whole_image = extract_ctf_patches(
        image,
        patch_sidelength=_patch_sidelength_pixels(
            fitting_params, image_hw=(h, w), spacing=new_spacing
        ),
        defocus_grid_resolution=fitting_params.defocus_grid_resolution,
    )
    patch_ps_raw, mean_ps = compute_patch_power_spectra(patches)

    axis_mask: torch.Tensor | None = None
    if fitting_params.mask_laser_axis and laser_params is not None:
        patch_ps_raw, mean_ps, axis_mask = apply_laser_axis_mask(
            patch_ps_raw,
            mean_ps,
            laser_xy_angle_deg=laser_params.laser_xy_angle_deg,
            dual_laser=laser_params.dual_laser,
            mask_width=(
                fitting_params.laser_axis_mask_width_inverse_angstroms * new_spacing
            ),
            image_shape=patch_shape,
        )

    _nt, nh, nw = fitting_params.defocus_grid_resolution
    use_1d_spatial = fitting_params.use_1d_defocus_for_spatial and (
        fitting_params.defocus_model == "linear" or (nh > 1 or nw > 1)
    )
    bg_mean: Any | None = None
    if use_1d_spatial:
        bg_mean = fit_background_spline_1d(
            power_spectrum=mean_ps,
            image_sidelength=patch_shape,
            frequency_fit_range_angstroms=fitting_params.frequency_fit_range_angstroms,
            pixel_spacing_angstroms=new_spacing,
        )

    defocus_bounds = resolve_defocus_bounds(fitting_params.defocus_range_microns)
    optimize_phase_1d, phase_shift_deg, phase_bounds = resolve_phase_shift_fitting(
        optimize_phase_shift=fitting_params.optimize_phase_shift,
        phase_shift_range_degrees=fitting_params.phase_shift_range_degrees,
        initial_phase_shift=fitting_params.initial_phase_shift,
    )
    result1d = estimate_ctf_1d(
        power_spectrum=mean_ps,
        image_sidelength=patch_shape,
        frequency_fit_range_angstroms=fitting_params.frequency_fit_range_angstroms,
        defocus_range_microns=defocus_bounds,
        voltage_kev=optical_params.voltage_kev,
        spherical_aberration_mm=optical_params.spherical_aberration_mm,
        amplitude_contrast=optical_params.amplitude_contrast_fraction,
        pixel_spacing_angstroms=new_spacing,
        optimize_envelope=fitting_params.optimize_envelope_1d,
        b_range=fitting_params.b_range_1d,
        b_step=fitting_params.b_step_1d,
        refine_steps=fitting_params.refine_steps_1d,
        background_result=bg_mean,
        optimize_phase_shift=optimize_phase_1d,
        initial_phase_shift=phase_shift_deg,
        phase_shift_range=phase_bounds,
        early_stopper=fitting_params.build_early_stopper(),
    )

    background_2d_power = estimate_background_2d(
        power_spectrum=mean_ps,
        image_sidelength=patch_shape,
        pixel_spacing_angstroms=new_spacing,
    )
    patch_ps_power = patch_ps_raw - background_2d_power
    if fitting_params.use_amplitude_2d:
        patch_amp = torch.sqrt(patch_ps_raw.clamp(min=0.0))
        mean_amp = torch.sqrt(mean_ps.clamp(min=0.0))
        background_2d_amp = estimate_background_2d(
            power_spectrum=mean_amp,
            image_sidelength=patch_shape,
            pixel_spacing_angstroms=new_spacing,
        )
        patch_ps_2d = patch_amp - background_2d_amp
    else:
        patch_ps_2d = patch_ps_power
    positions = normalised_patch_positions(patch_centers, (t, h, w))

    initial_envelope_B_2d = fitting_params.initial_envelope_B
    if initial_envelope_B_2d is None and result1d.ctf_model.envelope_B is not None:
        initial_envelope_B_2d = _scalar(result1d.ctf_model.envelope_B)
    if initial_envelope_B_2d is None:
        initial_envelope_B_2d = 0.0
    initial_defocus_2d = _scalar(result1d.ctf_model.defocus_um)
    initial_phase_shift_2d = phase_shift_deg
    if optimize_phase_1d and result1d.ctf_model.phase_shift_degrees is not None:
        initial_phase_shift_2d = _scalar(result1d.ctf_model.phase_shift_degrees)

    # The astigmatism search compares one CTF with the patch-mean spectrum. A defocus
    # gradient smears that mean, and the search then returns a large false astigmatism
    # that keeps the linear fit at zero gradient. Find the gradient first.
    gradient_start: LinearDefocusModel | None = None
    tilt_corrected: _TiltCorrectedMean | None = None
    grid_h, grid_w = patch_ps_2d.shape[1:3]
    if (
        fitting_params.defocus_model == "linear"
        and not use_1d_spatial
        # a single row or column of patches cannot define a plane
        and grid_h >= 2
        and grid_w >= 2
    ):
        defocus_0, magnitude, angle_deg = search_linear_gradient_2d(
            patch_power_spectra=patch_ps_2d,
            normalised_patch_positions=positions,
            defocus_um=initial_defocus_2d,
            image_extent_angstroms=max(h, w) * new_spacing,
            phase_shift_deg=initial_phase_shift_2d,
            frequency_fit_range_angstroms=fitting_params.frequency_fit_range_angstroms,
            pixel_spacing_angstroms=new_spacing,
            voltage_kev=optical_params.voltage_kev,
            spherical_aberration_mm=optical_params.spherical_aberration_mm,
            amplitude_contrast_fraction=optical_params.amplitude_contrast_fraction,
            image_shape=patch_shape,
            envelope_B=initial_envelope_B_2d,
            laser_params=laser_params,
            axis_mask=axis_mask,
            use_amplitude=fitting_params.use_amplitude_2d,
            defocus_bounds_microns=defocus_bounds,
        )
        gradient_start = LinearDefocusModel(
            defocus_0=defocus_0,
            defocus_gradient_magnitude=magnitude,
            defocus_gradient_angle=angle_deg,
        )
        initial_defocus_2d = defocus_0
        tilt_corrected = _tilt_corrected_mean_ps(
            patch_ps=patch_ps_2d,
            positions=positions,
            gradient=gradient_start,
            defocus_bounds=defocus_bounds,
            axis_mask=axis_mask,
            patch_shape=patch_shape,
        )

    astig_start = _search_astigmatism_start(
        patch_ps=(
            patch_ps_2d if tilt_corrected is None else tilt_corrected.power_spectrum
        ),
        fitting_params=fitting_params,
        optical_params=optical_params,
        laser_params=laser_params,
        new_spacing=new_spacing,
        initial_defocus_2d=initial_defocus_2d,
        initial_phase_shift_2d=initial_phase_shift_2d,
        initial_envelope_B_2d=initial_envelope_B_2d,
        axis_mask=axis_mask if tilt_corrected is None else tilt_corrected.mask,
        patch_shape=patch_shape,
    )

    result2d = _run_defocus_2d(
        patch_ps=patch_ps_2d,
        positions=positions,
        fitting_params=fitting_params,
        optical_params=optical_params,
        laser_params=laser_params,
        new_spacing=new_spacing,
        image_hw=(h, w),
        use_1d_spatial=use_1d_spatial,
        bg_mean=bg_mean,
        defocus_bounds=defocus_bounds,
        optimize_phase_1d=optimize_phase_1d,
        phase_shift_deg=phase_shift_deg,
        phase_bounds=phase_bounds,
        initial_defocus_2d=initial_defocus_2d,
        initial_envelope_B_2d=initial_envelope_B_2d,
        initial_phase_shift_2d=initial_phase_shift_2d,
        axis_mask=axis_mask,
        patch_shape=patch_shape,
        astig_start=astig_start,
        gradient_start=gradient_start,
        tilt_corrected=tilt_corrected,
    )

    return _DefocusPipeline(
        mean_ps=mean_ps,
        result1d=result1d,
        result2d=result2d,
        patch_ps_power=patch_ps_power,
        positions=positions,
        pixel_spacing_angstroms=new_spacing,
        patch_shape=patch_shape,
        bg_mean=bg_mean,
        axis_mask=axis_mask,
        phase_shift_deg=phase_shift_deg,
    )


def _run_defocus_2d(
    *,
    patch_ps: torch.Tensor,
    positions: torch.Tensor,
    fitting_params: CTFFittingParams,
    optical_params: OpticalParams,
    laser_params: LaserParams | None,
    new_spacing: float,
    image_hw: tuple[int, int],
    use_1d_spatial: bool,
    bg_mean: Any,
    defocus_bounds: tuple[float, float],
    optimize_phase_1d: bool,
    phase_shift_deg: float,
    phase_bounds: tuple[float, float],
    initial_defocus_2d: float,
    initial_envelope_B_2d: float,
    initial_phase_shift_2d: float,
    axis_mask: torch.Tensor | None,
    patch_shape: tuple[int, int],
    astig_start: _AstigmatismStart | None = None,
    gradient_start: LinearDefocusModel | None = None,
    tilt_corrected: _TiltCorrectedMean | None = None,
) -> Defocus2DResults:
    """2D defocus branch (1D-spatial or full 2D fit).

    ``astig_start`` (from the astigmatism search) sets the astigmatism start and
    Adam steps of every 2D fit here; None keeps the fits' own defaults.
    ``gradient_start`` does the same for the gradient of the linear fit. With it,
    ``linear_fix_defocus_0_from_1x1`` fits the 1x1 model on ``tilt_corrected``
    (the patch mean rescaled to the searched centre defocus), or, if that is None,
    keeps the searched centre defocus and the astigmatism start: the raw patch mean
    is smeared by the gradient.
    """
    h, w = image_hw
    astig_kwargs = _astigmatism_kwargs(astig_start)
    if use_1d_spatial:
        result_1x1 = estimate_defocus_2d_at_1x1(
            patch_power_spectra=patch_ps,
            defocus_grid_resolution=fitting_params.defocus_grid_resolution,
            frequency_fit_range_angstroms=fitting_params.frequency_fit_range_angstroms,
            initial_defocus=initial_defocus_2d,
            pixel_spacing_angstroms=new_spacing,
            optimize_astigmatism=fitting_params.optimize_astigmatism,
            initial_envelope_B=initial_envelope_B_2d,
            n_iterations=fitting_params.n_iterations_2d,
            debug=fitting_params.debug,
            optimize_phase_shift=optimize_phase_1d,
            phase_shift_model=fitting_params.phase_shift_model,
            phase_shift_quadratic_perpendicular_axis=(
                fitting_params.phase_shift_quadratic_perpendicular_axis
            ),
            initial_phase_shift=initial_phase_shift_2d,
            fixed_phase_shift_deg=phase_shift_deg if not optimize_phase_1d else None,
            voltage_kev=optical_params.voltage_kev,
            spherical_aberration_mm=optical_params.spherical_aberration_mm,
            amplitude_contrast_fraction=optical_params.amplitude_contrast_fraction,
            laser_params=laser_params,
            axis_mask=axis_mask,
            defocus_bounds_microns=defocus_bounds,
            phase_shift_bounds_degrees=phase_bounds,
            early_stopper=fitting_params.build_early_stopper(),
            use_amplitude=fitting_params.use_amplitude_2d,
            image_shape=patch_shape,
            **astig_kwargs,
        )
        result2d = defocus_field_from_1d_fits(
            patch_power_spectra=patch_ps,
            normalised_patch_positions=positions,
            result_1x1=result_1x1,
            defocus_model=fitting_params.defocus_model,
            defocus_grid_resolution=fitting_params.defocus_grid_resolution,
            initial_defocus=initial_defocus_2d,
            image_sidelength=patch_shape,
            frequency_fit_range_angstroms=fitting_params.frequency_fit_range_angstroms,
            defocus_range_microns=defocus_bounds,
            defocus_search_window_microns=(
                fitting_params.spatial_1d_defocus_window_microns
            ),
            phase_shift_range_degrees=phase_bounds,
            voltage_kev=optical_params.voltage_kev,
            spherical_aberration_mm=optical_params.spherical_aberration_mm,
            amplitude_contrast_fraction=optical_params.amplitude_contrast_fraction,
            pixel_spacing_angstroms=new_spacing,
            optimize_envelope_1d=fitting_params.optimize_envelope_1d,
            b_range_1d=fitting_params.b_range_1d,
            b_step_1d=fitting_params.b_step_1d,
            refine_steps_1d=fitting_params.refine_steps_1d,
            background_result=bg_mean,
            device=patch_ps.device,
            optimize_phase_shift=optimize_phase_1d,
            use_equiphase_for_1d_spatial=fitting_params.use_equiphase_for_1d_spatial,
            laser_params=laser_params,
            equiphase_n_theta=fitting_params.equiphase_n_theta,
            fixed_phase_shift_deg=phase_shift_deg if not optimize_phase_1d else None,
        )
        if result2d.defocus_model_type == "linear":
            axis_deg, tilt_deg = linear_tilt_axis_and_magnitude_deg(
                result2d, new_spacing, (h, w)
            )
            result2d = result2d.model_copy(
                update={
                    "tilt_axis_angle_deg": axis_deg,
                    "tilt_magnitude_deg": tilt_deg,
                }
            )
        if optimize_phase_1d and result_1x1.phase_shift_degrees is not None:
            result2d = result2d.model_copy(
                update={
                    "phase_shift_degrees": result_1x1.phase_shift_degrees,
                    "phase_shift_model_type": result_1x1.phase_shift_model_type,
                    "phase_shift_model": result_1x1.phase_shift_model,
                    "phase_shift_trace": result_1x1.phase_shift_trace,
                }
            )
        elif not optimize_phase_1d:
            result2d = result2d.model_copy(
                update={"phase_shift_degrees": phase_shift_deg}
            )
        return result2d

    fix_defocus_0_val = None
    initial_astigmatism_2d = astig_kwargs.get("initial_astigmatism", 0.0)
    initial_astigmatism_angle_2d = astig_kwargs.get("initial_astigmatism_angle", 0.0)
    astig_lr_kwargs = {
        k: v
        for k, v in astig_kwargs.items()
        if k in ("astigmatism_lr", "astigmatism_angle_lr")
    }
    initial_phase_shift_for_2d = initial_phase_shift_2d
    fit_1x1 = (
        fitting_params.defocus_model == "linear"
        and fitting_params.linear_fix_defocus_0_from_1x1
    )
    patch_ps_1x1, grid_1x1, axis_mask_1x1 = (
        patch_ps,
        fitting_params.defocus_grid_resolution,
        axis_mask,
    )
    if fit_1x1 and gradient_start is not None:
        if tilt_corrected is None:
            fit_1x1 = False
            fix_defocus_0_val = gradient_start.defocus_0
        else:
            patch_ps_1x1 = tilt_corrected.power_spectrum[None, None, None]
            grid_1x1 = (1, 1, 1)
            axis_mask_1x1 = tilt_corrected.mask
    if fit_1x1:
        result_1x1 = estimate_defocus_2d_at_1x1(
            patch_power_spectra=patch_ps_1x1,
            defocus_grid_resolution=grid_1x1,
            frequency_fit_range_angstroms=fitting_params.frequency_fit_range_angstroms,
            initial_defocus=initial_defocus_2d,
            pixel_spacing_angstroms=new_spacing,
            optimize_astigmatism=fitting_params.optimize_astigmatism,
            initial_envelope_B=initial_envelope_B_2d,
            n_iterations=fitting_params.n_iterations_2d,
            debug=fitting_params.debug,
            optimize_phase_shift=optimize_phase_1d,
            phase_shift_model=fitting_params.phase_shift_model,
            phase_shift_quadratic_perpendicular_axis=(
                fitting_params.phase_shift_quadratic_perpendicular_axis
            ),
            initial_phase_shift=initial_phase_shift_2d,
            fixed_phase_shift_deg=phase_shift_deg if not optimize_phase_1d else None,
            voltage_kev=optical_params.voltage_kev,
            spherical_aberration_mm=optical_params.spherical_aberration_mm,
            amplitude_contrast_fraction=optical_params.amplitude_contrast_fraction,
            laser_params=laser_params,
            axis_mask=axis_mask_1x1,
            defocus_bounds_microns=defocus_bounds,
            phase_shift_bounds_degrees=phase_bounds,
            early_stopper=fitting_params.build_early_stopper(),
            use_amplitude=fitting_params.use_amplitude_2d,
            image_shape=patch_shape,
            **astig_kwargs,
        )
        fix_defocus_0_val = float(result_1x1.defocus_model.data.mean().cpu().item())
        if result_1x1.astigmatism is not None:
            initial_astigmatism_2d = (
                start_astigmatism_um(result_1x1.astigmatism)
                if astig_start is not None
                else result_1x1.astigmatism
            )
        if result_1x1.astigmatism_angle is not None:
            initial_astigmatism_angle_2d = result_1x1.astigmatism_angle
        if optimize_phase_1d and result_1x1.phase_shift_degrees is not None:
            initial_phase_shift_for_2d = result_1x1.phase_shift_degrees

    gradient_kwargs: dict[str, float] = {}
    # with no gradient found every direction scores the same, so the fit's own
    # start and steps are kept
    if gradient_start is not None and gradient_start.defocus_gradient_magnitude != 0:
        gradient_kwargs = {
            "initial_defocus_gradient_magnitude": (
                gradient_start.defocus_gradient_magnitude
            ),
            "initial_defocus_gradient_angle": gradient_start.defocus_gradient_angle,
            "defocus_gradient_magnitude_lr": _WARM_GRADIENT_MAGNITUDE_LR,
            "defocus_gradient_angle_lr": _WARM_GRADIENT_ANGLE_LR,
        }
    result2d = estimate_ctf_2d(
        patch_power_spectra=patch_ps,
        normalised_patch_positions=positions,
        defocus_grid_resolution=fitting_params.defocus_grid_resolution,
        frequency_fit_range_angstroms=fitting_params.frequency_fit_range_angstroms,
        initial_defocus=initial_defocus_2d,
        pixel_spacing_angstroms=new_spacing,
        debug=fitting_params.debug,
        optimize_astigmatism=fitting_params.optimize_astigmatism,
        defocus_model=fitting_params.defocus_model,
        initial_envelope_B=initial_envelope_B_2d,
        initial_astigmatism=initial_astigmatism_2d,
        initial_astigmatism_angle=initial_astigmatism_angle_2d,
        **astig_lr_kwargs,
        **gradient_kwargs,
        fix_defocus_0=fix_defocus_0_val,
        n_iterations=fitting_params.n_iterations_2d,
        optimize_phase_shift=optimize_phase_1d,
        phase_shift_model=fitting_params.phase_shift_model,
        phase_shift_quadratic_perpendicular_axis=(
            fitting_params.phase_shift_quadratic_perpendicular_axis
        ),
        initial_phase_shift=initial_phase_shift_for_2d,
        fixed_phase_shift_deg=phase_shift_deg if not optimize_phase_1d else None,
        voltage_kev=optical_params.voltage_kev,
        spherical_aberration_mm=optical_params.spherical_aberration_mm,
        amplitude_contrast_fraction=optical_params.amplitude_contrast_fraction,
        laser_params=laser_params,
        axis_mask=axis_mask,
        defocus_bounds_microns=defocus_bounds,
        phase_shift_bounds_degrees=phase_bounds,
        early_stopper=fitting_params.build_early_stopper(),
        use_amplitude=fitting_params.use_amplitude_2d,
        image_shape=patch_shape,
    )
    if result2d.defocus_model_type == "linear":
        axis_deg, tilt_deg = linear_tilt_axis_and_magnitude_deg(
            result2d, new_spacing, (h, w)
        )
        result2d = result2d.model_copy(
            update={
                "tilt_axis_angle_deg": axis_deg,
                "tilt_magnitude_deg": tilt_deg,
            }
        )
    if not optimize_phase_1d:
        result2d = result2d.model_copy(update={"phase_shift_degrees": phase_shift_deg})
    return result2d


def estimate_ctf(
    image: torch.Tensor,  # (t, h, w) or (h, w)
    optical_params: OpticalParams,
    fitting_params: CTFFittingParams,
    laser_params: LaserParams | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, Defocus1DResults, Defocus2DResults]:
    """
    Estimate CTF from a 2D or 3D image (defocus-only convenience composer).

    Parameters
    ----------
    image : torch.Tensor
        (t, h, w) or (h, w) array containing 2D or 3D image data.
    optical_params : OpticalParams
        Pixel spacing of the image, voltage, Cs and amplitude contrast.
    fitting_params : CTFFittingParams
        Defocus grid resolution, frequency range, patch size, and fitting options.
    laser_params : LaserParams | None, optional
        If set, `laser_xy_angle_deg` and `dual_laser` can drive laser-axis
        masking when `mask_laser_axis` is enabled. Use `model_laser=True` to
        fit with the LPP CTF model; if None, use standard CTF with no masking.
    device : torch.device | None, optional
        Device for computation. If None, uses the device of ``image``.

    Returns
    -------
    mean_ps : torch.Tensor
        Mean power spectrum of the patches, at the fitting pixel spacing
        `result1d.pixel_spacing_angstroms` (Nyquist at the high-resolution limit
        of the fit range, or the image's own Nyquist if that is coarser).
    result1d : Defocus1DResults
        Results from 1D defocus estimation.
    result2d : Defocus2DResults
        Results from 2D defocus estimation.
    """
    if device is None:
        device = image.device
    pipeline = _estimate_defocus(
        image, optical_params, fitting_params, laser_params, device
    )
    return pipeline.mean_ps, pipeline.result1d, pipeline.result2d


def estimate_ctf_and_thickness(
    image: torch.Tensor,  # (t, h, w) or (h, w)
    optical_params: OpticalParams,
    fitting_params: CTFFittingParams,
    thickness_params: ThicknessParams,
    laser_params: LaserParams | None = None,
    device: torch.device | None = None,
) -> CTFEstimationResult:
    """
    Estimate CTF and sample thickness from a 2D or 3D image.

    Runs the same 1D-then-2D defocus chain as `estimate_ctf`, then adds a
    1D thickness grid search on the mean spectrum (using the 2D mean defocus).
    Unless `thickness_params.refine_dim == "none"`, a gradient-descent joint
    refine of thickness and defocus follows:

    - `"thickness"`: refine thickness only, defocus held at the 2D mean.
    - `"1d"`: jointly refine (scalar) defocus and thickness.
    - `"2d"`: jointly refine the 2D defocus field and thickness.

    Parameters
    ----------
    image : torch.Tensor
        (t, h, w) or (h, w) array containing 2D or 3D image data.
    optical_params : OpticalParams
        Pixel spacing of the image, voltage, Cs and amplitude contrast.
    fitting_params : CTFFittingParams
        Defocus grid resolution, frequency range, patch size, and fitting options.
    thickness_params : ThicknessParams
        Thickness range/step, refine mode, and optional tilt-corrected/equiphase
        power spectrum options for the 1D thickness fit.
    laser_params : LaserParams | None, optional
        See `estimate_ctf`.
    device : torch.device | None, optional
        Device for computation. If None, uses the device of ``image``.

    Returns
    -------
    CTFEstimationResult
        `mean_ps`, `result1d`, `result2d` (as in `estimate_ctf`), plus
        `thickness1d` (grid search result), `thickness_joint` (refine result,
        or None if `refine_dim == "none"`), and `pixel_spacing_angstroms`
        (post-rescale pixel spacing used for fitting).
    """
    if device is None:
        device = image.device
    pipeline = _estimate_defocus(
        image,
        optical_params,
        fitting_params,
        laser_params,
        device,
        thickness_fit_range_angstroms=thickness_params.frequency_fit_range_angstroms,
    )
    result2d = pipeline.result2d

    df_1d_um = _scalar(pipeline.result1d.ctf_model.defocus_um)
    df_2d_mean_um = (
        float(result2d.defocus_u + result2d.defocus_v) / 2.0
        if result2d.defocus_u is not None and result2d.defocus_v is not None
        else df_1d_um
    )
    astig_2d_um = float(result2d.astigmatism or 0.0)
    astig_2d_ang = float(result2d.astigmatism_angle or 0.0)

    thickness_joint: Thickness1DResults | Thickness2DResults | None = None
    phase_for_thickness = (
        float(result2d.phase_shift_degrees)
        if result2d.phase_shift_degrees is not None
        else pipeline.phase_shift_deg
    )
    thickness_ps = pipeline.mean_ps
    thickness_sidelength: tuple[int, int] = pipeline.patch_shape
    thickness_bg = pipeline.bg_mean
    if thickness_params.use_tilt_corrected_ps:
        if result2d.defocus_model_type == "grid":
            d_avg = float(result2d.defocus_model.data.detach().cpu().mean().item())
        else:
            d_avg = df_2d_mean_um
        optics_fit = optical_params.model_copy(
            update={"pixel_spacing_angstroms": pipeline.pixel_spacing_angstroms}
        )
        result2d_tc = result2d.model_copy(
            update={"patch_power_spectra": pipeline.patch_ps_power}
        )
        thickness_ps, _aux = tilt_corrected_mean_ps_2d(
            pipeline.result1d,
            result2d_tc,
            normalised_patch_positions=pipeline.positions,
            optical_params=optics_fit,
            laser_params=laser_params,
            defocus_average_um=d_avg,
            image_shape=pipeline.patch_shape,
        )
        thickness_bg = None
    use_equiphase = thickness_params.use_equiphase
    if use_equiphase:
        # Rotational 1D background does not match an equiphase profile.
        thickness_bg = None
    thick_freq = (
        thickness_params.frequency_fit_range_angstroms
        if thickness_params.frequency_fit_range_angstroms is not None
        else fitting_params.frequency_fit_range_angstroms
    )
    if thick_freq != fitting_params.frequency_fit_range_angstroms:
        thickness_bg = None
    thick_defocus_bounds = (
        resolve_defocus_bounds(thickness_params.defocus_range_microns)
        if thickness_params.defocus_range_microns is not None
        else resolve_defocus_bounds(fitting_params.defocus_range_microns)
    )
    thickness1d = estimate_thickness_1d(
        power_spectrum=thickness_ps,
        image_sidelength=thickness_sidelength,
        frequency_fit_range_angstroms=thick_freq,
        defocus_um=df_2d_mean_um,
        voltage_kev=optical_params.voltage_kev,
        spherical_aberration_mm=optical_params.spherical_aberration_mm,
        amplitude_contrast=optical_params.amplitude_contrast_fraction,
        pixel_spacing_angstroms=pipeline.pixel_spacing_angstroms,
        phase_shift_deg=phase_for_thickness,
        thickness_range_angstroms=thickness_params.thickness_range_angstroms,
        thickness_step_angstroms=thickness_params.thickness_step_angstroms,
        background_result=thickness_bg,
        use_equiphase=use_equiphase,
        equiphase_defocus_um=df_2d_mean_um,
        equiphase_astigmatism_um=astig_2d_um,
        equiphase_astigmatism_angle_deg=astig_2d_ang,
        equiphase_phase_shift_deg=phase_for_thickness,
        laser_params=laser_params,
    )

    if thickness_params.refine_dim in ("1d", "thickness"):
        result1d_joint, thickness_joint = refine_defocus_and_thickness_1d(
            power_spectrum=thickness_ps,
            image_sidelength=thickness_sidelength,
            frequency_fit_range_angstroms=thick_freq,
            initial_defocus_um=df_2d_mean_um,
            initial_thickness_angstroms=thickness1d.thickness_angstroms,
            voltage_kev=optical_params.voltage_kev,
            spherical_aberration_mm=optical_params.spherical_aberration_mm,
            amplitude_contrast=optical_params.amplitude_contrast_fraction,
            pixel_spacing_angstroms=pipeline.pixel_spacing_angstroms,
            phase_shift_deg=phase_for_thickness,
            n_iterations=thickness_params.n_iterations,
            defocus_lr=thickness_params.defocus_lr,
            thickness_lr=thickness_params.thickness_lr,
            defocus_range_microns=thick_defocus_bounds,
            thickness_range_angstroms=thickness_params.thickness_range_angstroms,
            background_result=thickness_bg,
            laser_params=laser_params,
            early_stopper=thickness_params.build_early_stopper(),
            use_equiphase=use_equiphase,
            equiphase_defocus_um=df_2d_mean_um,
            equiphase_astigmatism_um=astig_2d_um,
            equiphase_astigmatism_angle_deg=astig_2d_ang,
            equiphase_phase_shift_deg=phase_for_thickness,
            optimize_defocus=thickness_params.refine_dim == "1d",
        )
        if thickness_params.refine_dim == "1d":
            df_joint_um = _scalar(result1d_joint.ctf_model.defocus_um)
            defocus_u, defocus_v = _principal_defocus(df_joint_um, astig_2d_um)
            result2d = result2d.model_copy(
                update={
                    "defocus_u": defocus_u,
                    "defocus_v": defocus_v,
                    "cross_correlation_final": result1d_joint.cross_correlation_final,
                }
            )
    elif thickness_params.refine_dim == "2d":
        result2d, thickness_joint = refine_defocus_and_thickness_2d(
            patch_power_spectra=pipeline.patch_ps_power,
            normalised_patch_positions=pipeline.positions,
            result2d=result2d,
            initial_thickness_angstroms=thickness1d.thickness_angstroms,
            frequency_fit_range_angstroms=thick_freq,
            pixel_spacing_angstroms=pipeline.pixel_spacing_angstroms,
            voltage_kev=optical_params.voltage_kev,
            spherical_aberration_mm=optical_params.spherical_aberration_mm,
            amplitude_contrast_fraction=optical_params.amplitude_contrast_fraction,
            n_iterations=thickness_params.n_iterations,
            defocus_lr=thickness_params.defocus_lr,
            thickness_lr=thickness_params.thickness_lr,
            thickness_grid_resolution=thickness_params.thickness_grid_resolution,
            defocus_bounds_microns=thick_defocus_bounds,
            laser_params=laser_params,
            axis_mask=pipeline.axis_mask,
            early_stopper=thickness_params.build_early_stopper(),
            image_shape=pipeline.patch_shape,
        )

    return CTFEstimationResult(
        mean_ps=pipeline.mean_ps,
        result1d=pipeline.result1d,
        result2d=result2d,
        thickness1d=thickness1d,
        thickness_joint=thickness_joint,
        pixel_spacing_angstroms=pipeline.pixel_spacing_angstroms,
    )
