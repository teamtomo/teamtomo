"""Grid search for the defocus gradient that starts the linear (tilt) 2D fit.

The linear fit maximises a correlation with many local optima: at 5 A a defocus change
of about 0.06 um moves a Thon ring onto its neighbour, and the edge patches of an image
tilted by 60 degrees are 0.5 um from the centre. Started at a near-zero gradient, the
fit can stay there. :func:`search_linear_gradient_2d` tries defocus planes up to a steep
tilt instead, so the fit only has to refine.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch_fourier_filter.bandpass import bandpass_filter
from torch_fourier_filter.envelopes import b_envelope
from torch_grid_utils.fftfreq_grid import spatial_frequency_to_fftfreq

from torch_ctf_estimation.estimate_ctf_2d.ctf_loss_2d import compute_ctf2_t
from torch_ctf_estimation.estimate_ctf_2d.estimate_ctf_2d_utils import (
    _fold_gradient_direction,
)
from torch_ctf_estimation.utils.fitting_bounds import resolve_defocus_bounds

if TYPE_CHECKING:
    from torch_ctf_estimation.models import LaserParams

# Steepest specimen tilt searched, for a gradient along the longer image side.
_MAX_TILT_DEG = 70.0
_GRADIENT_STEP_UM = 0.04
_ANGLE_STEP_DEG = 5.0
# Half-width and step of the centre defocus around the 1D estimate, which a steep tilt
# biases by a few tenths of a micron.
_CENTRE_HALF_WIDTH_UM = 0.4
_CENTRE_STEP_UM = 0.02
# Defocus step of the table of patch scores.
_TABLE_STEP_UM = 0.01
_TABLE_CHUNK = 32


def _patch_defocus_scores(
    patches: torch.Tensor,
    defoci: torch.Tensor,
    *,
    phase_shift_deg: float,
    frequency_fit_range_angstroms: tuple[float, float],
    pixel_spacing_angstroms: float,
    voltage_kev: float,
    spherical_aberration_mm: float,
    amplitude_contrast_fraction: float,
    envelope_B: float,
    laser_params: LaserParams | None,
    axis_mask: torch.Tensor | None,
    use_amplitude: bool,
    image_shape: tuple[int, int],
) -> torch.Tensor:
    """Correlation of every patch spectrum with the CTF at every defocus, (patch, d)."""
    device, dtype = patches.device, patches.dtype
    low, high = (
        spatial_frequency_to_fftfreq(1 / res, spacing=pixel_spacing_angstroms)
        for res in frequency_fit_range_angstroms
    )
    band = bandpass_filter(
        low=low,
        high=high,
        falloff=0,
        image_shape=image_shape,
        rfft=True,
        fftshift=False,
        device=device,
    )
    mask = band > 0.5
    if axis_mask is not None:
        mask = mask & (axis_mask.to(device) > 0.5)
    env_2d = b_envelope(
        B=torch.tensor(envelope_B, device=device),
        image_shape=image_shape,
        pixel_size=pixel_spacing_angstroms,
        rfft=True,
        fftshift=False,
        device=device,
    ).to(dtype)
    data = patches[:, mask]
    data = data - data.mean(dim=-1, keepdim=True)
    data = data / (data.norm(dim=-1, keepdim=True) + 1e-12)
    scores = []
    for chunk in defoci.split(_TABLE_CHUNK):
        model = compute_ctf2_t(
            defocus_t=chunk,
            phase_shift_t=torch.full_like(chunk, phase_shift_deg),
            astig_clamped=torch.tensor(0.0, device=device, dtype=dtype),
            astig_angle_clamped=torch.tensor(0.0, device=device, dtype=dtype),
            image_shape=image_shape,
            pixel_spacing_angstroms=pixel_spacing_angstroms,
            voltage_kev=voltage_kev,
            spherical_aberration_mm=spherical_aberration_mm,
            amplitude_contrast_fraction=amplitude_contrast_fraction,
            env_2d=env_2d,
            bp_filter=torch.ones_like(env_2d),
            laser_params=laser_params,
            use_amplitude=use_amplitude,
        )[:, mask]
        model = model - model.mean(dim=-1, keepdim=True)
        model = model / (model.norm(dim=-1, keepdim=True) + 1e-12)
        scores.append(data @ model.T)
    return torch.cat(scores, dim=1)


@torch.no_grad()
def search_linear_gradient_2d(
    *,
    patch_power_spectra: torch.Tensor,
    normalised_patch_positions: torch.Tensor,
    defocus_um: float,
    image_extent_angstroms: float,
    phase_shift_deg: float,
    frequency_fit_range_angstroms: tuple[float, float],
    pixel_spacing_angstroms: float,
    voltage_kev: float,
    spherical_aberration_mm: float,
    amplitude_contrast_fraction: float,
    image_shape: tuple[int, int],
    envelope_B: float = 0.0,
    laser_params: LaserParams | None = None,
    axis_mask: torch.Tensor | None = None,
    use_amplitude: bool = False,
    defocus_bounds_microns: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    """Grid-search the plane of defocus that best matches the patch spectra.

    Every patch is scored once against non-astigmatic CTFs on a fine defocus grid.
    A candidate plane then costs one table lookup per patch, so all planes up to a
    70 degree specimen tilt, in every direction, are scored.

    Parameters
    ----------
    patch_power_spectra : torch.Tensor
        Background-subtracted patch spectra, ``(t, gh, gw, ph, pw)`` rfft, not
        fftshifted. Averaged over ``t``.
    normalised_patch_positions : torch.Tensor
        ``(t, gh, gw, 3)`` positions in [0, 1]; those of the first frame are used.
        The patch centres must not be collinear (``gh`` and ``gw`` at least 2):
        along a line only the gradient's component along that line is defined.
    defocus_um : float
        Whole-image defocus (the 1D estimate). The centre defocus is searched
        within 0.4 um of it.
    image_extent_angstroms : float
        Length of the longer image side, which sets the steepest gradient.
    phase_shift_deg : float
        Phase shift in degrees held fixed during the search.
    frequency_fit_range_angstroms : tuple[float, float]
        ``(low, high)`` resolution band in Angstroms.
    pixel_spacing_angstroms : float
        Pixel spacing of the spectra.
    voltage_kev, spherical_aberration_mm, amplitude_contrast_fraction : float
        Optics for the CTF model.
    image_shape : tuple[int, int]
        Real-space ``(h, w)`` of the patches.
    envelope_B : float, optional
        B-factor of the model envelope, as in the 2D fit. Default 0.
    laser_params : LaserParams or None, optional
        If set with ``model_laser``, the LPP CTF model is used. Default None.
    axis_mask : torch.Tensor or None, optional
        Laser-axis mask; masked pixels are left out of the score. Default None.
    use_amplitude : bool, optional
        Score |CTF| against amplitude spectra instead of CTF^2. Default False.
    defocus_bounds_microns : tuple[float, float] or None, optional
        Patch defoci are clamped to these bounds, as in the 2D fit.

    Returns
    -------
    tuple[float, float, float]
        ``(defocus_0, gradient_magnitude, gradient_angle)`` in um, um per normalised
        unit and degrees: the linear model's parameters, with the angle folded into
        ``[0, 180)`` and the magnitude signed, as in :class:`LinearDefocusModel`.

    Raises
    ------
    ValueError
        If the patch centres are collinear.
    """
    device, dtype = patch_power_spectra.device, patch_power_spectra.dtype
    ph, pw = patch_power_spectra.shape[-2:]
    patches = patch_power_spectra.mean(dim=0).reshape(-1, ph, pw)
    offsets = normalised_patch_positions[0].reshape(-1, 3)[:, 1:].to(dtype) - 0.5
    # on the CPU: MPS has no SVD
    centred = (offsets - offsets.mean(dim=0)).float().cpu()
    if int(torch.linalg.matrix_rank(centred)) < 2:
        raise ValueError(
            "patch centres are collinear, so they cannot define a defocus plane"
        )
    max_gradient = math.tan(math.radians(_MAX_TILT_DEG)) * image_extent_angstroms * 1e-4
    lower, upper = resolve_defocus_bounds(defocus_bounds_microns)

    def grid(start: float, stop: float, step: float) -> torch.Tensor:
        n = round((stop - start) / step) + 1
        return start + step * torch.arange(n, device=device, dtype=dtype)

    reach = _CENTRE_HALF_WIDTH_UM + max_gradient * float(offsets.norm(dim=1).max())
    table_start = max(lower, defocus_um - reach)
    table_stop = max(table_start, min(upper, defocus_um + reach))
    defoci = grid(table_start, table_stop, _TABLE_STEP_UM)
    table = _patch_defocus_scores(
        patches,
        defoci,
        phase_shift_deg=phase_shift_deg,
        frequency_fit_range_angstroms=frequency_fit_range_angstroms,
        pixel_spacing_angstroms=pixel_spacing_angstroms,
        voltage_kev=voltage_kev,
        spherical_aberration_mm=spherical_aberration_mm,
        amplitude_contrast_fraction=amplitude_contrast_fraction,
        envelope_B=envelope_B,
        laser_params=laser_params,
        axis_mask=axis_mask,
        use_amplitude=use_amplitude,
        image_shape=image_shape,
    )

    centres = defocus_um + grid(
        -_CENTRE_HALF_WIDTH_UM, _CENTRE_HALF_WIDTH_UM, _CENTRE_STEP_UM
    )
    centres = centres.clamp(min=lower, max=upper)
    gradients = grid(0.0, max_gradient, _GRADIENT_STEP_UM)
    patch_index = torch.arange(table.shape[0], device=device)
    best = (-float("inf"), defocus_um, 0.0, 0.0)
    for angle_deg in torch.arange(0.0, 360.0, _ANGLE_STEP_DEG).tolist():
        angle = math.radians(angle_deg)
        projected = offsets[:, 0] * math.cos(angle) + offsets[:, 1] * math.sin(angle)
        # (centre, gradient, patch)
        local = centres[:, None, None] + gradients[:, None] * projected
        index = ((local - table_start) / _TABLE_STEP_UM).round().long()
        index = index.clamp(0, defoci.numel() - 1)
        score = table[patch_index, index].sum(dim=-1)
        i = int(score.argmax())
        if float(score.flatten()[i]) > best[0]:
            c, g = divmod(i, gradients.numel())
            best = (
                float(score.flatten()[i]),
                float(centres[c]),
                float(gradients[g]),
                angle_deg,
            )
    _score, centre, gradient, angle_deg = best
    angle_deg, gradient = _fold_gradient_direction(angle_deg, gradient)
    return centre, gradient, angle_deg
