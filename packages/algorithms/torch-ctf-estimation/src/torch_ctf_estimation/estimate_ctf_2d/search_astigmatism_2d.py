"""Grid search for the astigmatism start of the 2D defocus fit.

The 2D fits refine torch-ctf's astigmatism ``A`` (half of ``defocus_u - defocus_v``)
and its angle with Adam. Started at ``A = 0.05`` um with a 0.05 um step, Adam's first
step is always about one step, so whenever the spectrum prefers less than 0.05 um the
first step lands on the 1e-6 um floor. The fit does not recover from there: at
``A ~ 0`` the angle has almost no gradient, and a misaligned angle pushes ``A`` down
again. :func:`search_astigmatism_2d` finds a start CTFFIND-style, on the patch-mean
spectrum with the defocus fixed, so the 2D fit can begin near the answer and take
small steps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch_fourier_filter.bandpass import bandpass_filter
from torch_fourier_filter.envelopes import b_envelope
from torch_grid_utils.fftfreq_grid import spatial_frequency_to_fftfreq

from torch_ctf_estimation.estimate_ctf_2d.ctf_loss_2d import compute_ctf2_t
from torch_ctf_estimation.utils.rfft_shape import as_image_shape

if TYPE_CHECKING:
    from torch_ctf_estimation.models import LaserParams

# Fine pass around the coarse optimum: astigmatism step as a fraction of the coarse
# step, and the angle half-width and step in degrees.
_FINE_ASTIG_FRACTION = 0.2
_FINE_ANGLE_HALF_WIDTH_DEG = 6.0
_FINE_ANGLE_STEP_DEG = 1.0
# The 2D fits replace a start of 0 with 0.05 um, so a searched start of 0 (no
# astigmatism) is raised to this instead (10 A of defocus_u - defocus_v).
MIN_START_ASTIGMATISM_UM = 5.0e-4


def _masked_zncc(models: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
    """Zero-normalised cross-correlation of each model row with ``data``."""
    models = models - models.mean(dim=-1, keepdim=True)
    models = models / (models.norm(dim=-1, keepdim=True) + 1e-12)
    data = data - data.mean()
    data = data / (data.norm() + 1e-12)
    return models @ data


def start_astigmatism_um(astigmatism_um: float) -> float:
    """Start value for the 2D fits from a searched astigmatism (never 0)."""
    return max(float(astigmatism_um), MIN_START_ASTIGMATISM_UM)


def search_astigmatism_2d(
    *,
    patch_power_spectra: torch.Tensor,
    defocus_um: float,
    phase_shift_deg: float,
    frequency_fit_range_angstroms: tuple[float, float],
    pixel_spacing_angstroms: float,
    voltage_kev: float,
    spherical_aberration_mm: float,
    amplitude_contrast_fraction: float,
    max_astigmatism_um: float,
    astigmatism_step_um: float,
    angle_step_deg: float = 5.0,
    envelope_B: float = 0.0,
    laser_params: LaserParams | None = None,
    axis_mask: torch.Tensor | None = None,
    use_amplitude: bool = False,
    image_shape: tuple[int, int] | None = None,
) -> tuple[float, float, float]:
    """Grid-search torch-ctf astigmatism and angle on the patch-mean spectrum.

    A coarse pass covers ``[0, max_astigmatism_um]`` in ``astigmatism_step_um`` steps
    and angles in ``[0, 180)`` every ``angle_step_deg``. A fine pass then searches
    one coarse step either side in steps of a fifth, and +-6 degrees in 1 degree
    steps. Each candidate is scored by the zero-normalised cross-correlation of the
    model CTF^2 (or |CTF|) with the spectrum inside the fit band.

    Parameters
    ----------
    patch_power_spectra : torch.Tensor
        Background-subtracted patch spectra, ``(..., ph, pw)`` rfft, not fftshifted
        (the input of the 2D fit). All leading dimensions are averaged.
    defocus_um : float
        Mean defocus held fixed during the search (for example the 1D estimate).
    phase_shift_deg : float
        Phase shift in degrees held fixed during the search.
    frequency_fit_range_angstroms : tuple[float, float]
        ``(low, high)`` resolution band in Angstroms.
    pixel_spacing_angstroms : float
        Pixel spacing of the spectra.
    voltage_kev, spherical_aberration_mm, amplitude_contrast_fraction : float
        Optics for the CTF model.
    max_astigmatism_um : float
        Largest torch-ctf astigmatism (half of ``defocus_u - defocus_v``) searched.
    astigmatism_step_um : float
        Coarse astigmatism step.
    angle_step_deg : float, optional
        Coarse angle step in degrees. Default 5.
    envelope_B : float, optional
        B-factor of the model envelope, as in the 2D fit. Default 0.
    laser_params : LaserParams or None, optional
        If set with ``model_laser``, the LPP CTF model is used. Default None.
    axis_mask : torch.Tensor or None, optional
        Laser-axis mask; masked pixels are left out of the score. Default None.
    use_amplitude : bool, optional
        Score |CTF| against amplitude spectra instead of CTF^2. Default False.
    image_shape : tuple[int, int] or None, optional
        Real-space ``(h, w)`` of the patches (tells odd from even widths). If None,
        ``(ph, 2 * (pw - 1))`` is assumed.

    Returns
    -------
    tuple[float, float, float]
        ``(astigmatism_um, angle_deg, zncc)``: the best torch-ctf astigmatism, its
        angle in ``[0, 180)`` and the correlation there.
    """
    if max_astigmatism_um <= 0.0 or astigmatism_step_um <= 0.0:
        raise ValueError("max_astigmatism_um and astigmatism_step_um must be > 0")
    if angle_step_deg <= 0.0:
        raise ValueError("angle_step_deg must be > 0")
    device = patch_power_spectra.device
    dtype = patch_power_spectra.dtype
    ph, pw = patch_power_spectra.shape[-2:]
    if image_shape is None:
        image_shape = (int(ph), int(2 * (pw - 1)))
    image_shape = as_image_shape(image_shape)
    mean_ps = patch_power_spectra.reshape(-1, ph, pw).mean(dim=0)

    low_ang, high_ang = frequency_fit_range_angstroms
    band = bandpass_filter(
        low=spatial_frequency_to_fftfreq(1 / low_ang, spacing=pixel_spacing_angstroms),
        high=spatial_frequency_to_fftfreq(
            1 / high_ang, spacing=pixel_spacing_angstroms
        ),
        falloff=0,
        image_shape=image_shape,
        rfft=True,
        fftshift=False,
        device=device,
    )
    mask = band > 0.5
    if axis_mask is not None:
        mask = mask & (axis_mask.to(device) > 0.5)
    data = mean_ps[mask]

    env_2d = b_envelope(
        B=torch.tensor(envelope_B, device=device),
        image_shape=image_shape,
        pixel_size=pixel_spacing_angstroms,
        rfft=True,
        fftshift=False,
        device=device,
    ).to(dtype)
    ones = torch.ones_like(env_2d)

    def score(astig_um: torch.Tensor, angle_deg: torch.Tensor) -> torch.Tensor:
        n = astig_um.numel()
        model = compute_ctf2_t(
            defocus_t=torch.full((n,), defocus_um, device=device, dtype=dtype),
            phase_shift_t=torch.full((n,), phase_shift_deg, device=device, dtype=dtype),
            astig_clamped=astig_um.clamp(min=1.0e-6),
            astig_angle_clamped=angle_deg,
            image_shape=image_shape,
            pixel_spacing_angstroms=pixel_spacing_angstroms,
            voltage_kev=voltage_kev,
            spherical_aberration_mm=spherical_aberration_mm,
            amplitude_contrast_fraction=amplitude_contrast_fraction,
            env_2d=env_2d,
            bp_filter=ones,
            laser_params=laser_params,
            use_amplitude=use_amplitude,
        )
        return _masked_zncc(model[:, mask], data)

    def grid_best(
        astigs: torch.Tensor, angles: torch.Tensor
    ) -> tuple[float, float, float]:
        best = (-float("inf"), 0.0, 0.0)
        with torch.no_grad():
            for angle in angles.tolist():
                cc = score(astigs, torch.full_like(astigs, angle))
                i = int(torch.argmax(cc))
                if float(cc[i]) > best[0]:
                    best = (float(cc[i]), float(astigs[i]), angle)
        return best

    astigs = torch.arange(
        0.0,
        max_astigmatism_um + 0.5 * astigmatism_step_um,
        astigmatism_step_um,
        device=device,
        dtype=dtype,
    )
    angles = torch.arange(0.0, 180.0, angle_step_deg, device=device, dtype=dtype)
    _cc, a0, phi0 = grid_best(astigs, angles)

    fine_step = astigmatism_step_um * _FINE_ASTIG_FRACTION
    fine_astigs = torch.arange(
        max(a0 - astigmatism_step_um, 0.0),
        a0 + astigmatism_step_um + 0.5 * fine_step,
        fine_step,
        device=device,
        dtype=dtype,
    )
    half_width = max(_FINE_ANGLE_HALF_WIDTH_DEG, angle_step_deg)
    fine_angles = torch.arange(
        phi0 - half_width,
        phi0 + half_width + 0.5 * _FINE_ANGLE_STEP_DEG,
        _FINE_ANGLE_STEP_DEG,
        device=device,
        dtype=dtype,
    )
    cc, a1, phi1 = grid_best(fine_astigs, fine_angles)
    return a1, phi1 % 180.0, cc
