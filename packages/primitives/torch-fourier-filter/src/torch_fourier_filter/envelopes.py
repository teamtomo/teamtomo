"""Envelope functions for the Fourier filter."""

import torch
from torch_ctf import calculate_relativistic_electron_wavelength
from torch_grid_utils.fftfreq_grid import fftfreq_grid

from torch_fourier_filter.dose_weight import _check_frame_bfactors


def _b_envelope(frequency_grid_px: torch.Tensor, B: float) -> torch.Tensor:
    """
    Compute a B-factor envelope from a pre-computed frequency grid.

    Parameters
    ----------
    frequency_grid_px: torch.Tensor
        Frequency grid in Å⁻¹, e.g.
        ``fftfreq_grid(image_shape, norm=True) / pixel_size``.
    B: float
        The B-factor value.

    Returns
    -------
    torch.Tensor
        B-factor envelope
    """
    divisor = 4  # this is 4 for amplitude, 2 for intensity
    return torch.exp(-(B * frequency_grid_px**2) / divisor)


def b_envelope(
    B: float,
    image_shape: tuple[int, int] | tuple[int, int, int],
    pixel_size: float,
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Create a B-factor envelope for a Fourier transform.

    Parameters
    ----------
    B: float
        The B-factor value.
        Suggested value is 5 A^2 / e-/A^2
    image_shape: tuple[int, ...]
        Shape of the real space the dft is from input image.
    pixel_size: float
        The pixel size of the image in Å.
    rfft: bool
        Whether the input is from an rfft (True) or full fft (False).
    fftshift: bool
        Whether the input is fftshifted.
    device: torch.device
        Device to place tensors on.

    Returns
    -------
    torch.Tensor
        B-factor envelope
    """
    frequency_grid_px = (
        fftfreq_grid(
            image_shape=image_shape,
            rfft=rfft,
            fftshift=fftshift,
            norm=True,
            device=device,
        )
        / pixel_size
    )
    return _b_envelope(frequency_grid_px, B)


def _dose_envelope(
    frequency_grid_px: torch.Tensor,
    fluence: float,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
) -> torch.Tensor:
    """
    Compute a Grant & Grigorieff (2015) dose envelope from a frequency grid.

    Parameters
    ----------
    frequency_grid_px: torch.Tensor
        Frequency grid in Å⁻¹, e.g.
        ``fftfreq_grid(image_shape, norm=True) / pixel_size``.
    fluence: float
        The fluence of the electron beam in e-/A^2.
    a: float
        The a parameter of the dose envelope.
    b: float
        The b parameter of the dose envelope.
    c: float
        The c parameter of the dose envelope.

    Returns
    -------
    torch.Tensor
        Dose envelope
    """
    if fluence < c:
        return torch.ones_like(frequency_grid_px)
    return torch.exp(-(fluence - c) / (a * torch.pow(frequency_grid_px, b)))


def dose_envelope(
    fluence: float,
    image_shape: tuple[int, int] | tuple[int, int, int],
    pixel_size: float,
    rfft: bool = True,
    fftshift: bool = False,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Create Grant and Grigorieff 2015 dose envelope for a Fourier transform.

    Parameters
    ----------
    fluence: float
        The fluence of the electron beam in e-/A^2.
    image_shape: tuple[int, ...]
        Shape of the real space the dft is from input image.
    pixel_size: float
        The pixel size of the image in Å.
    rfft: bool
        Whether the input is from an rfft (True) or full fft (False).
    fftshift: bool
        Whether the input is fftshifted.
    a: float
        The a parameter of the dose envelope.
    b: float
        The b parameter of the dose envelope.
    c: float
        The c parameter of the dose envelope.
    device: torch.device
        Device to place tensors on.

    Returns
    -------
    torch.Tensor
        Dose envelope
    """
    frequency_grid_px = (
        fftfreq_grid(
            image_shape=image_shape,
            rfft=rfft,
            fftshift=fftshift,
            norm=True,
            device=device,
        )
        / pixel_size
    )
    return _dose_envelope(frequency_grid_px, fluence, a, b, c)


def _Cs_envelope(
    frequency_grid_px: torch.Tensor,
    spherical_aberration: float,  # in mm
    defocus: float,  # units in microns, positive for underfocus
    voltage: float = 300,  # in kV
    alpha: float = 0.005,  # semiangle in mrad
) -> torch.Tensor:
    """
    Compute a Cs envelope from a pre-computed frequency grid.

    Parameters
    ----------
    frequency_grid_px: torch.Tensor
        Frequency grid in Å⁻¹, e.g.
        ``fftfreq_grid(image_shape, norm=True) / pixel_size``.
    spherical_aberration: float
        The Cs value in mm
    defocus: float
        The defocus value in microns. Positive for underfocus.
    voltage: float
        The voltage of the microscope in kV.
    alpha: float
        The semiangle in mrad.

    Returns
    -------
    torch.Tensor
        Cs envelope
    """
    voltage *= 1e3  # kV -> V
    _lambda = (
        calculate_relativistic_electron_wavelength(voltage) * 1e10
    )  # wavelength meters -> angstroms
    Cs = spherical_aberration * 1e7  # mm -> angstroms
    defocus *= 1e4  # microns -> angstroms

    aperture_term = (torch.pi * (alpha / 1000) / _lambda) ** 2
    spherical_term = Cs * _lambda**3 * frequency_grid_px**3
    defocus_term = _lambda * defocus * frequency_grid_px
    phase_deviation = spherical_term + defocus_term

    return torch.exp(-aperture_term * phase_deviation**2)


def Cs_envelope(
    spherical_aberration: float,  # in mm
    defocus: float,  # units in microns, positive for underfocus
    image_shape: tuple[int, int] | tuple[int, int, int],
    pixel_size: float,  # in angstroms
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device = None,
    voltage: float = 300,  # in kV
    alpha: float = 0.005,  # semiangle in mrad
) -> torch.Tensor:
    """
    Create a Cs envelope for a Fourier transform.

    Parameters
    ----------
    spherical_aberration: float
        The Cs value in mm
    defocus: float
        The defocus value in microns. Positive for underfocus.
    image_shape: tuple[int, ...]
        Shape of the real space the dft is from input image.
    pixel_size: float
        The pixel size of the image in Å.
    rfft: bool
        Whether the input is from an rfft (True) or full fft (False).
    fftshift: bool
        Whether the input is fftshifted.
    device: torch.device
        Device to place tensors on.
    voltage: float
        The voltage of the microscope in kV.
    alpha: float
        The semiangle in mrad.

    Returns
    -------
    torch.Tensor
        Cs envelope
    """
    frequency_grid_px = (
        fftfreq_grid(
            image_shape=image_shape,
            rfft=rfft,
            fftshift=fftshift,
            norm=True,
            device=device,
        )
        / pixel_size
    )
    return _Cs_envelope(
        frequency_grid_px, spherical_aberration, defocus, voltage, alpha
    )


def _Cc_envelope(
    frequency_grid_px: torch.Tensor,
    chromatic_aberration: float,  # in mm
    voltage: float = 300,  # in kV
    energy_spread: float = 0.7,  # in eV
    deltaV_V: float = 0.06e-6,
    deltaI_I: float = 0.01e-6,
) -> torch.Tensor:
    """
    Compute a Cc envelope from a pre-computed frequency grid.

    Parameters
    ----------
    frequency_grid_px: torch.Tensor
        Frequency grid in Å⁻¹, e.g.
        ``fftfreq_grid(image_shape, norm=True) / pixel_size``.
    chromatic_aberration: float
        The Cc value in mm
    voltage: float
        The voltage of the microscope in kV.
    energy_spread: float
        The FWHM of the energy spread in eV.
    deltaV_V: float
        The relative voltage spread.
    deltaI_I: float
        The relative current spread

    Returns
    -------
    torch.Tensor
        Cc envelope
    """
    voltage *= 1e3  # kV -> V
    _lambda = (
        calculate_relativistic_electron_wavelength(voltage) * 1e10
    )  # wavelength meters -> angstroms
    Cc = chromatic_aberration * 1e7  # mm -> angstroms

    focus_spread = Cc * (
        ((energy_spread / voltage) ** 2 + deltaV_V**2 + (2 * deltaI_I) ** 2) ** 0.5
    )
    return torch.exp(
        -0.5 * ((torch.pi * _lambda * focus_spread * (frequency_grid_px) ** 2) ** 2)
    )


def Cc_envelope(
    chromatic_aberration: float,  # in mm
    image_shape: tuple[int, int] | tuple[int, int, int],
    pixel_size: float,  # in angstroms
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device = None,
    voltage: float = 300,  # in kV
    energy_spread: float = 0.7,  # in eV
    deltaV_V: float = 0.06e-6,
    deltaI_I: float = 0.01e-6,
) -> torch.Tensor:
    """
    Create a Cc envelope for a Fourier transform.

    Parameters
    ----------
    chromatic_aberration: float
        The Cc value in mm
    image_shape: tuple[int, ...]
        Shape of the real space the dft is from input image.
    pixel_size: float
        The pixel size of the image in Å.
    rfft: bool
        Whether the input is from an rfft (True) or full fft (False).
    fftshift: bool
        Whether the input is fftshifted.
    device: torch.device
        Device to place tensors on.
    voltage: float
        The voltage of the microscope in kV.
    energy_spread: float
        The FWHM of the energy spread in eV.
    deltaV_V: float
        The relative voltage spread.
    deltaI_I: float
        The relative current spread

    Returns
    -------
    torch.Tensor
        Cc envelope
    """
    frequency_grid_px = (
        fftfreq_grid(
            image_shape=image_shape,
            rfft=rfft,
            fftshift=fftshift,
            norm=True,
            device=device,
        )
        / pixel_size
    )
    return _Cc_envelope(
        frequency_grid_px,
        chromatic_aberration,
        voltage,
        energy_spread,
        deltaV_V,
        deltaI_I,
    )


def _log_bfactor_amplitudes(
    frame_bfactors: torch.Tensor,
    frame_log_scales: torch.Tensor,
    frequency: torch.Tensor,
) -> torch.Tensor:
    """``B_f k^2 / 4 + C_f``, shaped ``(n_frames, *frequency.shape)``."""
    k2 = frequency**2
    shape = (-1,) + (1,) * frequency.ndim
    b = frame_bfactors.to(frequency.device, k2.dtype).reshape(shape)
    c = frame_log_scales.to(frequency.device, k2.dtype).reshape(shape)
    return b * k2[None] / 4 + c


def matched_envelope(
    frequency: torch.Tensor,
    frame_bfactors: torch.Tensor,
    frame_log_scales: torch.Tensor,
    damage_bfactors: torch.Tensor | None = None,
    damage_log_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """The signal envelope of a sum of frames weighted with per-frame B-factors.

    ``E(k) = sum_f W_f a_f / sqrt(sum_f W_f^2)``, normalised to E(0) = 1, with
    ``W_f = exp(B_f k^2 / 4 + C_f)`` the sum's weights (as `dose_weight_movie` gives
    with `frame_bfactors` and `frame_log_scales`) and a_f the frames' signal
    amplitudes under the damage. By default the damage is the weights, when E
    reduces to ``sqrt(sum_f a_f^2)``. A template whose envelope matches the sum's is
    the matched filter for that sum.

    Parameters
    ----------
    frequency : torch.Tensor
        Spatial frequencies in 1/A, any shape.
    frame_bfactors, frame_log_scales : torch.Tensor
        ``(n_frames,)`` B-factors (A^2) and log scales the sum was weighted with.
    damage_bfactors, damage_log_scales : torch.Tensor, optional
        ``(n_frames,)`` B-factors and log scales of the frames' damage, for the
        same frames. Give both or neither. Default: the sum's weights.

    Returns
    -------
    torch.Tensor
        The envelope, shaped like ``frequency``.
    """
    weights = _check_frame_bfactors(frame_bfactors, frame_log_scales)
    if weights is None:
        raise ValueError("matched_envelope needs frame_bfactors and frame_log_scales")
    if (damage_bfactors is None) != (damage_log_scales is None):
        raise ValueError("give both damage_bfactors and damage_log_scales, or neither")
    damage = _check_frame_bfactors(damage_bfactors, damage_log_scales)
    if damage is None:
        damage = weights
    if damage[0].numel() != weights[0].numel():
        raise ValueError(
            f"the damage has {damage[0].numel()} frames, the weights "
            f"{weights[0].numel()}"
        )
    # Log space: at high frequency every frame's amplitude can underflow
    k = torch.cat(
        [
            torch.zeros(1, dtype=frequency.dtype, device=frequency.device),
            frequency.reshape(-1),
        ]
    )
    lw = _log_bfactor_amplitudes(*weights, k)
    la = _log_bfactor_amplitudes(*damage, k)
    m = (lw + la).max(0).values
    mw = lw.max(0).values
    log_e = (
        m
        + torch.log(torch.exp(lw + la - m).sum(0))
        - mw
        - 0.5 * torch.log(torch.exp(2 * (lw - mw)).sum(0))
    )
    return torch.exp(log_e[1:] - log_e[0]).reshape(frequency.shape)
