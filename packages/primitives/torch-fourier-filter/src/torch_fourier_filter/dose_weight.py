"""Dose weighting functions for Fourier filtering.

This module provides dose weighting implementations with different
memory efficiency characteristics:

1. `dose_weight_movie()` - Main function with optional memory-efficient processing
2. `dose_weight_movie_memory_efficient_2d()` - Memory-efficient chunked processing
3. `dose_weight_2d()` - Core dose weighting for individual frames/stacks
4. `dose_weight_normalization_grid()` and `dose_weight_frame_chunk()` - Streaming,
   for movies whose frames are read a few at a time

Memory Usage Comparison:
- Original: ~5 * n_frames * h * w * 8 bytes (all frames in memory)
- Memory Efficient: ~2 * chunk_size * h * w * 8 bytes (chunked processing)

For large movies that don't fit in memory, use `memory_efficient=True` in
`dose_weight_movie()` or call `dose_weight_movie_memory_efficient_2d()` directly.

Two models of the per-frame weights are available. Both have the form

    w_f(k) = exp(-x_f / N(k) + c_f)

and are normalised at each frequency by sqrt(sum_f w_f(k)^2):

- Grant and Grigorieff (2015), the default: x_f is frame f's cumulative dose, N(k)
  twice the critical exposure and c_f = 0.
- RELION's per-frame B-factors (Scheres, 2014), w_f(k) = exp(B_f k^2 / 4 + C_f):
  x_f = -B_f, N(k) = 4 / k^2 and c_f = C_f. Select it by giving `frame_bfactors`
  and `frame_log_scales` to `dose_weight_movie()`, `dose_weight_normalization_grid()`
  and `dose_weight_frame_chunk()`.
"""

import einops
import torch
from torch_grid_utils.fftfreq_grid import fftfreq_norm


def critical_exposure(
    fft_freq: torch.Tensor,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
    voltage: float = 300.0,
) -> torch.Tensor:
    """
    Calculate the critical exposure using the Grant and Grigorieff 2015 formula.

    Ne = a * fft_freq^b + c

    Parameters
    ----------
    fft_freq: torch.Tensor
        The frequency grid of the Fourier transform.
    a: float
        The a parameter for the critical exposure formula. Default is 0.245.
    b: float
        The b parameter for the critical exposure formula. Default is -1.665.
    c: float
        The c parameter for the critical exposure formula. Default is 2.81.
    voltage: float
        The acceleration voltage in kV. The formula holds at 300 kV. Damage is faster
        at 200 and 100 kV, where the critical exposure is lower. Default is 300.

    Returns
    -------
        The critical exposure for the given frequency grid.
    """
    eps = 1e-10
    Ne = a * torch.pow(fft_freq.clamp(min=eps), b) + c
    return Ne * _voltage_damage_divisor(voltage)


def critical_exposure_bfactor(fft_freq: torch.Tensor, bfactor: float) -> torch.Tensor:
    """
    Calculate the critical exposure using a user defined B-factor.

    Parameters
    ----------
    fft_freq: torch.Tensor
        The frequency grid of the Fourier transform.
    bfactor: float
        The B-factor to use.

    Returns
    -------
        The critical exposure for the given frequency grid.
    """
    eps = 1e-10
    Ne = 4 / (bfactor * fft_freq.clamp(min=eps) ** 2)
    return Ne


def _critical_exposure_grid(
    image_shape: tuple[int, int] | tuple[int, int, int],
    pixel_size: float,
    crit_exposure_bfactor: int | float = -1,
    rfft: bool = True,
    fftshift: bool = False,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Per-frequency critical exposure Ne(k), unscaled (no Eq. 5 factor of 2)."""
    fft_freq_px = fftfreq_norm(
        image_shape=image_shape,
        rfft=rfft,
        fftshift=fftshift,
        device=device,
    )
    fft_freq_px = fft_freq_px / pixel_size  # Convert to Angstrom^-1

    if crit_exposure_bfactor == -1:
        return critical_exposure(fft_freq=fft_freq_px, a=a, b=b, c=c)
    elif crit_exposure_bfactor >= 0:
        return critical_exposure_bfactor(
            fft_freq=fft_freq_px, bfactor=crit_exposure_bfactor
        )
    raise ValueError("B-factor must be positive or -1.")


def _exposure_grid(
    image_shape: tuple[int, int],
    pixel_size: float,
    crit_exposure_bfactor: int | float = -1,
    rfft: bool = True,
    fftshift: bool = False,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
    device: torch.device | None = None,
    frame_bfactors: bool = False,
) -> torch.Tensor:
    """N(k), the per-frequency scale of the weights' exponent -x_f / N(k).

    For Grant and Grigorieff, twice the critical exposure (Eq. 5's factor of 2). For
    per-frame B-factors, 4 / k^2: the critical exposure of a 1 A^2 B-factor.
    """
    if frame_bfactors:
        return _critical_exposure_grid(
            image_shape=image_shape,
            pixel_size=pixel_size,
            crit_exposure_bfactor=1.0,
            rfft=rfft,
            fftshift=fftshift,
            device=device,
        )
    eps = 1e-10
    return (
        _critical_exposure_grid(
            image_shape=image_shape,
            pixel_size=pixel_size,
            crit_exposure_bfactor=crit_exposure_bfactor,
            rfft=rfft,
            fftshift=fftshift,
            a=a,
            b=b,
            c=c,
            device=device,
        )
        * 2  # Apply factor of 2 from Eq. 5 (factoring out 0.5)
    ).clamp(min=eps)


def _voltage_damage_divisor(voltage: float) -> float:
    """Exposure divisor for faster damage at 200 and 100 kV, consistent with RELION."""
    if abs(voltage - 200) <= 2:
        return 0.8
    elif abs(voltage - 100) <= 2:
        return 0.64
    return 1.0


def _apply_voltage_correction(dose: torch.Tensor, voltage: float) -> torch.Tensor:
    """Apply voltage-dependent damage correction, consistent with RELION."""
    return dose / _voltage_damage_divisor(voltage)


def _validate_and_reshape_dose(
    dose: torch.Tensor | float, image_dft: torch.Tensor
) -> torch.Tensor | float:
    """Check a per-batch-element dose tensor matches image_dft's batch shape."""
    if isinstance(dose, torch.Tensor) and dose.numel() > 1 and image_dft.ndim > 2:
        image_batch_shape = image_dft.shape[:-2]
        dose_shape = dose.shape
        if dose_shape != image_batch_shape:
            raise ValueError(
                f"dose tensor shape {dose_shape} "
                f"does not match image batch dimensions {image_batch_shape}"
            )
        dose = einops.rearrange(dose, "... -> ... 1 1")
    return dose


def _dose_weights(
    dose: torch.Tensor, Ne: torch.Tensor, log_scale: torch.Tensor | None = None
) -> torch.Tensor:
    """Per-frequency, per-frame weight exp(-dose / Ne + log_scale).

    Grant & Grigorieff (2015) Eq. 5 has no log scale.
    """
    if log_scale is None:
        return torch.exp(-dose / Ne)
    return torch.exp(-dose / Ne + log_scale)


def _frame_doses(
    n_frames: int,
    pre_exposure: float,
    dose_per_frame: float,
    start_idx: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Cumulative dose after each frame in [start_idx, start_idx + n_frames)."""
    frame_indices = torch.arange(
        start_idx, start_idx + n_frames, dtype=torch.float32, device=device
    )
    return pre_exposure + dose_per_frame * (frame_indices + 1)


def _check_frame_bfactors(
    frame_bfactors: torch.Tensor | None,
    frame_log_scales: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Check per-frame B-factors and log scales; None selects Grant and Grigorieff."""
    if (frame_bfactors is None) != (frame_log_scales is None):
        raise ValueError("give both frame_bfactors and frame_log_scales, or neither")
    if frame_bfactors is None or frame_log_scales is None:
        return None
    bfactors = torch.as_tensor(frame_bfactors).reshape(-1)
    log_scales = torch.as_tensor(frame_log_scales).reshape(-1)
    if bfactors.numel() == 0:
        raise ValueError("frame B-factors need at least one frame")
    if bfactors.numel() != log_scales.numel():
        raise ValueError(
            f"{bfactors.numel()} frame B-factors but {log_scales.numel()} log scales"
        )
    if not (torch.isfinite(bfactors).all() and torch.isfinite(log_scales).all()):
        raise ValueError("frame_bfactors and frame_log_scales must be finite")
    return bfactors, log_scales


def _frame_exposures(
    start_idx: int,
    n_frames: int,
    pre_exposure: float,
    dose_per_frame: float,
    voltage: float,
    frame_bfactors: tuple[torch.Tensor, torch.Tensor] | None,
    Ne: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(x_f, c_f)`` of the weights exp(-x_f / N(k) + c_f) for some frames.

    For Grant and Grigorieff, x_f is the frames' cumulative dose and there is no
    c_f. For per-frame B-factors, ``x_f = -B_f`` and ``c_f = C_f``, both taken
    relative to the frame with the largest B-factor (of the whole movie, which
    `frame_bfactors` holds). The normalised weights do not change, and that frame's
    weight is 1 at every frequency, so the sum of squared weights cannot underflow.
    """
    if frame_bfactors is None:
        doses = _frame_doses(
            n_frames,
            pre_exposure,
            dose_per_frame,
            start_idx=start_idx,
            device=Ne.device,
        )
        return _apply_voltage_correction(doses, voltage), None
    bfactors, log_scales = frame_bfactors
    if start_idx + n_frames > bfactors.numel():
        raise ValueError(
            f"frames {start_idx} to {start_idx + n_frames} of a movie with "
            f"{bfactors.numel()} frame B-factors"
        )
    best = torch.argmax(bfactors)
    exposures = bfactors[best] - bfactors[start_idx : start_idx + n_frames]
    log_scales = log_scales[start_idx : start_idx + n_frames] - log_scales[best]
    return (
        exposures.to(device=Ne.device, dtype=Ne.dtype),
        log_scales.to(device=Ne.device, dtype=Ne.dtype),
    )


def _normalization(
    Ne: torch.Tensor,
    exposures: torch.Tensor,
    log_scales: torch.Tensor | None,
    chunk_size: int,
) -> torch.Tensor:
    """sqrt(sum_f w_f(k)^2) over all the frames, `chunk_size` frames at a time."""
    eps = 1e-10
    n_frames = exposures.shape[0]
    sum_weight_sq = torch.zeros_like(Ne)
    for start_idx in range(0, n_frames, chunk_size):
        end_idx = min(start_idx + chunk_size, n_frames)
        weights = _dose_weights(
            exposures[start_idx:end_idx, None, None],
            Ne[None],
            None if log_scales is None else log_scales[start_idx:end_idx, None, None],
        )
        sum_weight_sq += (weights**2).sum(dim=0)
    return torch.sqrt(sum_weight_sq.clamp(min=eps))


def _weight_frames(
    frames_dft: torch.Tensor,
    Ne: torch.Tensor,
    normalization: torch.Tensor,
    exposures: torch.Tensor,
    log_scales: torch.Tensor | None,
    in_place: bool = False,
) -> torch.Tensor:
    """Multiply frames' DFTs by their normalised weights."""
    weights = (
        _dose_weights(
            exposures[:, None, None],
            Ne[None],
            None if log_scales is None else log_scales[:, None, None],
        )
        / normalization[None]
    )
    if in_place:
        frames_dft *= weights
        return frames_dft
    return frames_dft * weights


def _weight_movie(
    movie_dft: torch.Tensor,
    Ne: torch.Tensor,
    exposures: torch.Tensor,
    log_scales: torch.Tensor | None,
    chunk_size: int,
) -> torch.Tensor:
    """Normalise and apply the weights, `chunk_size` frames at a time."""
    n_frames = movie_dft.shape[0]
    normalization = _normalization(Ne, exposures, log_scales, chunk_size)
    if chunk_size >= n_frames:
        return _weight_frames(movie_dft, Ne, normalization, exposures, log_scales)
    result = torch.empty_like(movie_dft)
    for start_idx in range(0, n_frames, chunk_size):
        end_idx = min(start_idx + chunk_size, n_frames)
        result[start_idx:end_idx] = _weight_frames(
            movie_dft[start_idx:end_idx],
            Ne,
            normalization,
            exposures[start_idx:end_idx],
            None if log_scales is None else log_scales[start_idx:end_idx],
        )
    return result


def dose_weight_2d(
    image_dft: torch.Tensor,  # shape (..., h, w)
    image_shape: tuple[int, int],  # shape (h, w)
    pixel_size: float,
    dose: torch.Tensor | float,  # shape (..., ) or float
    voltage: float = 300.0,
    crit_exposure_bfactor: int | float = -1,
    rfft: bool = True,
    fftshift: bool = False,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Apply dose weighting to an image or stack.

    This function implements the dose weighting algorithm following Grant and
    Grigorieff 2015, applying different weights to each frame based on cumulative
    dose and then normalizing across frames.

    Parameters
    ----------
    image_dft : torch.Tensor
        Complex tensor containing imagesin Fourier space with shape
        (..., h, w) for rfft=True or (..., h, w) for full fft.
    image_shape : tuple[int, int]
        The shape of the real space images (h, w).
    pixel_size : float
        The pixel size of the images, in Angstroms.
    dose : torch.Tensor | float, optional
        The dose, in e-/A^2.
    voltage : float, optional
        The acceleration voltage in kV. Affects damage correction for 100kV and 200kV.
        Default is 300.0.
    crit_exposure_bfactor : int | float, optional
        The B factor for dose weighting based on critical exposure. If -1,
        then use Grant and Grigorieff (2015) values. Default is -1.
    rfft : bool, optional
        Whether the input DFT is from a real FFT. Default is True.
    fftshift : bool, optional
        Whether the input DFT is fftshifted. Default is False.
    a : float, optional
        The a parameter for the critical exposure formula. Default is 0.245.
    b : float, optional
        The b parameter for the critical exposure formula. Default is -1.665.
    c : float, optional
        The c parameter for the critical exposure formula. Default is 2.81.
    device : torch.device | None, optional
        The device to use for the calculation. If None, infers device from movie_dft.
        Default is None.

    Returns
    -------
    torch.Tensor
        The dose-weighted movie frames with the same shape as input.
    """
    dose = _validate_and_reshape_dose(dose, image_dft)

    # Determine device
    if device is None:
        device = image_dft.device

    # Move movie_dft to specified device if needed
    image_dft = image_dft.to(device)

    dose = _apply_voltage_correction(dose, voltage)

    eps = 1e-10
    Ne = _exposure_grid(
        image_shape=image_shape,
        pixel_size=pixel_size,
        crit_exposure_bfactor=crit_exposure_bfactor,
        rfft=rfft,
        fftshift=fftshift,
        a=a,
        b=b,
        c=c,
        device=device,
    )

    # Calculate weights for each frame at each frequency
    # Reshape for broadcasting: dose (..., 1, 1) and Ne (1, h, w)
    # Expand Ne to match the number of leading dimensions in dose/image_dft
    n_leading = len(image_dft.shape) - 2  # number of ... dims
    Ne_expanded = einops.rearrange(Ne, "h w -> " + " ".join(["1"] * n_leading) + " h w")
    weights = _dose_weights(dose, Ne_expanded)  # Shape: (..., h, w)

    # Apply weights to each image
    weighted_images = image_dft * weights

    # Calculate sum of squared weights for normalization (Eq. 9)
    sum_weight_sq = einops.reduce(weights**2, "... h w -> h w", "sum")
    sum_weight_sq = torch.sqrt(sum_weight_sq.clamp(min=eps))

    # Normalize all frames by the sum of squared weights
    sum_weight_sq_expanded = einops.rearrange(
        sum_weight_sq, "h w -> " + " ".join(["1"] * n_leading) + " h w"
    )
    normalized_frames = weighted_images / sum_weight_sq_expanded

    return normalized_frames


def dose_weight_movie_memory_efficient_2d(
    image_dft: torch.Tensor,
    image_shape: tuple[int, int],
    pixel_size: float,
    dose: torch.Tensor,
    voltage: float = 300.0,
    crit_exposure_bfactor: int | float = -1,
    rfft: bool = True,
    fftshift: bool = False,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
    device: torch.device | None = None,
    chunk_size: int = 100,
) -> torch.Tensor:
    """
    Memory-efficient dose weighting for movies using chunked processing.

    This function processes movies in chunks to avoid memory issues: a first pass
    sums the squared weights over all frames for the normalization, and a second
    weights the frames a chunk at a time.

    Parameters
    ----------
    image_dft : torch.Tensor
        Complex tensor containing movie frames in Fourier space with shape
        (n_frames, h, w) for rfft=True or (n_frames, h, w) for full fft.
    image_shape : tuple[int, int]
        The shape of the real space images (h, w).
    pixel_size : float
        The pixel size of the images, in Angstroms.
    dose : torch.Tensor
        Pre-calculated doses for each frame, in e-/A^2.
    voltage : float, optional
        The acceleration voltage in kV. Affects damage correction for 100kV and 200kV.
        Default is 300.0.
    crit_exposure_bfactor : int | float, optional
        The B factor for dose weighting based on critical exposure. If -1,
        then use Grant and Grigorieff (2015) values. Default is -1.
    rfft : bool, optional
        Whether the input DFT is from a real FFT. Default is True.
    fftshift : bool, optional
        Whether the input DFT is fftshifted. Default is False.
    a : float, optional
        The a parameter for the critical exposure formula. Default is 0.245.
    b : float, optional
        The b parameter for the critical exposure formula. Default is -1.665.
    c : float, optional
        The c parameter for the critical exposure formula. Default is 2.81.
    device : torch.device | None, optional
        The device to use for the calculation. If None, infers device from movie_dft.
        Default is None.
    chunk_size : int, optional
        The number of frames to process in each chunk. Default is 100.

    Returns
    -------
    torch.Tensor
        The dose-weighted movie frames with the same shape as input.
    """
    dose = _validate_and_reshape_dose(dose, image_dft)

    # Determine device
    if device is None:
        device = image_dft.device

    # Move image_dft to specified device if needed
    image_dft = image_dft.to(device)

    dose = _apply_voltage_correction(dose, voltage)

    Ne = _exposure_grid(
        image_shape=image_shape,
        pixel_size=pixel_size,
        crit_exposure_bfactor=crit_exposure_bfactor,
        rfft=rfft,
        fftshift=fftshift,
        a=a,
        b=b,
        c=c,
        device=device,
    )
    exposures = torch.as_tensor(dose, device=Ne.device).reshape(-1)
    return _weight_movie(image_dft, Ne, exposures, None, chunk_size)


def dose_weight_normalization_grid(
    image_shape: tuple[int, int],
    pixel_size: float,
    n_frames: int,
    pre_exposure: float = 0.0,
    dose_per_frame: float = 1.0,
    voltage: float = 300.0,
    crit_exposure_bfactor: int | float = -1,
    rfft: bool = True,
    fftshift: bool = False,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
    device: torch.device | None = None,
    chunk_size: int = 16,
    frame_bfactors: torch.Tensor | None = None,
    frame_log_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute the per-frequency critical exposure and normalization grids.

    With `dose_weight_frame_chunk`, weights a movie a few frames at a time.

    Parameters
    ----------
    image_shape : tuple[int, int]
        The shape of the real space images (h, w).
    pixel_size : float
        The pixel size of the images, in Angstroms.
    n_frames : int
        The total number of frames in the movie.
    pre_exposure : float, optional
        The pre-exposure before the first frame, in e-/A^2. Default is 0.0.
    dose_per_frame : float, optional
        The dose per frame, in e-/A^2. Default is 1.0.
    voltage : float, optional
        The acceleration voltage in kV. Affects damage correction for 100kV and 200kV.
        Default is 300.0.
    crit_exposure_bfactor : int | float, optional
        The B factor for dose weighting based on critical exposure. If -1,
        then use Grant and Grigorieff (2015) values. Default is -1.
    rfft : bool, optional
        Whether the grid should match a real FFT. Default is True.
    fftshift : bool, optional
        Whether the grid should be fftshifted. Default is False.
    a : float, optional
        The a parameter for the critical exposure formula. Default is 0.245.
    b : float, optional
        The b parameter for the critical exposure formula. Default is -1.665.
    c : float, optional
        The c parameter for the critical exposure formula. Default is 2.81.
    device : torch.device | None, optional
        The device to compute the grids on. Default is None.
    chunk_size : int, optional
        Number of frames' doses to accumulate at a time while summing
        squared weights across all `n_frames`. Default is 16.
    frame_bfactors, frame_log_scales : torch.Tensor, optional
        ``(n_frames,)`` per-frame B-factors (A^2) and log scales, to weight the
        frames with exp(B_f k^2 / 4 + C_f) instead of Grant and Grigorieff's model.
        Give both or neither. With them, `pre_exposure`, `dose_per_frame`,
        `voltage`, `crit_exposure_bfactor` and `a`, `b`, `c` are not used. Default
        is None (Grant and Grigorieff).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        `(Ne, normalization)`, each shaped like the frequency grid for
        `image_shape` (i.e. `(h, w // 2 + 1)` for `rfft=True`). `Ne` is the
        critical exposure grid (4 / k^2 with frame B-factors); `normalization`
        is the sqrt of the summed squared weights across all `n_frames`, to be
        divided into each frame's weight.
    """
    bfactors = _check_frame_bfactors(frame_bfactors, frame_log_scales)
    if bfactors is not None and bfactors[0].numel() != n_frames:
        raise ValueError(
            f"{bfactors[0].numel()} frame B-factors for a movie of {n_frames} frames"
        )
    Ne = _exposure_grid(
        image_shape=image_shape,
        pixel_size=pixel_size,
        crit_exposure_bfactor=crit_exposure_bfactor,
        rfft=rfft,
        fftshift=fftshift,
        a=a,
        b=b,
        c=c,
        device=device,
        frame_bfactors=bfactors is not None,
    )
    exposures, log_scales = _frame_exposures(
        0, n_frames, pre_exposure, dose_per_frame, voltage, bfactors, Ne
    )
    return Ne, _normalization(Ne, exposures, log_scales, chunk_size)


def dose_weight_frame_chunk(
    chunk_dft: torch.Tensor,
    frame_start_idx: int,
    Ne: torch.Tensor,
    normalization: torch.Tensor,
    pre_exposure: float = 0.0,
    dose_per_frame: float = 1.0,
    voltage: float = 300.0,
    in_place: bool = False,
    frame_bfactors: torch.Tensor | None = None,
    frame_log_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dose weight one contiguous chunk of a movie's frames' Fourier transforms.

    Use with `dose_weight_normalization_grid` to dose weight a movie a few
    frames at a time, without holding every frame's weights in memory.

    Parameters
    ----------
    chunk_dft : torch.Tensor
        ``(n_chunk, h, w)`` DFTs of frames ``frame_start_idx`` to
        ``frame_start_idx + n_chunk`` of the movie.
    frame_start_idx : int
        The index of the chunk's first frame in the movie.
    Ne, normalization : torch.Tensor
        From `dose_weight_normalization_grid`, over all the movie's frames.
    pre_exposure, dose_per_frame, voltage : float, optional
        As given to `dose_weight_normalization_grid`.
    in_place : bool, optional
        Multiply `chunk_dft` in place. Default is False.
    frame_bfactors, frame_log_scales : torch.Tensor, optional
        The whole movie's per-frame B-factors and log scales, as given to
        `dose_weight_normalization_grid`. Default is None (Grant and Grigorieff).

    Returns
    -------
    torch.Tensor
        The weighted chunk.
    """
    exposures, log_scales = _frame_exposures(
        frame_start_idx,
        chunk_dft.shape[0],
        pre_exposure,
        dose_per_frame,
        voltage,
        _check_frame_bfactors(frame_bfactors, frame_log_scales),
        Ne,
    )
    return _weight_frames(
        chunk_dft, Ne, normalization, exposures, log_scales, in_place=in_place
    )


def dose_weight_movie(
    movie_dft: torch.Tensor,
    image_shape: tuple[int, int],
    pixel_size: float,
    pre_exposure: float = 0.0,
    dose_per_frame: float = 1.0,
    voltage: float = 300.0,
    crit_exposure_bfactor: int | float = -1,
    rfft: bool = True,
    fftshift: bool = False,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
    device: torch.device | None = None,
    memory_efficient: bool = False,
    chunk_size: int = 10,
    frame_bfactors: torch.Tensor | None = None,
    frame_log_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Apply per-frame dose weighting to a movie in Fourier space.

    Each frame is weighted at each frequency, and the weights are normalized so
    that their squares sum to one over the frames. By default the weights follow
    Grant and Grigorieff 2015, from each frame's cumulative dose. With
    `frame_bfactors` and `frame_log_scales` they follow RELION's per-frame
    B-factor model, exp(B_f k^2 / 4 + C_f).

    Parameters
    ----------
    movie_dft : torch.Tensor
        Complex tensor containing movie frames in Fourier space with shape
        (n_frames, h, w) for rfft=True or (n_frames, h, w) for full fft.
    image_shape : tuple[int, int]
        The shape of the real space images (h, w).
    pixel_size : float
        The pixel size of the images, in Angstroms.
    pre_exposure : float, optional
        The pre-exposure before the first frame, in e-/A^2. Default is 0.0.
    dose_per_frame : float, optional
        The dose per frame, in e-/A^2. Default is 1.0.
    voltage : float, optional
        The acceleration voltage in kV. Affects damage correction for 100kV and 200kV.
        Default is 300.0.
    crit_exposure_bfactor : int | float, optional
        The B factor for dose weighting based on critical exposure. If -1,
        then use Grant and Grigorieff (2015) values. Default is -1.
    rfft : bool, optional
        Whether the input DFT is from a real FFT. Default is True.
    fftshift : bool, optional
        Whether the input DFT is fftshifted. Default is False.
    a : float, optional
        The a parameter for the critical exposure formula. Default is 0.245.
    b : float, optional
        The b parameter for the critical exposure formula. Default is -1.665.
    c : float, optional
        The c parameter for the critical exposure formula. Default is 2.81.
    device : torch.device | None, optional
        The device to use for the calculation. If None, infers device from movie_dft.
        Default is None.
    memory_efficient : bool, optional
        Whether to use memory-efficient chunked processing. Default is False.
    chunk_size : int, optional
        The number of frames to process in each chunk for memory-efficient mode.
        Default is 10.
    frame_bfactors, frame_log_scales : torch.Tensor, optional
        ``(n_frames,)`` per-frame B-factors (A^2) and log scales, to weight the
        frames with exp(B_f k^2 / 4 + C_f) instead of Grant and Grigorieff's model.
        Give both or neither. With them, `pre_exposure`, `dose_per_frame`,
        `voltage`, `crit_exposure_bfactor` and `a`, `b`, `c` are not used. Default
        is None (Grant and Grigorieff).

    Returns
    -------
    torch.Tensor
        The dose-weighted movie frames with the same shape as input.
    """
    if movie_dft.ndim != 3:
        raise ValueError(
            f"movie_dft must be 3D tensor with shape (n_frames, h, w),"
            f" got {movie_dft.shape}"
        )

    # Determine device
    if device is None:
        device = movie_dft.device

    # Move movie_dft to specified device if needed
    movie_dft = movie_dft.to(device)

    n_frames = movie_dft.shape[0]
    bfactors = _check_frame_bfactors(frame_bfactors, frame_log_scales)
    if bfactors is not None and bfactors[0].numel() != n_frames:
        raise ValueError(
            f"{bfactors[0].numel()} frame B-factors for a movie of {n_frames} frames"
        )
    Ne = _exposure_grid(
        image_shape=image_shape,
        pixel_size=pixel_size,
        crit_exposure_bfactor=crit_exposure_bfactor,
        rfft=rfft,
        fftshift=fftshift,
        a=a,
        b=b,
        c=c,
        device=device,
        frame_bfactors=bfactors is not None,
    )
    exposures, log_scales = _frame_exposures(
        0, n_frames, pre_exposure, dose_per_frame, voltage, bfactors, Ne
    )
    return _weight_movie(
        movie_dft,
        Ne,
        exposures,
        log_scales,
        chunk_size if memory_efficient else n_frames,
    )


def cumulative_dose_filter_3d(
    volume_shape: tuple[int, int, int] | tuple[int, int],
    pixel_size: float = 1,
    start_exposure: float = 0.0,
    end_exposure: float = 30.0,
    voltage: float = 300.0,
    crit_exposure_bfactor: int | float = -1,
    rfft: bool = True,
    fftshift: bool = False,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Dose weight a 3D volume using Grant and Grigorieff 2015.

    The filter is the mean of the exposure filter exp(-N / 2 Ne) over the
    exposures N from ``start_exposure`` to ``end_exposure``, in closed form:

        exp(-start / 2 Ne) * (1 - exp(-x)) / x,   x = (end - start) / (2 Ne),

    evaluated with ``expm1`` so that it stays accurate where Ne is large (it is
    1 at zero frequency). With ``start_exposure == end_exposure`` it is the
    filter at that single exposure, exp(-start / 2 Ne).

    Parameters
    ----------
    volume_shape : tuple[int, int, int]
        The shape of the filter to calculate (real space). Rfft is
        automatically calculated from this.
    pixel_size : float
        The pixel size of the volume, in Angstrom.
    start_exposure : float
        The start exposure for dose weighting, in e-/A^2. Default is 0.0.
    end_exposure : float
        The end exposure for dose weighting, in e-/A^2. Default is 30.0.
    voltage : float
        The acceleration voltage in kV. At 200 and 100 kV both exposures are
        divided by 0.8 and 0.64 before filtering, as in `dose_weight_2d`
        and RELION. Default is 300.0.
    crit_exposure_bfactor : int | float
        The B factor for dose weighting based on critical exposure. If '-1',
        then use Grant and Grigorieff (2015) values.
    rfft : bool
        If the FFT is a real FFT.
    fftshift : bool
        If the FFT is shifted.
    a: float
        The a parameter for the critical exposure formula. Default is 0.245.
    b: float
        The b parameter for the critical exposure formula. Default is -1.665.
    c: float
        The c parameter for the critical exposure formula. Default is 2.81.
    device : torch.device
        The device to use for the calculation.

    Returns
    -------
    torch.Tensor
        The dose weighting filter.

    Raises
    ------
    ValueError
        If ``end_exposure`` is smaller than ``start_exposure``.
    """
    if end_exposure < start_exposure:
        raise ValueError(
            f"end_exposure ({end_exposure}) must not be smaller than "
            f"start_exposure ({start_exposure})."
        )
    eps = 1e-10
    Ne = _critical_exposure_grid(
        image_shape=volume_shape,
        pixel_size=pixel_size,
        crit_exposure_bfactor=crit_exposure_bfactor,
        rfft=rfft,
        fftshift=fftshift,
        a=a,
        b=b,
        c=c,
        device=device,
    ).clamp(min=eps)

    divisor = _voltage_damage_divisor(voltage)
    start = start_exposure / divisor
    end = end_exposure / divisor

    # mean of exp(-N / 2 Ne) over N in [start, end]; (1 - e^-x) / x -> 1 as x -> 0
    x = (end - start) / (2 * Ne)
    safe_x = torch.where(x > 0, x, torch.ones_like(x))
    mean_decay = torch.where(x > 0, -torch.expm1(-safe_x) / safe_x, torch.ones_like(x))
    return torch.exp((-0.5 * start) / Ne) * mean_decay
