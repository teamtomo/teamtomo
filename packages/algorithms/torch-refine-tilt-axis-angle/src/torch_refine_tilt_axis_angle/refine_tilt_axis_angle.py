"""Refine an initial tilt axis angle."""

import torch
from torch_cryo_image_models import preprocess_tilt_series_images


def refine_tilt_axis_angle(
    tilt_series: torch.Tensor,
    tilt_axis_angle: float = 90.0,
    coarse_angle_step: float = 0.5,
    min_fraction_of_nyquist: float = 0.08,
    max_fraction_of_nyquist: float = 0.95,
    refine: bool = True,
    refine_range: float = 3.0,
    refine_angle_step: float = 0.1,
    preprocess: bool = True,
    high: float = 0.5,
) -> float:
    """Find the tilt-axis angle of a tilt series from its common line.

    All images of a translationally-aligned tilt series share Fourier
    information along a common line through the origin, perpendicular to
    the tilt axis. The coherence of the images' Fourier transforms (power
    of their coherent sum, normalized by the sum of their individual
    powers) makes this line stand out as a ridge, so the tilt-axis angle
    can be recovered by finding the ridge's orientation via a two-stage
    (coarse, then fine) angular grid search, evaluated as batched tensor
    operations across all candidate angles at once.

    Rectangular images are handled natively, via a normalized frequency
    shared by both axes and converted to per-axis pixel indices only at
    lookup time.

    `preprocess` can be turned off if the caller has already preprocessed
    `tilt_series` themselves (e.g. once, for reuse across multiple calls).
    A Hann-window taper (suppressing the FFT edge artifact from
    non-periodic boundaries) is always applied and is not configurable: a
    full-width Hann window gives noticeably better angular precision for
    this common-line technique than an edge-only taper.

    Parameters
    ----------
    tilt_series : torch.Tensor
        Tensor containing the tilt series images with shape
        `(n_tilts, h, w)`. Should already be translationally aligned. A
        pixel size of 10A is recommended.
    tilt_axis_angle : float, default=90.0
        Initial guess for the tilt axis angle in degrees. The search range
        is `[tilt_axis_angle - 90, tilt_axis_angle + 90]`. The default of
        90.0 searches the full `[0, 180]` range.
    coarse_angle_step : float, default=0.5
        Step size for the coarse grid search (degrees).
    min_fraction_of_nyquist : float, default=0.08
        Minimum frequency radius searched, as a fraction of Nyquist.
    max_fraction_of_nyquist : float, default=0.95
        Maximum frequency radius searched, as a fraction of Nyquist.
    refine : bool, default=True
        Whether to run a finer search around the coarse optimum.
    refine_range : float, default=3.0
        Range around the coarse optimum searched during refinement
        (degrees).
    refine_angle_step : float, default=0.1
        Step size for the fine grid search (degrees).
    preprocess : bool, default=True
        If True, preprocess `tilt_series` via
        `torch_cryo_image_models.preprocess_tilt_series_images` (background plane
        subtraction, a bandpass filter with `low` and `falloff` fixed at
        0.025 cycles/pixel and `high` below, and central-crop normalization)
        before the common-line search.
        This is also what removes each image's DC/background offset before
        windowing; if False, `tilt_series` is used as-is (the caller is
        expected to have handled that themselves).
    high : float, default=0.5
        Low-pass cutoff frequency for `preprocess`, in cycles/pixel
        (0-0.5, 0.5 = Nyquist). Only used if `preprocess` is True. Default matches
        `torch_tiltxcorr`'s own default (no low-pass, i.e. Nyquist).

    Returns
    -------
    float
        The tilt axis angle in degrees. The coarse search covers
        `[tilt_axis_angle - 90, tilt_axis_angle + 90)`; refinement can move
        the result up to `refine_range` beyond those bounds.
    """
    if preprocess:
        tilt_series = preprocess_tilt_series_images(
            tilt_series, low=0.025, high=high, falloff=0.025
        )

    _, h, w = tilt_series.shape
    device = tilt_series.device

    # Hann taper: suppresses the FFT edge artifact from non-periodic boundaries.
    mask = torch.outer(
        torch.hann_window(h, periodic=False, device=device),
        torch.hann_window(w, periodic=False, device=device),
    )
    windowed = tilt_series * mask

    # coherence across the stack: power of the coherent complex rfft sum,
    # normalized by the sum of per-image powers
    spectra = torch.fft.rfft2(windowed)
    coherence = spectra.sum(dim=0).abs() ** 2 / (
        (spectra.abs() ** 2).sum(dim=0) + 1e-12
    )

    # Shared normalized-frequency sample points, converted to per-axis pixel
    # indices only at lookup time. Sampled at the longer dimension's density.
    n_samples = max(h, w) // 2
    rhos = torch.linspace(
        min_fraction_of_nyquist * 0.5,
        max_fraction_of_nyquist * 0.5,
        n_samples,
        device=device,
    )

    # the tilt axis is perpendicular to the direction of the common line
    common_line_angle = tilt_axis_angle - 90.0

    # coarse grid search within +/-90 deg of the initial guess
    coarse_angles = torch.arange(
        common_line_angle - 90.0,
        common_line_angle + 90.0,
        coarse_angle_step,
        device=device,
    )
    image_shape = (h, w)
    score = _common_line_score(coarse_angles, rhos, coherence, image_shape)
    best_angle = float(coarse_angles[torch.argmax(score)])

    if refine:
        # fine grid search around the coarse optimum
        fine_angles = torch.arange(
            best_angle - refine_range,
            best_angle + refine_range + refine_angle_step,
            refine_angle_step,
            device=device,
        )
        score = _common_line_score(fine_angles, rhos, coherence, image_shape)
        best_angle = float(fine_angles[torch.argmax(score)])

    return best_angle + 90.0


def _common_line_score(
    angles_deg: torch.Tensor,
    rhos: torch.Tensor,
    spectrum: torch.Tensor,
    image_shape: tuple[int, int],
) -> torch.Tensor:
    """Total spectrum value along the line through the origin at each angle.

    Samples the spectrum with bilinear interpolation. Looks up only the
    stored (non-negative-frequency) half of the rfft spectrum: for
    directions with `cos(theta) < 0`, the conjugate-symmetric point
    `F(-fy, -fx) = conj(F(fy, fx))` is looked up instead, which has the
    same magnitude.

    Parameters
    ----------
    angles_deg : torch.Tensor
        `(angle, )` candidate line angles in degrees.
    rhos : torch.Tensor
        `(rho, )` normalized frequency radii shared by both axes.
    spectrum : torch.Tensor
        `(h, w // 2 + 1)` real-valued spectrum (e.g. coherence),
        non-fftshifted rfft2 layout.
    image_shape : tuple[int, int]
        `(h, w)` shape of the original (pre-rfft) images.

    Returns
    -------
    score : torch.Tensor
        `(angle, )` total spectrum value along the line at each candidate
        angle.
    """
    h, w = image_shape
    rad = torch.deg2rad(angles_deg)
    cos, sin = torch.cos(rad), torch.sin(rad)
    fy = sin[:, None] * rhos[None, :]  # (angle, rho)
    fx = cos[:, None] * rhos[None, :]  # (angle, rho)
    flip = (cos < 0)[:, None]
    fy, fx = torch.where(flip, -fy, fy), torch.where(flip, -fx, fx)

    # bilinear interpolation; rows wrap (fftfreq layout), cols are rfft half
    y, x = fy * h, fx * w
    y0, x0 = torch.floor(y), torch.floor(x)
    wy, wx = y - y0, x - x0
    y0, x0 = y0.long(), x0.long()
    y1 = (y0 + 1) % h
    y0 = y0 % h
    n_cols = spectrum.shape[-1]
    x1 = x0 + 1
    valid0 = (x0 >= 0) & (x0 < n_cols)
    valid1 = (x1 >= 0) & (x1 < n_cols)
    x0c, x1c = x0.clamp(0, n_cols - 1), x1.clamp(0, n_cols - 1)
    values = (
        (1 - wy) * (1 - wx) * spectrum[y0, x0c] * valid0
        + (1 - wy) * wx * spectrum[y0, x1c] * valid1
        + wy * (1 - wx) * spectrum[y1, x0c] * valid0
        + wy * wx * spectrum[y1, x1c] * valid1
    )
    return values.sum(dim=-1)
