"""Statistics that ignore missing values and a minority of outliers."""

from __future__ import annotations

import math

import torch

# scales a median absolute deviation to the standard deviation of a normal distribution
MAD_TO_STD = 1.4826
# residuals beyond this many standard deviations get no weight in a robust fit
OUTLIER_STDS = 4.0
MIN_FIT_POINTS = 8


def nanmedian(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Median without NaNs, averaging the middle two of an even number of values."""
    return torch.nanquantile(x, 0.5, dim=dim)


def rolling_median(x: torch.Tensor, window: int, min_values: int = 3) -> torch.Tensor:
    """Median of the `window` values around each value of a `(n, )` tensor.

    Windows are cut short at the ends, and those with fewer than `min_values` values
    that are not NaN give NaN.
    """
    half = window // 2
    padded = torch.nn.functional.pad(x, (half, half), value=math.nan)
    windows = padded.unfold(0, window, 1)
    enough = (~windows.isnan()).sum(dim=-1) >= min_values
    return torch.where(enough, nanmedian(windows), math.nan)


def fit_robust_line(
    x: torch.Tensor,
    y: torch.Tensor,
    max_slope: float = math.inf,
    n_iterations: int = 25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit `y = intercept + slope * x` with Tukey's biweight.

    Parameters
    ----------
    x: torch.Tensor
        `(..., n)` positions. Every leading index is a separate fit.
    y: torch.Tensor
        `(n, )` values. NaNs are ignored; with fewer than 8 other values the line is
        flat, at their median.
    max_slope: float
        Upper bound on the slope.
    n_iterations: int
        Number of reweighted least squares iterations.

    Returns
    -------
    intercept: torch.Tensor
        `(..., )` intercepts.
    slope: torch.Tensor
        `(..., )` slopes.
    scale: torch.Tensor
        `(..., )` robust standard deviations of the residuals.
    """
    valid = ~y.isnan()
    if valid.sum() < MIN_FIT_POINTS:
        intercept = nanmedian(y).expand(x.shape[:-1])
        return intercept, torch.zeros_like(intercept), torch.ones_like(intercept)

    x, y = x[..., valid], y[valid]
    weights = torch.ones_like(x)
    for _ in range(n_iterations):
        total = weights.sum(dim=-1)
        mean_x = (weights * x).sum(dim=-1) / total
        mean_y = (weights * y).sum(dim=-1) / total
        dx = x - mean_x[..., None]
        variance = (weights * dx**2).sum(dim=-1)
        covariance = (weights * dx * y).sum(dim=-1)
        slope = torch.where(variance > 0, covariance / variance, 0).clamp(max=max_slope)
        intercept = mean_y - slope * mean_x
        residuals = y - intercept[..., None] - slope[..., None] * x
        # around zero, not their median, so that at least half of the points keep a
        # weight; the constant is for points that lie on a line
        scale = MAD_TO_STD * nanmedian(residuals.abs()) + 1e-3
        scaled = residuals / (OUTLIER_STDS * scale[..., None])
        weights = torch.where(scaled.abs() < 1, (1 - scaled**2) ** 2, 0)
    return intercept, slope, scale
