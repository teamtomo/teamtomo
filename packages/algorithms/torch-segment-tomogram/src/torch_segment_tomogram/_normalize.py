"""easymode's ``global_mad`` input normalisation.

All current easymode models expect the tomogram to be normalised once, at its
native pixel spacing, by ``(x - mean) / (1.4826 * MAD)``, with both statistics
measured over the central XY region (a border of 20% of each side, at most 64
pixels, is excluded) of up to 32 evenly spaced Z slices.
"""

from __future__ import annotations

import torch

N_SLICES = 32
BORDER_FRACTION = 0.2
MAX_BORDER = 64
MAD_TO_SIGMA = 1.4826


def _median(x: torch.Tensor) -> torch.Tensor:
    """Median with numpy semantics (mean of the two middle values)."""
    x = x.flatten()
    n = x.numel()
    lo = torch.kthvalue(x, (n + 1) // 2).values
    if n % 2 == 1:
        return lo
    hi = torch.kthvalue(x, n // 2 + 1).values
    return (lo + hi) / 2


def global_mad_stats(tomogram: torch.Tensor) -> tuple[float, float]:
    """Centre and scale for easymode's ``global_mad`` normalisation.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram at its native pixel spacing.

    Returns
    -------
    center: float
        Mean of the sampled region.
    scale: float
        ``1.4826 * MAD`` of the sampled region, plus 1e-7.
    """
    d, h, w = tomogram.shape
    n = min(N_SLICES, d)
    z = torch.linspace(0, d - 1, n, dtype=torch.float64).long().to(tomogram.device)
    by = min(int(BORDER_FRACTION * h), MAX_BORDER)
    bx = min(int(BORDER_FRACTION * w), MAX_BORDER)
    # statistics on the CPU: kthvalue is not available on every accelerator
    region = tomogram[z][:, by : h - by, bx : w - bx].float().cpu()
    center = region.double().mean().item()
    median = _median(region)
    scale = MAD_TO_SIGMA * _median((region - median).abs()).item()
    return float(center), float(scale) + 1e-7


def normalize_global_mad(tomogram: torch.Tensor) -> torch.Tensor:
    """Apply easymode's ``global_mad`` normalisation, returning float32."""
    center, scale = global_mad_stats(tomogram)
    return (tomogram.float() - center) / scale
