"""U-Net inference: slab probabilities from XZ and YZ sections."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from torch_segment_tomogram_boundaries._weights import load_slab_unet

if TYPE_CHECKING:
    from pathlib import Path

    from torch_segment_tomogram_boundaries._unet import SlabUNet


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _robust_normalize(image: torch.Tensor) -> torch.Tensor:
    """Subtract the median and divide by the 5-95th percentile range."""
    p5, p95 = torch.quantile(image, 0.05), torch.quantile(image, 0.95)
    centred = image - torch.median(image)
    if p95 - p5 < 1e-5:
        return centred
    return centred / (p95 - p5)


@torch.no_grad()
def _predict_sections(
    model: SlabUNet, volume: torch.Tensor, batch_size: int
) -> torch.Tensor:
    """Probabilities for every (d, w) section ``volume[:, j, :]``, as (d, h, w)."""
    d, h, w = volume.shape
    out = torch.empty((d, h, w), dtype=torch.float32, device=volume.device)
    for start in range(0, h, batch_size):
        stop = min(start + batch_size, h)
        batch = torch.stack(
            [_robust_normalize(volume[:, j, :]) for j in range(start, stop)]
        ).unsqueeze(1)
        out[:, start:stop, :] = torch.sigmoid(model(batch)).squeeze(1).permute(1, 0, 2)
    return out


def _hann_blend(sections: torch.Tensor, slab_size: int) -> torch.Tensor:
    """Average each section with its neighbours along h, weighted by a Hann window.

    Neighbours beyond the volume get zero weight. This is what the original
    package's slab blending computes (it predicted every section once per slab;
    each section's prediction does not depend on the slab, so here it is
    predicted once).
    """
    if slab_size <= 1:
        return sections
    window = torch.hann_window(slab_size, periodic=False, device=sections.device)
    half = slab_size // 2
    h = sections.shape[1]
    total = torch.zeros_like(sections)
    norm = torch.zeros(h, dtype=sections.dtype, device=sections.device)
    for k in range(slab_size):
        offset = k - half
        lo, hi = max(0, -offset), min(h, h - offset)
        if lo >= hi or window[k] == 0:
            continue
        total[:, lo:hi, :] += window[k] * sections[:, lo + offset : hi + offset, :]
        norm[lo:hi] += window[k]
    return total / norm.view(1, -1, 1)


def _gaussian_blur_3d(volume: torch.Tensor, sigma: float) -> torch.Tensor:
    """3D Gaussian blur with zero padding, as the original package applied it."""
    size = 2 * math.ceil(3.5 * sigma) + 1
    x = torch.arange(size, dtype=volume.dtype, device=volume.device) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    kernel = g[:, None, None] * g[None, :, None] * g[None, None, :]
    kernel = (kernel / kernel.sum())[None, None]
    return F.conv3d(volume[None, None], kernel, padding="same")[0, 0]


@torch.no_grad()
def predict_slab_probabilities(
    tomogram: torch.Tensor,
    *,
    slab_size: int = 15,
    batch_size: int = 16,
    smoothing_sigma: float | None = None,
    checkpoint: str | Path | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Probability that each voxel lies in the sample slab, from the released U-Net.

    The tomogram is resampled to the network's training shape (256, 512, 512),
    every XZ and every YZ section is segmented, each section's probabilities are
    averaged with its neighbours' (Hann window of ``slab_size`` sections), the two
    directions are averaged and the result is resampled back.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram.
    slab_size: int
        Sections averaged per output section; 1 disables the averaging.
    batch_size: int
        Sections per network call.
    smoothing_sigma: float | None
        Standard deviation (voxels of the resampled volume) of an optional 3D
        Gaussian blur of the probabilities.
    checkpoint: str | Path | None
        Lightning checkpoint to load. ``None`` uses the released one.
    device: str | torch.device | None
        Device to run on. ``None`` uses CUDA if available, otherwise the CPU.

    Returns
    -------
    probabilities: torch.Tensor
        ``(d, h, w)`` float32 probabilities on the tomogram's device.
    """
    if tomogram.ndim != 3:
        raise ValueError(
            f"expected a (d, h, w) tomogram, got shape {tuple(tomogram.shape)}"
        )
    if slab_size < 1 or slab_size % 2 == 0:
        raise ValueError(f"slab_size must be a positive odd number, got {slab_size}")
    run_on = _default_device() if device is None else torch.device(device)
    model, target_shape = load_slab_unet(checkpoint)
    model = model.to(run_on)

    volume = F.interpolate(
        tomogram.to(run_on, torch.float32)[None, None],
        size=target_shape,
        mode="trilinear",
        align_corners=False,
    )[0, 0]
    xz = _hann_blend(_predict_sections(model, volume, batch_size), slab_size)
    yz_view = volume.permute(0, 2, 1)
    yz = _hann_blend(_predict_sections(model, yz_view, batch_size), slab_size)
    probabilities = (xz + yz.permute(0, 2, 1)) / 2.0
    del xz, yz, volume

    if smoothing_sigma and smoothing_sigma > 0:
        probabilities = _gaussian_blur_3d(probabilities, smoothing_sigma)
    probabilities = F.interpolate(
        probabilities[None, None], size=tuple(tomogram.shape), mode="area"
    )[0, 0]
    return probabilities.to(tomogram.device)


def predict_slab_mask(
    tomogram: torch.Tensor,
    *,
    threshold: float = 0.5,
    slab_size: int = 15,
    batch_size: int = 16,
    smoothing_sigma: float | None = None,
    checkpoint: str | Path | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Boolean slab mask: :func:`predict_slab_probabilities` above ``threshold``.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram.
    threshold: float
        Probability above which a voxel is in the slab.
    slab_size: int
        Sections averaged per output section; 1 disables the averaging.
    batch_size: int
        Sections per network call.
    smoothing_sigma: float | None
        Optional Gaussian blur of the probabilities, see
        :func:`predict_slab_probabilities`.
    checkpoint: str | Path | None
        Lightning checkpoint to load. ``None`` uses the released one.
    device: str | torch.device | None
        Device to run on. ``None`` uses CUDA if available, otherwise the CPU.

    Returns
    -------
    mask: torch.Tensor
        ``(d, h, w)`` boolean mask on the tomogram's device.
    """
    probabilities = predict_slab_probabilities(
        tomogram,
        slab_size=slab_size,
        batch_size=batch_size,
        smoothing_sigma=smoothing_sigma,
        checkpoint=checkpoint,
        device=device,
    )
    return probabilities > threshold
