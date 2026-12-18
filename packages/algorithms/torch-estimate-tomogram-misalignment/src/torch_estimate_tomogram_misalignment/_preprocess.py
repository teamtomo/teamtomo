"""Resampling and patch extraction, matching ``easymode score``.

easymode's misalignment scorer (``easymode/score/inference.py``,
https://github.com/mgflast/easymode) prepares a tomogram by:

1. resampling all three axes to 10 Å/px with ``scipy.ndimage.zoom(order=1)``
   (linear interpolation, corner samples aligned, output size
   ``round(n * spacing / 10)``) unless the spacing is already within 0.05 Å;
2. keeping the central 96 slices in Z (one layer of patches);
3. reflect-padding at the far end any axis shorter than 96;
4. tiling Y and X with 96 px patches overlapping by about 10% (stride 86),
   spread evenly so the first and last patches touch the edges;
5. normalising each patch to zero mean and unit (population) standard
   deviation.

These functions reimplement those steps in torch.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MODEL_PIXEL_SPACING = 10.0
SPACING_TOLERANCE = 0.05
PATCH_OVERLAP = 0.1


def resample_to_model_spacing(
    tomogram: torch.Tensor, pixel_spacing: float
) -> tuple[torch.Tensor, tuple[float, float, float]]:
    """Resample a tomogram to 10 Å/px as ``scipy.ndimage.zoom(order=1)`` does.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram.
    pixel_spacing: float
        Its pixel spacing in Å.

    Returns
    -------
    resampled: torch.Tensor
        ``(d', h', w')`` float32 tomogram at 10 Å/px.
    scale: tuple[float, float, float]
        For each axis, input voxel coordinate per output voxel coordinate
        (``index_in = scale * index_out``).
    """
    tomogram = tomogram.float()
    if abs(pixel_spacing - MODEL_PIXEL_SPACING) <= SPACING_TOLERANCE:
        return tomogram, (1.0, 1.0, 1.0)
    factor = pixel_spacing / MODEL_PIXEL_SPACING
    # scipy: output_shape = tuple(int(round(n * zoom)) for n in input.shape)
    shape = tuple(round(n * factor) for n in tomogram.shape)
    resampled = F.interpolate(
        tomogram[None, None], size=shape, mode="trilinear", align_corners=True
    )[0, 0]
    scale = tuple(
        (n_in - 1) / (n_out - 1) if n_out > 1 else 0.0
        for n_in, n_out in zip(tomogram.shape, shape, strict=True)
    )
    return resampled, scale  # type: ignore[return-value]


def patch_starts(n: int, patch_size: int, overlap: float = PATCH_OVERLAP) -> list[int]:
    """Start indices of patches tiling an axis of length ``n``, as easymode does.

    Parameters
    ----------
    n: int
        Axis length.
    patch_size: int
        Patch length.
    overlap: float
        Requested fractional overlap between neighbouring patches.

    Returns
    -------
    starts: list[int]
        ``[0]`` if the axis fits in one patch, else the fewest evenly spread
        starts with stride at most ``int(patch_size * (1 - overlap))`` that
        cover the axis, from 0 to ``n - patch_size``.
    """
    if n <= patch_size:
        return [0]
    stride = max(1, int(patch_size * (1 - overlap)))
    k = math.ceil((n - patch_size) / stride) + 1
    starts = torch.linspace(0, n - patch_size, k, dtype=torch.float64)
    return [int(s) for s in torch.round(starts)]  # round half to even, like numpy


def _mirror_index(index: torch.Tensor, n: int) -> torch.Tensor:
    """Fold indices into ``[0, n)`` by whole-sample mirroring (``np.pad`` 'reflect')."""
    if n == 1:
        return torch.zeros_like(index)
    period = 2 * (n - 1)
    index = torch.remainder(index, period)
    return torch.where(index < n, index, period - index)


def pad_to_min_size(volume: torch.Tensor, size: int) -> torch.Tensor:
    """Reflect-pad, at the far end, every axis shorter than ``size``."""
    for dim, n in enumerate(volume.shape):
        if n < size:
            index = _mirror_index(torch.arange(size, device=volume.device), n)
            volume = volume.index_select(dim, index)
    return volume


def central_slab(volume: torch.Tensor, thickness: int) -> tuple[torch.Tensor, int]:
    """The central ``thickness`` Z slices (all of them if fewer) and the first index."""
    z0 = max(0, (volume.shape[0] - thickness) // 2)
    return volume[z0 : z0 + thickness], z0


def central_crop(volume: torch.Tensor, size: int) -> torch.Tensor:
    """The central ``size`` voxels of every axis longer than ``size``."""
    for dim, n in enumerate(volume.shape):
        if n > size:
            volume = volume.narrow(dim, (n - size) // 2, size)
    return volume


def normalize_patches(patches: torch.Tensor) -> torch.Tensor:
    """Normalise each ``(..., d, h, w)`` patch to zero mean, unit population std."""
    dims = (-3, -2, -1)
    mean = patches.mean(dim=dims, keepdim=True)
    std = patches.std(dim=dims, keepdim=True, correction=0)
    return (patches - mean) / std.clamp(min=1e-6)
