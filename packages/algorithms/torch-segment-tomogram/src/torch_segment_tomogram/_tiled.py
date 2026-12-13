"""easymode's 3D tiled inference scheme for its sv3 (``.h5``) networks.

Reimplements, in torch, the behaviour of ``easymode segment`` for 3D models
(https://github.com/mgflast/easymode) so that outputs match it:

1. ``global_mad`` normalisation at native sampling;
2. resampling of **all three axes** to the model's pixel spacing (cubic spline
   with anti-aliasing) unless every axis is within 5%;
3. reflect-padding of each axis to a multiple of 32 with at least 16 pixels on
   each side;
4. test-time augmentation over the first ``tta`` of 16 transformations
   (quarter turns in XY, a Y flip and a 180 degree turn in ZY);
5. per augmentation, tiles of ``(160, 256, 256)`` (capped at the volume size)
   with a discarded border of ``overlap`` (capped at a third of the tile),
   zero-filled beyond the volume, cores placed without blending;
6. unpadding, linear resampling back to the input size, and averaging.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from torch_segment_tomogram._normalize import normalize_global_mad
from torch_segment_tomogram._resize import reflect_pad, resize

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


DEFAULT_TILE_SIZE = (160, 256, 256)
# 160x256x256 peaks at ~15 GiB on MPS, close to a 24 GB Mac's Metal working set
MPS_DEFAULT_TILE_SIZE = (96, 192, 192)
DEFAULT_TILE_OVERLAP = 32
# quarter turns in XY, flip Y, 180 degree turn in ZY; for TTA index 0..15
_K_XY = [0, 2, 2, 0, 1, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 3]
_FLIP_Y = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
_TURN_ZY = [0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1]
MAX_TTA = len(_K_XY)


def forward_tta(x: torch.Tensor, k: int) -> torch.Tensor:
    """Apply easymode TTA transformation ``k`` to a ``(d, h, w)`` volume."""
    if not 0 <= k < MAX_TTA:
        raise ValueError(f"easymode test-time augmentation supports 1-{MAX_TTA} passes")
    x = torch.rot90(x, _K_XY[k], dims=(1, 2))
    if _FLIP_Y[k]:
        x = x.flip(1)
    if _TURN_ZY[k]:
        x = x.flip(0, 1)
    return x


def inverse_tta(x: torch.Tensor, k: int) -> torch.Tensor:
    """Undo :func:`forward_tta`."""
    if _TURN_ZY[k]:
        x = x.flip(0, 1)
    if _FLIP_Y[k]:
        x = x.flip(1)
    return torch.rot90(x, -_K_XY[k], dims=(1, 2))


def pad_amounts(n: int, min_pad: int = 16, multiple: int = 32) -> tuple[int, int]:
    """Padding to a multiple of ``multiple`` with at least ``min_pad`` per side."""
    total = max(2 * min_pad, -(-(n + 2 * min_pad) // multiple) * multiple - n)
    return total // 2, total - total // 2


def infer_tiled(
    model: Callable[[torch.Tensor], torch.Tensor],
    volume: torch.Tensor,
    tile: Sequence[int],
    overlap: Sequence[int],
    batch_size: int = 1,
) -> torch.Tensor:
    """Tile a ``(d, h, w)`` volume, predict, and place each tile's core.

    ``model`` maps ``(N, 1, *tile)`` to the same shape. Tiles are zero-filled
    where they extend past the volume.
    """
    shape = volume.shape
    core = [t - 2 * o for t, o in zip(tile, overlap, strict=True)]
    n_boxes = [max(1, -(-n // c)) for n, c in zip(shape, core, strict=True)]
    positions = [
        (zi * core[0], yi * core[1], xi * core[2])
        for zi in range(n_boxes[0])
        for yi in range(n_boxes[1])
        for xi in range(n_boxes[2])
    ]
    out = torch.zeros_like(volume)
    for i in range(0, len(positions), batch_size):
        batch = positions[i : i + batch_size]
        tiles = []
        for pos in batch:
            t = volume.new_zeros(tuple(tile))
            src, dst = [], []
            for p, o, n, size in zip(pos, overlap, shape, tile, strict=True):
                start = p - o
                a, b = max(0, start), min(n, start + size)
                src.append(slice(a, b))
                dst.append(slice(a - start, b - start))
            t[tuple(dst)] = volume[tuple(src)]
            tiles.append(t)
        predictions = model(torch.stack(tiles)[:, None])[:, 0]
        for pos, pred in zip(batch, predictions, strict=True):
            src, dst = [], []
            for p, o, c, n in zip(pos, overlap, core, shape, strict=True):
                end = min(p + c, n)
                src.append(slice(o, o + end - p))
                dst.append(slice(p, end))
            out[tuple(dst)] = pred[tuple(src)]
    return out


def predict_tiled(
    model: Callable[[torch.Tensor], torch.Tensor],
    tomogram: torch.Tensor,
    pixel_spacing: float,
    model_pixel_spacing: float,
    tta: int = 2,
    tile_size: Sequence[int] = DEFAULT_TILE_SIZE,
    tile_overlap: int = DEFAULT_TILE_OVERLAP,
    batch_size: int = 1,
) -> torch.Tensor:
    """Run an easymode sv3 network over a tomogram the way easymode does.

    Parameters
    ----------
    model: Callable[[torch.Tensor], torch.Tensor]
        3D network mapping ``(N, 1, d, h, w)`` to probabilities, on the target
        device.
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram, on the target device.
    pixel_spacing: float
        Isotropic pixel spacing of the tomogram in Å.
    model_pixel_spacing: float
        Isotropic pixel spacing the network runs at in Å.
    tta: int
        Number of test-time augmentations (1-16).
    tile_size: Sequence[int]
        ``(d, h, w)`` tile size.
    tile_overlap: int
        Discarded border of each tile (capped at a third of the tile).
    batch_size: int
        Tiles per network call.

    Returns
    -------
    probabilities: torch.Tensor
        ``(d, h, w)`` float32 probabilities in [0, 1].
    """
    shape = tuple(tomogram.shape)
    volume = normalize_global_mad(tomogram)
    scale = pixel_spacing / model_pixel_spacing
    rescaled = abs(scale - 1.0) > 0.05
    if rescaled:
        new_shape = [round(scale * n) for n in shape]
        volume = resize(volume, new_shape, order=3, anti_aliasing=True)
    pads = [pad_amounts(n) for n in volume.shape]
    volume = reflect_pad(volume, pads)
    tile = [min(t, n) for t, n in zip(tile_size, volume.shape, strict=True)]
    overlap = [
        0 if t == n else min(tile_overlap, t // 3)
        for t, n in zip(tile, volume.shape, strict=True)
    ]
    unpad = tuple(slice(a, n - b) for (a, b), n in zip(pads, volume.shape, strict=True))

    result = torch.zeros(shape, device=volume.device)
    for k in range(tta):
        si = infer_tiled(model, forward_tta(volume, k), tile, overlap, batch_size)
        si = inverse_tta(si, k)[unpad]
        if rescaled:
            si = resize(si, shape, order=1)
        result += si
    return result / tta
