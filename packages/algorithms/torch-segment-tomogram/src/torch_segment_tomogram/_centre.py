"""Inference scheme of the membrane-complex networks (``ezm-2d-centre``).

These networks do not segment a feature: their output peaks at the centre of
each complex (flagellar motor, type IV pilus machine, type IV secretion
system), so that the peaks of the probability volume are particle positions.
The scheme is the one the networks were trained with:

1. the tomogram is contrast-stretched between its 0.5 and 99.5 percentiles
   (measured on a regular subset of its voxels) and clipped to [0, 1];
2. it is cut into Z slabs 5 nm thick whose centres are 3 nm apart; each slab
   is the mean of its slices, resampled in XY to the model's pixel spacing;
3. for every slab, the slab and its two neighbours on either side go in as
   five channels, in tiles of 640 pixels whose 64-pixel inner borders are
   discarded;
4. test-time augmentation over the first ``tta`` of the 8 combinations of
   ``rot90`` in XY and an X flip, as for the Ais networks;
5. the maps are resampled back in XY and interpolated linearly along Z between
   slab centres, so the output matches the input voxel for voxel.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
from itertools import batched, pairwise
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from torch_segment_tomogram._ais import tile_starts, tta_transform

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SLAB_THICKNESS = 50.0  # Å
SLAB_STEP = 30.0  # Å between slab centres
CHANNELS = 5  # the slab and two neighbours on either side
TILE_SIZE = 640
TILE_OVERLAP = 64  # discarded border of each tile, where tiles overlap
PERCENTILES = (0.5, 99.5)


def contrast_limits(tomogram: torch.Tensor) -> tuple[float, float]:
    """Values mapped to 0 and 1: two percentiles of a regular subset of voxels."""
    sample = tomogram[:: max(1, tomogram.shape[0] // 40), ::4, ::4]
    low, high = np.percentile(sample.float().cpu().numpy(), PERCENTILES)
    return float(low), float(high)


def slab(
    tomogram: torch.Tensor,
    z: float,
    zoom: float,
    limits: tuple[float, float],
    thickness: float,
) -> torch.Tensor:
    """Contrast-stretched mean of the slab at ``z``, resampled in XY by ``zoom``.

    ``z`` and ``thickness`` are in model pixels; float32 in [0, 1] on the CPU.
    """
    n = tomogram.shape[0]
    first = min(max(int(np.floor((z - thickness / 2) / zoom)), 0), n - 1)
    last = min(max(int(np.ceil((z + thickness / 2) / zoom)), first + 1), n)
    image = tomogram[first:last].float().mean(0).cpu()
    low, high = limits
    image = ((image - low) / max(high - low, 1e-6)).clamp(0, 1)
    size = [round(s * zoom) for s in image.shape]
    mode = "area" if zoom < 1 else "bilinear"
    return F.interpolate(image[None, None], size, mode=mode)[0, 0]


def _kept(start: int, length: int) -> tuple[int, int]:
    """Part of a tile at ``start`` that is kept: all but its inner borders."""
    low = 0 if start == 0 else TILE_OVERLAP
    high = TILE_SIZE if start + TILE_SIZE >= length else TILE_SIZE - TILE_OVERLAP
    return low, min(high, length - start)


def _augmented(
    model: Callable[[torch.Tensor], torch.Tensor], tiles: torch.Tensor, tta: int
) -> torch.Tensor:
    """Mean map of ``(n, c, h, w)`` tiles over the first ``tta`` augmentations."""
    total = torch.zeros((len(tiles), *tiles.shape[2:]), device=tiles.device)
    for k in range(tta):
        quarter_turns, flip = tta_transform(k)
        turned = torch.rot90(tiles, quarter_turns, (2, 3))
        if flip:
            turned = turned.flip(3)
        maps = model(turned).float()[:, 0]
        if flip:
            maps = maps.flip(2)
        total += torch.rot90(maps, -quarter_turns, (1, 2))
    return total / tta


def _tiles(
    tomogram: torch.Tensor, zoom: float, centres: np.ndarray, thickness: float
) -> Iterator[tuple[tuple[int, int, int], torch.Tensor]]:
    """Each tile of each slab with its neighbours, as ``((slab, y, x), tile)``."""
    limits = contrast_limits(tomogram)
    image = lru_cache(maxsize=CHANNELS)(
        lambda j: slab(tomogram, float(centres[j]), zoom, limits, thickness)
    )
    reach = CHANNELS // 2
    step = TILE_SIZE - 2 * TILE_OVERLAP
    for i in range(len(centres)):
        wanted = np.clip(np.arange(i - reach, i + reach + 1), 0, len(centres) - 1)
        stack = torch.stack([image(int(j)) for j in wanted])
        # tiles that reach past the image are filled with its median
        short = min(stack.shape[1:]) < TILE_SIZE
        median = float(stack[reach].median()) if short else 0.0
        for y in tile_starts(stack.shape[1], TILE_SIZE, step):
            for x in tile_starts(stack.shape[2], TILE_SIZE, step):
                patch = stack[:, y : y + TILE_SIZE, x : x + TILE_SIZE]
                pad = (0, TILE_SIZE - patch.shape[2], 0, TILE_SIZE - patch.shape[1])
                yield (i, y, x), F.pad(patch, pad, value=median)


def centre_maps(
    model: Callable[[torch.Tensor], torch.Tensor],
    tomogram: torch.Tensor,
    zoom: float,
    centres: np.ndarray,
    thickness: float,
    *,
    tta: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """The network's map of every slab, ``(n, h * zoom, w * zoom)`` float16."""
    size = [round(s * zoom) for s in tomogram.shape[1:]]
    maps = torch.zeros((len(centres), *size), dtype=torch.float16)
    # bfloat16 only where the device has it; other devices run in float32
    mixed_precision: torch.autocast | nullcontext[None] = nullcontext()
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        mixed_precision = torch.autocast("cuda", torch.bfloat16)
    for batch in batched(_tiles(tomogram, zoom, centres, thickness), batch_size):
        places, tiles = zip(*batch, strict=True)
        with mixed_precision:
            done = _augmented(model, torch.stack(tiles).to(device), tta).cpu()
        for (i, y, x), tile in zip(places, done, strict=True):
            (y0, y1), (x0, x1) = _kept(y, size[0]), _kept(x, size[1])
            maps[i, y + y0 : y + y1, x + x0 : x + x1] = tile[y0:y1, x0:x1].half()
    return maps


def predict_centres(
    model: Callable[[torch.Tensor], torch.Tensor],
    tomogram: torch.Tensor,
    pixel_spacing: float,
    model_pixel_spacing: float,
    *,
    tta: int = 2,
    batch_size: int = 1,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Run a membrane-complex network over a tomogram.

    Parameters
    ----------
    model: Callable[[torch.Tensor], torch.Tensor]
        ``ezm-2d-centre`` network, on ``device``.
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram, protein dark. It is not moved to ``device``.
    pixel_spacing: float
        Pixel spacing of the tomogram in Å.
    model_pixel_spacing: float
        Pixel spacing the network runs at in Å.
    tta: int
        Number of test-time augmentations (1-8).
    batch_size: int
        Tiles per network call.
    device: torch.device | None
        Device the network is on; by default the tomogram's.

    Returns
    -------
    probabilities: torch.Tensor
        ``(d, h, w)`` float32 values in [0, 1], on the tomogram's device, that
        peak at the centre of each complex.
    """
    depth, height, width = tomogram.shape
    zoom = pixel_spacing / model_pixel_spacing
    step = SLAB_STEP / model_pixel_spacing
    # slab centres in model pixels, the first and last 3 pixels inside the tomogram
    centres = np.arange(3.0, max(int(depth * zoom) - 3, 3.5), step)
    maps = centre_maps(
        model,
        tomogram,
        zoom,
        centres,
        SLAB_THICKNESS / model_pixel_spacing,
        tta=tta,
        batch_size=batch_size,
        device=tomogram.device if device is None else device,
    )
    mode = "area" if zoom > 1 else "bilinear"
    planes = torch.empty((len(maps), height, width), dtype=torch.float16)
    for start in range(0, len(maps), 16):
        part = maps[start : start + 16].float()[None]
        planes[start : start + 16] = F.interpolate(part, (height, width), mode=mode)[0]
    # linear interpolation along Z between slab centres, one pair of slabs at a time
    last = len(centres) - 1
    position = np.clip((np.arange(depth) * zoom - centres[0]) / step, 0, last)
    below = np.minimum(np.floor(position).astype(int), max(last - 1, 0))
    weight = torch.from_numpy((position - below).astype(np.float32))[:, None, None]
    result = torch.empty((depth, height, width), dtype=torch.float32)
    edges = [0, *(np.flatnonzero(np.diff(below)) + 1).tolist(), depth]
    for start, stop in pairwise(edges):
        low = planes[below[start]].float()
        high = planes[min(below[start] + 1, last)].float()
        blend = low + (high - low) * weight[start:stop]
        torch.clamp(blend, 0, 1, out=result[start:stop])
    return result.to(tomogram.device)
