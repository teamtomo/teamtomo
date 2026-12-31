"""Ais inference scheme for easymode's sv2 (``.scnm``) networks.

easymode runs its sv2 models through ``ais segment``
(https://github.com/bionanopatterning/Ais). This module reimplements that
scheme in torch so that outputs match Ais:

1. ``global_mad`` normalisation at native sampling (an ``int8`` tomogram is
   first reinterpreted as ``uint8``, as Ais does for these models);
2. linear resize (with anti-aliasing) of XY to the model's pixel spacing. Ais
   never resamples Z; ``z_spacing`` adds that, which Ais does not have;
3. reflect-padding of Y and X to a multiple of 32, plus 64;
4. test-time augmentation over the first ``tta`` of the 8 combinations of
   ``rot90`` in XY (0-3 quarter turns) and an X flip;
5. per augmentation, either

   - *slab* inference (``ezm-3d``): Z slabs of ``depth`` slices at a stride of
     ``min(depth // 2, z_jitter)``, each contributing only its central
     ``stride`` slices (Z reflected past the ends), and XY tiles whose
     ``overlap``-wide borders are discarded, averaged by coverage; or
   - *2.5D* inference (``ezm-2d``): for every slice ``j``, slices
     ``j - depth // 2 ... j + depth // 2 - 1`` (clamped) go in as channels and
     the whole padded plane is predicted at once;

6. averaging, clipping to [0, 1], and linear resampling (corners aligned) back
   to the original XY size (and Z, if it was resampled).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from torch_segment_tomogram._normalize import normalize_global_mad
from torch_segment_tomogram._resize import (
    mirror_index,
    reflect_pad,
    resize,
    zoom_aligned_linear,
)

if TYPE_CHECKING:
    from collections.abc import Callable


DEFAULT_TILE_SIZE = 512
DEFAULT_TILE_OVERLAP = 64
MAX_TTA = 8


def tta_transform(k: int) -> tuple[int, bool]:
    """Quarter turns in XY and whether to flip X for Ais TTA index ``k``."""
    if not 0 <= k < MAX_TTA:
        raise ValueError(f"Ais test-time augmentation supports 1-{MAX_TTA} passes")
    return k % 4, k >= 4


def pad_xy(n: int) -> tuple[int, int]:
    """Ais XY padding: up to a multiple of 32, plus 64, split before/after."""
    total = (32 - n % 32) % 32 + 64
    return total // 2, total - total // 2


def tile_starts(n: int, tile: int, stride: int) -> list[int]:
    """Start offsets covering ``[0, n)`` with ``tile``-wide windows.

    Windows step by ``stride``; the last one is placed flush with the end.
    """
    if n <= tile:
        return [0]
    starts = list(range(0, n - tile + 1, stride))
    if starts[-1] != n - tile:
        starts.append(n - tile)
    return starts


def slab_stride(depth: int, z_jitter: int) -> int:
    """Z step between slabs: ``depth // 2``, at most the trained jitter range."""
    stride = depth // 2
    half_jitter = z_jitter // 2
    if half_jitter > 0:
        stride = min(stride, 2 * half_jitter)
    return max(1, min(stride, depth))


def _run_batched(
    model: Callable[[torch.Tensor], torch.Tensor],
    inputs: list[torch.Tensor],
    batch_size: int,
) -> list[torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for i in range(0, len(inputs), batch_size):
        outputs += list(model(torch.stack(inputs[i : i + batch_size])))
    return outputs


def infer_slab(
    model: Callable[[torch.Tensor], torch.Tensor],
    volume: torch.Tensor,
    depth: int,
    stride: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    tile_overlap: int = DEFAULT_TILE_OVERLAP,
    batch_size: int = 1,
) -> torch.Tensor:
    """Slab inference over a padded ``(d, h, w)`` volume with a 3D slab model.

    ``model`` maps ``(N, 1, tile, tile, depth)`` (Y, X, Z order) to the same
    shape. Returns ``(d, h, w)`` probabilities.
    """
    nz, ny, nx = volume.shape
    lead = (depth - stride) // 2
    tile = max(32, tile_size // 32 * 32)  # the encoder pools XY 16x
    margin = min(int(tile_overlap), tile // 3)
    context = max(64, margin)
    step = tile - 2 * margin

    def pad_for_tiles(n: int) -> tuple[int, int]:
        padded = max(tile, n + 2 * context)
        padded += (step - (padded - tile) % step) % step
        return context, padded - n - context

    (ply, phy), (plx, phx) = pad_for_tiles(ny), pad_for_tiles(nx)
    ys = tile_starts(ny + ply + phy, tile, step)
    xs = tile_starts(nx + plx + phx, tile, step)

    mask = torch.ones((tile, tile), device=volume.device)
    if margin > 0:
        mask[:margin], mask[-margin:], mask[:, :margin], mask[:, -margin:] = 0, 0, 0, 0

    # where each tile lands in the unpadded plane: (tile slice, plane slice) per axis
    def placement(start: int, pad: int, n: int) -> tuple[slice, slice] | None:
        o = start - pad
        a, b = max(0, o), min(n, o + tile)
        return (slice(a - o, b - o), slice(a, b)) if a < b else None

    tiles = []
    count = torch.zeros((ny, nx), device=volume.device)
    for y0 in ys:
        for x0 in xs:
            py, px = placement(y0, ply, ny), placement(x0, plx, nx)
            if py is None or px is None:
                continue
            tiles.append((y0, x0, py, px))
            count[py[1], px[1]] += mask[py[0], px[0]]

    acc = torch.zeros_like(volume)
    for z0 in range(-lead, nz - lead, stride):
        z_index = mirror_index(torch.arange(z0, z0 + depth, device=volume.device), nz)
        slab = reflect_pad(volume[z_index], [(ply, phy), (plx, phx)])
        a0, a1 = max(z0 + lead, 0), min(z0 + lead + stride, nz)
        inputs = [
            slab[:, y0 : y0 + tile, x0 : x0 + tile].permute(1, 2, 0).unsqueeze(0)
            for y0, x0, _, _ in tiles
        ]
        outputs = _run_batched(model, inputs, batch_size)
        for (_, _, py, px), out in zip(tiles, outputs, strict=True):
            out = out[0].permute(2, 0, 1)[a0 - z0 : a1 - z0]  # (z, y, x)
            acc[a0:a1, py[1], px[1]] += mask[py[0], px[0]] * out[:, py[0], px[0]]
    return torch.where(count > 0, acc / count.clamp(min=1e-12), 0.0)


def infer_2p5d(
    model: Callable[[torch.Tensor], torch.Tensor],
    volume: torch.Tensor,
    depth: int,
    batch_size: int = 1,
) -> torch.Tensor:
    """2.5D inference: each slice predicted from ``depth`` neighbouring slices.

    ``model`` maps ``(N, depth, h, w)`` to ``(N, 1, h, w)``. Returns
    ``(d, h, w)`` probabilities.
    """
    nz = volume.shape[0]
    half = depth // 2
    out = torch.empty_like(volume)
    for start in range(0, nz, batch_size):
        js = range(start, min(start + batch_size, nz))
        inputs = torch.stack(
            [
                volume[torch.arange(j - half, j - half + depth).clamp(0, nz - 1)]
                for j in js
            ]
        )
        out[start : start + len(js)] = model(inputs)[:, 0]
    return out


def _resize_z(volume: torch.Tensor, n_slices: int) -> torch.Tensor:
    """Linear resize (with anti-aliasing) of the first axis to ``n_slices``."""
    return resize(volume, (n_slices, *volume.shape[1:]), order=1, anti_aliasing=True)


def predict_ais(
    model: Callable[[torch.Tensor], torch.Tensor],
    tomogram: torch.Tensor,
    pixel_spacing: float,
    model_pixel_spacing: float,
    slab: bool,
    depth: int = 16,
    z_jitter: int = 8,
    tta: int = 2,
    tile_size: int = DEFAULT_TILE_SIZE,
    tile_overlap: int = DEFAULT_TILE_OVERLAP,
    batch_size: int = 1,
    z_spacing: float | None = None,
) -> torch.Tensor:
    """Run an easymode sv2 network over a tomogram the way Ais does.

    Parameters
    ----------
    model: Callable[[torch.Tensor], torch.Tensor]
        ``ezm-3d`` (``slab=True``) or ``ezm-2d`` network, on the target device.
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram, on the target device.
    pixel_spacing: float
        Pixel spacing of the tomogram in Å.
    model_pixel_spacing: float
        Pixel spacing the network runs at in Å.
    slab: bool
        Slab (3D) inference if True, else 2.5D.
    depth: int
        Number of Z slices the network sees.
    z_jitter: int
        Z jitter used in training; limits the slab stride.
    tta: int
        Number of test-time augmentations (1-8).
    tile_size: int
        XY tile size for slab inference.
    tile_overlap: int
        Discarded border of each XY tile for slab inference.
    batch_size: int
        Tiles (slab) or slices (2.5D) per network call.
    z_spacing: float | None
        Resample Z to this spacing in Å, and back, if its slices are further apart.
        ``None`` keeps Z, as Ais does.

    Returns
    -------
    probabilities: torch.Tensor
        ``(d, h, w)`` float32 probabilities in [0, 1].
    """
    if tomogram.dtype == torch.int8:
        tomogram = tomogram.view(torch.uint8)
    d, h, w = tomogram.shape
    volume = normalize_global_mad(tomogram)
    factor = pixel_spacing / model_pixel_spacing
    if abs(1.0 - factor) >= 0.05:
        volume = resize(
            volume, (round(h * factor), round(w * factor)), order=1, anti_aliasing=True
        )
    n_slices = d
    if z_spacing is not None and pixel_spacing / z_spacing >= 1.05:
        n_slices = round(d * pixel_spacing / z_spacing)
        volume = _resize_z(volume, n_slices)
    (pt, pb), (pl, pr) = pad_xy(volume.shape[1]), pad_xy(volume.shape[2])
    volume = reflect_pad(volume, [(pt, pb), (pl, pr)])
    ny, nx = volume.shape[1:]

    stride = slab_stride(depth, z_jitter)

    result = torch.zeros((n_slices, ny - pt - pb, nx - pl - pr), device=volume.device)
    for k in range(tta):
        quarter_turns, flip = tta_transform(k)
        vi = torch.rot90(volume, quarter_turns, dims=(1, 2))
        if flip:
            vi = vi.flip(2)
        if slab:
            si = infer_slab(
                model, vi, depth, stride, tile_size, tile_overlap, batch_size
            )
        else:
            si = infer_2p5d(model, vi, depth, batch_size)
        if flip:
            si = si.flip(2)
        si = torch.rot90(si, -quarter_turns, dims=(1, 2))
        result += si[:, pt : ny - pb, pl : nx - pr]
    result = _resize_z((result / tta).clamp(0.0, 1.0), d)
    return zoom_aligned_linear(result, (h, w))
