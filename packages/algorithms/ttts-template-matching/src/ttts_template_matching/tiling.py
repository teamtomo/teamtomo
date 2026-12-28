"""Dividing the searched volume in tiles, to skip where there is no sample.

A correlation by FFT is periodic: a tile must be transformed with a margin of the
template's side around the positions that it answers for. Small tiles follow the sample
closely but spend more on margins, so the division with the least work is chosen. Tiles
lie on a grid in y and x. In z each starts at the sample, which is often a tilted sheet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import torch


@dataclass(frozen=True)
class Tiling:
    """Boxes of one size that together hold every position to search.

    Attributes
    ----------
    corners : list[tuple[int, int, int]]
        First voxel of each box.
    size : tuple[int, int, int]
        Voxels of a box, without margin.
    fft_size : tuple[int, int, int]
        Voxels that are transformed, margin included.
    """

    corners: list[tuple[int, int, int]]
    size: tuple[int, int, int]
    fft_size: tuple[int, int, int]


def tile_mask(
    mask: torch.Tensor,
    margin: int,
    max_voxels: int = 2**25,
    max_divisions: int = 12,
) -> Tiling:
    """Cover the true voxels of a mask with the boxes that are cheapest to search.

    Parameters
    ----------
    mask : torch.Tensor
        `(d, h, w)` boolean, true where to search.
    margin : int
        Side of the template in voxels.
    max_voxels : int
        Largest box to transform, which sets the memory needed. It is only exceeded if
        `max_divisions` leaves no smaller one.
    max_divisions : int
        Most boxes to try along each axis.

    Returns
    -------
    Tiling
        The boxes. Only those with a true voxel are listed.
    """
    if not mask.any():
        raise ValueError("the mask has no true voxel: there is nothing to search")
    depth, columns = len(mask), mask.any(dim=0).cpu()
    mask = mask.cpu().byte()
    first = torch.where(columns, mask.argmax(dim=0), depth)
    last = torch.where(columns, depth - 1 - mask.flip(0).argmax(dim=0), -1)
    rows, cols = columns.nonzero().unbind(dim=1)
    y0, x0 = int(rows.min()), int(cols.min())
    height, width = int(rows.max()) + 1 - y0, int(cols.max()) + 1 - x0

    best, least = None, (math.inf, math.inf)
    for size_y, size_x in product(
        _sizes(height, margin, max_divisions), _sizes(width, margin, max_divisions)
    ):
        spans = []
        for y in range(y0, y0 + height, size_y):
            for x in range(x0, x0 + width, size_x):
                part = slice(y, y + size_y), slice(x, x + size_x)
                low, high = int(first[part].min()), int(last[part].max())
                if high >= 0:
                    spans.append((low, high + 1, y, x))
        tallest = max(high - low for low, high, _, _ in spans)
        for size_z in _sizes(tallest, margin, max_divisions):
            size = (size_z, size_y, size_x)
            corners = [
                (z, y, x) for low, high, y, x in spans for z in range(low, high, size_z)
            ]
            voxels = math.prod(s + margin for s in size)
            excess = max(0, voxels - max_voxels)
            work = (excess, len(corners) * voxels * math.log2(voxels))
            if work < least:
                least = work
                fft_size = (size_z + margin, size_y + margin, size_x + margin)
                best = Tiling(corners, size, fft_size)
    assert best is not None
    return best


def _sizes(extent: int, margin: int, max_divisions: int) -> list[int]:
    """Tile lengths that divide an extent and are fast to transform with a margin."""
    lengths = {
        fast_length(-(-extent // k) + margin) for k in range(1, max_divisions + 1)
    }
    return sorted(n - margin for n in lengths if n >= 2 * margin or n == max(lengths))


def fast_length(n: int) -> int:
    """Smallest even length of at least `n` with no prime factor above 5."""
    n += n % 2
    while True:
        rest = n
        for factor in (2, 3, 5):
            while rest % factor == 0:
                rest //= factor
        if rest == 1:
            return n
        n += 2
