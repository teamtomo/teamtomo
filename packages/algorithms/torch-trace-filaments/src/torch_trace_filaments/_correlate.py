"""Locally normalised correlation of a volume with a cylinder at all orientations."""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F


def cylinder_axes(angular_step: float = 5.0) -> torch.Tensor:
    """Sample cylinder axes evenly over the half sphere.

    Parameters
    ----------
    angular_step: float
        Angle between neighbouring axes in degrees; 5 degrees gives 843 axes.

    Returns
    -------
    axes: torch.Tensor
        ``(n, 3)`` unit vectors, zyx.
    """
    axes = []
    for i in range(round(180 / angular_step)):
        lat = math.radians(i * angular_step)  # (90, 180) mirrors (0, 90)
        cos_lat = abs(math.cos(lat))
        n = max(1, math.ceil(180 * cos_lat / angular_step - 1e-9))
        for k in range(n):
            az = math.radians(k * angular_step / cos_lat) if n > 1 else 0.0
            c = math.cos(lat)
            axes.append((-math.sin(lat), c * math.sin(az), c * math.cos(az)))
    return torch.tensor(axes, dtype=torch.float32)


def _half_width(length: float, radius: float) -> int:
    return math.ceil(math.hypot(length / 2, radius)) + 1


def _rasterize(
    axis: torch.Tensor, length: float, outer: float, inner: float, background: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cylinder (2x supersampled) and binary mask in a cube. Lengths in voxels."""
    h = _half_width(length, background)
    n = 2 * h + 1

    def coordinates(ss: int) -> tuple[torch.Tensor, torch.Tensor]:
        c = (torch.arange(n * ss, device=axis.device) + 0.5) / ss - 0.5 - h
        z, y, x = c[:, None, None], c[None, :, None], c[None, None, :]
        along = z * axis[0] + y * axis[1] + x * axis[2]
        return along.abs(), (z * z + y * y + x * x - along**2).clamp_min(0)

    along, r2 = coordinates(2)
    wall = (along <= length / 2) & (r2 <= outer**2) & (r2 >= inner**2)
    template = F.avg_pool3d(wall.float()[None, None], 2)[0, 0]
    along, r2 = coordinates(1)
    return template, ((along <= length / 2) & (r2 <= background**2)).float()


def _kernel_rfft(kernel: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Conjugate transform of a kernel centred on the origin."""
    n, h = kernel.shape[0], kernel.shape[0] // 2
    padded = kernel.new_zeros(shape)
    padded[:n, :n, :n] = kernel
    return torch.fft.rfftn(padded.roll((-h, -h, -h), (0, 1, 2))).conj()


def correlate_cylinder(
    volume: torch.Tensor,
    pixel_spacing: float,
    *,
    length: float,
    outer_radius: float,
    background_radius: float,
    inner_radius: float = 0.0,
    min_std: float = 1e-5,
    axes: torch.Tensor | None = None,
    block_size: int = 256,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Correlate a volume with a bright cylinder at all orientations.

    The score is a correlation coefficient, normalised by the local standard
    deviation of the volume within the background cylinder. Negate volumes in
    which filaments are dark. No missing wedge is applied, so this suits
    segmentations; tomograms need a wedge-filtered template.

    Parameters
    ----------
    volume: torch.Tensor
        ``(d, h, w)`` volume with bright filaments.
    pixel_spacing: float
        Isotropic pixel spacing in Å.
    length, outer_radius, inner_radius: float
        Cylinder dimensions in Å; ``inner_radius=0`` is a solid cylinder.
    background_radius: float
        Radius in Å out to which cylinder and background are compared.
    min_std: float
        The score is 0 where the local standard deviation of the volume, in the
        volume's own units, is below this.
    axes: torch.Tensor | None
        ``(n, 3)`` zyx cylinder axes; ``None`` uses `cylinder_axes`.
    block_size: int
        Edge length in voxels of the blocks that are transformed. Smaller
        blocks need less memory.
    device: str | torch.device | None
        Device to compute on; ``None`` uses the volume's.

    Returns
    -------
    correlation: torch.Tensor
        ``(d, h, w)`` best score over all axes, on the CPU.
    axis_index: torch.Tensor
        ``(d, h, w)`` index into ``axes`` of the best axis, on the CPU.
    axes: torch.Tensor
        The ``(n, 3)`` zyx axes.
    """
    if not 0 <= inner_radius < outer_radius < background_radius:
        raise ValueError("need 0 <= inner_radius < outer_radius < background_radius")
    device = torch.device(device) if device is not None else volume.device
    axes = cylinder_axes() if axes is None else axes
    length, outer, inner, background = (
        v / pixel_spacing
        for v in (length, outer_radius, inner_radius, background_radius)
    )
    pad = _half_width(length, background)
    if block_size <= 2 * pad:
        raise ValueError(f"block_size must exceed {2 * pad}")
    volume = volume.detach().float().cpu()
    # blocks are no larger than the padded volume along each dimension
    core = tuple(min(block_size - 2 * pad, n) for n in volume.shape)
    shape = tuple(c + 2 * pad for c in core)
    full = tuple(math.ceil(n / c) * c for n, c in zip(volume.shape, core, strict=False))
    (d0, d1), (h0, h1), (w0, w1) = (
        (pad, m - n + pad) for n, m in zip(volume.shape, full, strict=False)
    )
    padded = F.pad(volume[None, None], (w0, w1, h0, h1, d0, d1), mode="replicate")[0, 0]

    best = torch.zeros(full)
    best_index = torch.zeros(full, dtype=torch.int16)
    axes_on_device = axes.to(device)
    for corner in itertools.product(
        *(range(0, n, c) for n, c in zip(full, core, strict=False))
    ):
        block = padded[
            tuple(slice(o, o + s) for o, s in zip(corner, shape, strict=False))
        ]
        # a block whose range is below 2 * min_std has a lower std everywhere
        if block.max() - block.min() <= 2 * min_std:
            continue
        inside = tuple(slice(pad, pad + c) for c in core)
        block = block.to(device)
        block = block - block.mean()
        f_block, f_square = torch.fft.rfftn(block), torch.fft.rfftn(block**2)
        score = torch.zeros(core, device=device)
        index = torch.zeros(core, dtype=torch.int32, device=device)
        for i, axis in enumerate(axes_on_device):
            template, mask = _rasterize(axis, length, outer, inner, background)
            n = mask.sum()
            template = (template - (template * mask).sum() / n) * mask
            template = template / torch.sqrt((template**2).sum() / n)
            f_mask = _kernel_rfft(mask, shape)
            f_template = _kernel_rfft(template, shape)
            mean = torch.fft.irfftn(f_block * f_mask, s=shape)[inside] / n
            square = torch.fft.irfftn(f_square * f_mask, s=shape)[inside] / n
            product = torch.fft.irfftn(f_block * f_template, s=shape)[inside] / n
            std = torch.sqrt((square - mean**2).clamp_min(1e-12))
            cc = torch.where(std > min_std, product / std, 0.0)
            better = cc > score
            score = torch.where(better, cc, score)
            index = torch.where(better, i, index)
        target = tuple(slice(o, o + c) for o, c in zip(corner, core, strict=False))
        best[target] = score.cpu()
        best_index[target] = index.to(torch.int16).cpu()
    d, h, w = volume.shape
    return best[:d, :h, :w], best_index[:d, :h, :w], axes
