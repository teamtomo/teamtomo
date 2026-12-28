"""Combining the tilt images into one volume to match templates in.

The score of a template at a position is a sum over tilts of the correlation between an
image and the template's projection multiplied by the image's transfer function. The
transfer function can be moved to the image. Backprojecting images filtered in this way
gives a volume whose correlation with the rotated template is that sum, for all
positions at once.

The CTF changes with the height of the particle in each tilt. Each image is therefore
filtered for several defocus values that span the volume, and every voxel reads the
filtered images at its own defocus. This takes the place of one filter per tilt, so the
search over rotations costs nothing extra.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch_cryo_image_models import (
    calculate_defocus_at_points,
    calculate_transfer_function,
)
from torch_ctf import calculate_relativistic_electron_wavelength
from torch_fourier_rescale import fourier_rescale_rfft_2d
from torch_grid_utils import fftfreq_norm
from torch_image_interpolation import sample_image_2d, sample_image_3d

if TYPE_CHECKING:
    from torch_cryo_image_models import TiltSeries

# Largest change of the CTF's phase between two of the defocus values, in radians.
# Linear interpolation between them is then wrong by 1 % or less at the finest detail.
PHASE_STEP = 0.3
# The geometry is evaluated every so many voxels and interpolated. It is exact for a
# rigid sample, and local movements vary over far longer distances.
NODE_SPACING = 8
# voxels that are backprojected at once
SLAB_VOXELS = 2**22
# Linear interpolation blurs detail near the images' Nyquist frequency, where the search
# usually ends, unless they are first sampled more finely.
OVERSAMPLE = 3


def filter_and_backproject(
    images: torch.Tensor,
    tilt_series: TiltSeries,
    shape: tuple[int, int, int],
    pixel_spacing: float,
    resolution: float,
    low_resolution: float,
    projection_power: torch.Tensor,
    footprint: torch.Tensor,
    whitening: torch.Tensor | None = None,
    tilt_scale: torch.Tensor | None = None,
    needed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Volume to correlate with templates, and the signal power expected in it.

    Parameters
    ----------
    images : torch.Tensor
        `(t, h, w)` tilt images.
    tilt_series, pixel_spacing, resolution, low_resolution, whitening, tilt_scale
        As in `match_template`.
    shape : tuple[int, int, int]
        Volume in voxels of the size of the images' pixels, centred on the tomogram.
    projection_power : torch.Tensor
        `(b, b // 2 + 1)` mean power of the template's projections before any filter.
    footprint : torch.Tensor
        `(b, b)` mean square of the images that the template predicts, with its centre
        at the array origin and a sum of 1.
    needed : torch.Tensor | None
        `(shape[0],)` boolean. Slabs without any true z are left at zero.

    Returns
    -------
    volume, power, coverage : tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        The volume, and at each voxel the variance that white noise in the images gives
        to the correlation with a template of this mean power. It falls near the edges
        of an image, which are faded. `coverage` is the same without fading: the power
        of all tilts that see the voxel.
    """
    t, h, w = images.shape
    device = images.device
    scale = torch.ones(t, device=device) if tilt_scale is None else tilt_scale
    defocus = defocus_planes(tilt_series, shape, pixel_spacing, resolution)
    box = projection_power.shape[-2]
    band = band_pass((h, w), pixel_spacing, resolution, low_resolution, device)
    box_band = band_pass((box, box), pixel_spacing, resolution, low_resolution, device)
    transfer = calculate_transfer_function(
        tilt_series, defocus, (box, box), pixel_spacing, whitening
    )
    transfer = transfer.expand(len(defocus), t, -1, -1) * box_band
    weights = hermitian_weights(box, device)
    expected = (transfer.square() * projection_power * weights).sum(dim=(-2, -1))
    expected = expected * scale.square()  # (planes, t)

    nodes, spacing = _node_positions(shape, pixel_spacing)
    yx, depth = _project_nodes(tilt_series, nodes.to(device), defocus, pixel_spacing)
    centre = torch.tensor([h // 2, w // 2], device=device)
    where = torch.cat([depth[..., None], yx + centre], dim=-1)  # (z, y, x, t, 3)

    volume, power, coverage = (torch.zeros(shape, device=device) for _ in range(3))
    thickness = max(1, SLAB_VOXELS // (shape[1] * shape[2]))
    slabs = [
        slice(z, min(z + thickness, shape[0])) for z in range(0, shape[0], thickness)
    ]
    if needed is not None:
        slabs = [s for s in slabs if needed[s].any()]
    limit = torch.tensor([h - 1, w - 1], device=device)
    filters = torch.empty(len(defocus), t, h, w // 2 + 1, device=device)
    for plane, out in zip(defocus, filters, strict=True):
        out[:] = calculate_transfer_function(
            tilt_series, plane[None], (h, w), pixel_spacing, whitening
        )[0]
        wait_for_gpu(device)
    fade = fade_edges((h, w), box // 2, device)
    noise = _noise_after_fading(fade, footprint)
    for i in range(t):
        dft = torch.fft.rfftn(images[i] * fade) * filters[:, i] * band * scale[i]
        filtered = _irfft_oversampled(dft, (h, w), OVERSAMPLE)
        for slab in slabs:
            points = _interpolate_nodes(where[..., i, :], spacing, shape, slab)
            inside = ((points[..., 1:] >= 0) & (points[..., 1:] <= limit)).all(dim=-1)
            seen = inside * _interpolate_line(expected[:, i], points[..., 0])
            coverage[slab] += seen
            power[slab] += seen * sample_image_2d(noise, points[..., 1:])
            points[..., 1:] *= OVERSAMPLE
            volume[slab] += sample_image_3d(filtered, points)
            wait_for_gpu(device)
    return volume, power, coverage


def defocus_planes(
    tilt_series: TiltSeries,
    shape: tuple[int, int, int],
    pixel_spacing: float,
    resolution: float,
) -> torch.Tensor:
    """Defocus values `(p, t)` in micrometres that span the volume in every tilt.

    They are evenly spaced in each tilt and close enough to interpolate between.
    """
    corners = torch.cartesian_prod(*(torch.tensor([-0.5, 0.5]) * n for n in shape))
    defocus = calculate_defocus_at_points(
        tilt_series, corners.to(tilt_series.device) * pixel_spacing
    )
    low, high = defocus.amin(dim=0) - 1e-3, defocus.amax(dim=0) + 1e-3
    phase = (
        math.pi
        * _wavelength(tilt_series)
        * (high - low).max().item()
        * 1e4
        / resolution**2
    )
    n = max(2, math.ceil(phase / PHASE_STEP) + 1)
    fraction = torch.linspace(0, 1, n, device=low.device)[:, None]
    return low + (high - low) * fraction


def band_pass(
    shape: tuple[int, int],
    pixel_spacing: float,
    resolution: float,
    low_resolution: float,
    device: torch.device,
) -> torch.Tensor:
    """Soft-edged filter that keeps detail between two resolutions in Angstroms."""
    if resolution >= low_resolution:
        raise ValueError(
            f"resolution ({resolution}) must be finer than low_resolution "
            f"({low_resolution}): there is no detail between them"
        )
    frequency = fftfreq_norm(shape, rfft=True, device=device) / pixel_spacing
    edge = 0.1 / resolution
    low_pass = ((1 / resolution - frequency) / edge + 0.5).clamp(0, 1)
    out = 0.5 - 0.5 * torch.cos(torch.pi * low_pass)
    return out * (frequency >= 1 / low_resolution)


def fade_edges(
    shape: tuple[int, int], width: int, device: torch.device
) -> torch.Tensor:
    """`(h, w)` factors that rise from 0 at the edges to 1 over `width` pixels.

    Filters wrap around: where opposite edges of an image differ, they would leave
    artifacts that score higher than particles.
    """
    profiles = []
    for n in shape:
        i = torch.arange(n, device=device)
        inwards = ((torch.minimum(i, n - 1 - i) + 0.5) / width).clamp(max=1)
        profiles.append(0.5 - 0.5 * torch.cos(torch.pi * inwards))
    return profiles[0][:, None] * profiles[1]


def _noise_after_fading(fade: torch.Tensor, footprint: torch.Tensor) -> torch.Tensor:
    """`(h, w)` variance of a template's correlation with faded unit noise.

    The template reads the noise all over its footprint, not only at its centre.
    """
    half = footprint.shape[-1] // 2
    spread = torch.zeros_like(fade)
    rows, columns = (
        torch.arange(-half, half, device=fade.device) % n for n in fade.shape
    )
    # added, not assigned: the footprint wraps around in an image smaller than it
    spread.index_put_(
        (rows[:, None], columns), footprint.roll((half, half), (0, 1)), accumulate=True
    )
    dft = torch.fft.rfftn(fade.square()) * torch.fft.rfftn(spread).conj()
    return torch.fft.irfftn(dft, s=fade.shape).clamp(min=0)


def hermitian_weights(box: int, device: torch.device) -> torch.Tensor:
    """How many frequencies each rfft column stands for."""
    weights = torch.full((box // 2 + 1,), 2.0, device=device)
    weights[0] = weights[-1] = 1.0
    return weights


def _irfft_oversampled(
    dft: torch.Tensor, shape: tuple[int, int], factor: int
) -> torch.Tensor:
    """Images `(n, factor * h, factor * w)` from `(n, h, w // 2 + 1)` transforms."""
    larger = factor * shape[0], factor * shape[1]
    fine = fourier_rescale_rfft_2d(dft, shape, larger, fftshift=False)
    return torch.fft.irfftn(fine, s=larger, dim=(-2, -1)) * factor**2


def _node_positions(
    shape: tuple[int, int, int], pixel_spacing: float
) -> tuple[torch.Tensor, list[float]]:
    """Positions in Angstroms on a coarse grid that spans the volume, and its steps."""
    axes, spacing = [], []
    for n in shape:
        count = max(2, math.ceil((n - 1) / NODE_SPACING) + 1)
        axes.append((torch.linspace(0, n - 1, count) - n // 2) * pixel_spacing)
        spacing.append(max(n - 1, 1) / (count - 1))
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1), spacing


def _project_nodes(
    tilt_series: TiltSeries,
    nodes: torch.Tensor,
    defocus: torch.Tensor,
    pixel_spacing: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where nodes are in each image in pixels, and between which defocus values."""
    yx, depth = [], []
    step = (defocus[1] - defocus[0]).clamp(min=1e-12)
    for points in nodes.flatten(0, 2).split(2**14):
        yx.append(tilt_series.project_points(points) / pixel_spacing)
        value = calculate_defocus_at_points(tilt_series, points)
        depth.append(((value - defocus[0]) / step).clamp(0, len(defocus) - 1))
    grid = nodes.shape[:3]
    return torch.cat(yx).unflatten(0, grid), torch.cat(depth).unflatten(0, grid)


def _interpolate_nodes(
    values: torch.Tensor,
    spacing: list[float],
    shape: tuple[int, int, int],
    slab: slice,
) -> torch.Tensor:
    """`(d, h, w, c)` values of a slab of voxels from `(z, y, x, c)` at the nodes."""
    out = values
    for dim, n in enumerate(shape):
        index = torch.arange(n, device=values.device, dtype=torch.float32)
        index = (index[slab] if dim == 0 else index) / spacing[dim]
        low = index.floor().clamp(max=values.shape[dim] - 2)
        view = [1] * 4
        view[dim] = -1
        fraction = (index - low).view(view)
        below = out.index_select(dim, low.long())
        above = out.index_select(dim, low.long() + 1)
        out = below + (above - below) * fraction
    return out


def _interpolate_line(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    low = index.floor().clamp(0, len(values) - 2)
    below, above = values[low.long()], values[low.long() + 1]
    return below + (above - below) * (index - low)


def ctf_spread(tilt_series: TiltSeries, resolution: float) -> float:
    """How far in Angstroms defocus displaces detail of a resolution, at most."""
    centre = torch.zeros(1, 3, device=tilt_series.device)
    defocus = calculate_defocus_at_points(tilt_series, centre).abs().max().item() * 1e4
    return _wavelength(tilt_series) * defocus / resolution


def _wavelength(tilt_series: TiltSeries) -> float:
    """Electron wavelength in Angstroms."""
    assert tilt_series.ctf is not None  # the defocus was calculated from it
    volts = float(tilt_series.ctf.voltage_kev) * 1e3
    return calculate_relativistic_electron_wavelength(volts).item() * 1e10


def wait_for_gpu(device: torch.device, release: bool = False) -> None:
    """Let Metal finish: what is queued keeps its memory, without any limit.

    `release` also gives back freed memory. Metal's cache reuses it for arrays of the
    same size, but keeps it all when a step with other sizes follows.
    """
    if device.type == "mps":
        torch.mps.synchronize()
        if release:
            torch.mps.empty_cache()


def pad_rfft(volumes: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """`rfftn` of `(n, b, b, b)` volumes padded to `shape`, skipping lines of zeros."""
    n, b = volumes.shape[:2]
    # as three-dimensional arrays, the most that Metal pads natively
    dft = torch.fft.rfft(volumes.flatten(0, 1), n=shape[2], dim=-1)
    dft = torch.fft.fft(dft, n=shape[1], dim=-2)
    dft = torch.fft.fft(dft.reshape(n, b, -1), n=shape[0], dim=1)
    return dft.view(n, *shape[:2], -1)
