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
import torch.nn.functional as F
from torch_cryo_image_models import calculate_transfer_function
from torch_grid_utils import coordinate_grid, fftfreq_norm
from torch_image_interpolation import sample_image_3d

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
    whitening: torch.Tensor | None = None,
    tilt_scale: torch.Tensor | None = None,
    needed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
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
    needed : torch.Tensor | None
        `(shape[0],)` boolean. Slabs without any true z are left at zero.

    Returns
    -------
    volume, power : tuple[torch.Tensor, torch.Tensor]
        The volume, and the squared norm at each voxel of the images that a template of
        this mean power predicts there. Tilts that do not see a voxel do not count.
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

    volume, power = torch.zeros(shape, device=device), torch.zeros(shape, device=device)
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
    for i in range(t):
        dft = torch.fft.rfftn(images[i] * fade) * filters[:, i] * band * scale[i]
        filtered = _irfft_oversampled(dft, (h, w), OVERSAMPLE)
        for slab in slabs:
            points = _interpolate_nodes(where[..., i, :], spacing, shape, slab)
            inside = ((points[..., 1:] >= 0) & (points[..., 1:] <= limit)).all(dim=-1)
            power[slab] += inside * _interpolate_line(expected[:, i], points[..., 0])
            points[..., 1:] *= OVERSAMPLE
            volume[slab] += sample_image_3d(filtered, points)
            wait_for_gpu(device)
    return volume, power


def defocus_planes(
    tilt_series: TiltSeries,
    shape: tuple[int, int, int],
    pixel_spacing: float,
    resolution: float,
) -> torch.Tensor:
    """Defocus values `(p, t)` in micrometres that span the volume in every tilt.

    They are evenly spaced in each tilt and close enough to interpolate between.
    """
    device = tilt_series.device
    if tilt_series.ctf is None:
        return torch.zeros(2, len(tilt_series.tilt_angles), device=device)
    corners = torch.cartesian_prod(*(torch.tensor([-0.5, 0.5]) * n for n in shape))
    height = tilt_series.scope_z(corners.to(device) * pixel_spacing)
    middle = torch.as_tensor(tilt_series.ctf.defocus_um).to(height).expand(height.shape)
    low = (middle - 1e-4 * height).amin(dim=0) - 1e-3
    high = (middle - 1e-4 * height).amax(dim=0) + 1e-3
    wavelength = _wavelength(float(tilt_series.ctf.voltage_kev))
    phase = math.pi * wavelength * (high - low).max().item() * 1e4 / resolution**2
    n = max(2, math.ceil(phase / PHASE_STEP) + 1)
    fraction = torch.linspace(0, 1, n, device=device)[:, None]
    return low + (high - low) * fraction


def band_pass(
    shape: tuple[int, int],
    pixel_spacing: float,
    resolution: float,
    low_resolution: float,
    device: torch.device,
) -> torch.Tensor:
    """Soft-edged filter that keeps detail between two resolutions in Angstroms."""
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


def hermitian_weights(box: int, device: torch.device) -> torch.Tensor:
    """How many frequencies each rfft column stands for."""
    weights = torch.full((box // 2 + 1,), 2.0, device=device)
    weights[0] = weights[-1] = 1.0
    return weights


def _irfft_oversampled(
    dft: torch.Tensor, shape: tuple[int, int], factor: int
) -> torch.Tensor:
    """Images `(n, factor * h, factor * w)` from `(n, h, w // 2 + 1)` transforms."""
    h, w = shape
    fine = dft.new_zeros(len(dft), factor * h, factor * w // 2 + 1)
    half = (h + 1) // 2
    columns = (w + 1) // 2  # the Nyquist row and column are left out
    fine[:, :half, :columns] = dft[:, :half, :columns]
    fine[:, -(half - 1) :, :columns] = dft[:, -(half - 1) :, :columns]
    out = torch.fft.irfftn(fine, s=(factor * h, factor * w), dim=(-2, -1))
    return out * factor**2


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
        z = tilt_series.scope_z(points)
        if tilt_series.ctf is None:
            depth.append(torch.zeros_like(z))
            continue
        value = tilt_series.ctf.defocus_um - 1e-4 * z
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
    if tilt_series.ctf is None:
        return 0.0
    defocus = torch.as_tensor(tilt_series.ctf.defocus_um).abs().max().item() * 1e4
    return _wavelength(float(tilt_series.ctf.voltage_kev)) * defocus / resolution


def _wavelength(voltage_kev: float) -> float:
    """Relativistic electron wavelength in Angstroms."""
    volts = voltage_kev * 1e3
    return 12.2643 / math.sqrt(volts * (1 + 0.978466e-6 * volts))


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


def upsample(volume: torch.Tensor, factor: int) -> torch.Tensor:
    """Fourier-interpolate a cubic volume of even side to `factor` times the samples."""
    side = volume.shape[-1]
    dft = torch.fft.fftshift(torch.fft.fftn(volume))
    dft = F.pad(dft, ((factor - 1) * side // 2,) * 6)
    return torch.fft.ifftn(torch.fft.ifftshift(dft)).real * factor**3


def average_over_rotations(
    volume: torch.Tensor, largest: float, n: int = 128
) -> torch.Tensor:
    """Mean of a cubic volume turned by all angles up to `largest` degrees."""
    # evenly spread axes, by the golden angle, with radii that fill a ball evenly
    i = torch.arange(n) + 0.5
    z, turn = 1 - 2 * i / n, i * math.pi * (3 - math.sqrt(5))
    axes = torch.stack(
        [z, *((1 - z**2).sqrt() * torch.stack([turn.sin(), turn.cos()]))]
    )
    radius = torch.linspace(0, 1, n)[torch.randperm(n, generator=_seeded())] ** (1 / 3)
    x, y, z = axes * radius * math.radians(largest)
    zero = torch.zeros(n)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1)
    rotations = torch.linalg.matrix_exp(skew.unflatten(-1, (3, 3))).to(volume.device)

    side, factor = volume.shape[-1], 4  # interpolating in the volume would blur it
    fine = upsample(volume, factor)
    grid = coordinate_grid((side,) * 3, device=volume.device).float() - side // 2
    out = torch.zeros_like(volume)
    for rotation in rotations:
        out += sample_image_3d(fine, factor * (grid @ rotation + side // 2)) / n
    return out


def _seeded() -> torch.Generator:
    return torch.Generator().manual_seed(0)
