"""Fit a flat slab to the sample in a tomogram."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch
import torch.nn.functional as F

_TUKEY_CUTOFF = 4.685  # in robust standard deviations: 95% efficient for a normal
_MIN_COLUMNS = 50

_FINE, _COARSE = 60.0, 180.0  # Å: sample structure between these sizes is contrast
_BLOCK = 160.0  # Å, in y and x
_EDGE = 0.15  # fraction of the field of view left out on each side
_SLOPE_STEPS = (0.05, 0.02, 0.01, 0.005)


@dataclass(frozen=True)
class SampleSlab:
    """A flat slab: the sample between two parallel planes in tomogram space.

    Points on the mid-plane satisfy `normal_zyx @ point = offset`.

    Attributes
    ----------
    normal_zyx: torch.Tensor
        `(3, )` unit normal of the slab, with a positive z component.
    offset: float
        Signed distance in Å from the tomogram centre to the mid-plane, along
        the normal.
    thickness: float
        Distance in Å between the two surfaces, along the normal.
    """

    normal_zyx: torch.Tensor
    offset: float
    thickness: float

    @property
    def tilt(self) -> float:
        """Angle in degrees between the slab normal and the z axis."""
        z, y, x = self.normal_zyx.double()
        return float(torch.rad2deg(torch.atan2(torch.hypot(y, x), z)))


def fit_sample_slab(sample_mask: torch.Tensor, pixel_spacing: float) -> SampleSlab:
    """Fit two parallel planes to the top and bottom surfaces of a sample mask.

    In every `(y, x)` column of the mask, the first and last sample voxels are a
    point on each surface. Two planes with a common slope are fitted to them by
    iteratively reweighted least squares (Tukey's biweight), which ignores
    columns that lie off the planes: ice contamination, holes and false
    positives. Where the mask runs into the top or bottom of the volume, the
    surface is outside it, and that point is left out.

    Parameters
    ----------
    sample_mask: torch.Tensor
        `(d, h, w)` boolean mask, True in the sample.
    pixel_spacing: float
        Voxel size of the mask in Å.

    Returns
    -------
    slab: SampleSlab
        The slab, in Å relative to the centre voxel `(d // 2, h // 2, w // 2)`.
    """
    if sample_mask.ndim != 3:
        raise ValueError(
            f"sample_mask must be (d, h, w), got shape {tuple(sample_mask.shape)}"
        )
    mask = sample_mask.bool().cpu()
    d, h, w = mask.shape
    occupied = mask.any(dim=0)
    first = mask.to(torch.uint8).argmax(dim=0)
    last = d - 1 - mask.flip(0).to(torch.uint8).argmax(dim=0)

    # surfaces lie on voxel faces, half a voxel outside the first and last voxel
    points = []
    for index, face, at_edge in ((first, -0.5, first == 0), (last, 0.5, last == d - 1)):
        y, x = torch.nonzero(occupied & ~at_edge, as_tuple=True)
        if len(y) < _MIN_COLUMNS:
            raise ValueError(
                f"only {len(y)} columns of the sample mask have a surface inside the "
                "volume: the mask is empty, or the volume is too thin to hold the "
                "sample"
            )
        points.append((index[y, x] + face - d // 2, y - h // 2, x - w // 2))
    z = torch.cat([p[0] for p in points]).double() * pixel_spacing
    y = torch.cat([p[1] for p in points]).double() * pixel_spacing
    x = torch.cat([p[2] for p in points]).double() * pixel_spacing
    is_top = torch.arange(len(z)) >= len(points[0][0])

    # z = slope_y * y + slope_x * x + bottom or top
    design = torch.stack([y, x, (~is_top).double(), is_top.double()], dim=-1)
    slope_y, slope_x, bottom, top = _robust_least_squares(design, z, pixel_spacing)

    # z - slope_y * y - slope_x * x = c is a plane at distance c / |(1, -sy, -sx)|
    normal = torch.stack([torch.ones_like(slope_y), -slope_y, -slope_x])
    length = torch.linalg.norm(normal)
    return SampleSlab(
        normal_zyx=(normal / length).float(),
        offset=float((bottom + top) / 2 / length),
        thickness=float((top - bottom) / length),
    )


def _robust_least_squares(
    design: torch.Tensor, target: torch.Tensor, min_scale: float, n_iterations: int = 50
) -> torch.Tensor:
    """Tukey-biweight fit of `design @ solution = target`, from an L1 start."""
    solution = torch.linalg.lstsq(design, target).solution
    for i in range(2 * n_iterations):
        residual = (target - design @ solution).abs()
        # a mask is only known to a voxel, so the scale never falls below that
        scale = float((1.4826 * residual.median()).clamp(min=min_scale))
        if i < n_iterations:
            weight = 1 / residual.clamp(min=0.1 * min_scale)
        else:
            weight = (1 - (residual / (_TUKEY_CUTOFF * scale)) ** 2).clamp(min=0) ** 2
        weighted = design * weight[:, None]
        solution = torch.linalg.solve(weighted.mT @ design, weighted.mT @ target)
    return solution


def refine_sample_slab(
    tomogram: torch.Tensor,
    pixel_spacing: float,
    slab: SampleSlab,
    *,
    max_slope_change: float = 0.3,
) -> SampleSlab:
    """Refine a slab against the contrast of the tomogram itself.

    The sample has more structure than the empty space around it. This finds the
    slab that best separates voxels with high local contrast from voxels with
    low local contrast: the one with the largest between-class variance of the
    log contrast, measured relative to the mean of each `(y, x)` column so that
    lateral differences (thin areas, holes, vitreous ice next to a cell) do not
    matter.

    The search stays near `slab`, because other parts of a tomogram, such as its
    top and bottom, can have more contrast than the sample. Slopes are searched
    around those of `slab`, and each surface up to the thickness of `slab` to
    either side of where it starts. If no slab in that range has more contrast
    than its surroundings, `slab` is returned. Both that and a surface that ends
    up at the limit of its range give a warning.

    Parameters
    ----------
    tomogram: torch.Tensor
        `(d, h, w)` tomogram.
    pixel_spacing: float
        Voxel size in Å, at most 60 Å; about 20 Å is a good choice.
    slab: SampleSlab
        Starting point, e.g. from `fit_sample_slab`.
    max_slope_change: float
        Largest change of the slope (the tangent of the tilt) along y and x.

    Returns
    -------
    slab: SampleSlab
        The refined slab, in Å relative to the centre voxel.
    """
    contrast, positions = _local_contrast(tomogram, pixel_spacing)
    z, y, x = slab.normal_zyx.tolist()
    start = (y / z, x / z)
    best, best_slopes = (0.0, slab), start
    n_steps = int(max_slope_change / _SLOPE_STEPS[0] + 1e-6)
    for step in _SLOPE_STEPS:
        centre = best_slopes
        for i in range(-n_steps, n_steps + 1):
            for j in range(-n_steps, n_steps + 1):
                slopes = (centre[0] + i * step, centre[1] + j * step)
                candidate = _best_slab(contrast, positions, slopes, slab, pixel_spacing)
                if candidate[0] > best[0]:
                    best, best_slopes = candidate, slopes
        n_steps = 2
    variance, refined = best
    bottom, top = _start_surfaces(slab, refined.normal_zyx)
    shift = max(
        abs(refined.offset - refined.thickness / 2 - bottom),
        abs(refined.offset + refined.thickness / 2 - top),
    )
    if variance == 0 or shift > slab.thickness - pixel_spacing:
        warnings.warn(
            "no slab was found well inside the search range, one thickness around the "
            f"starting slab (offset {slab.offset:.0f} Å, thickness "
            f"{slab.thickness:.0f} Å): check the starting slab, and the tomogram for "
            "contrast outside the sample",
            stacklevel=2,
        )
    return refined


def _start_surfaces(start: SampleSlab, normal: torch.Tensor) -> tuple[float, float]:
    """Heights along `normal` of the surfaces of `start` tilted to that normal."""
    # tilted about the point where the mid-plane crosses the z axis
    offset = start.offset * float(normal[0] / start.normal_zyx[0])
    return offset - start.thickness / 2, offset + start.thickness / 2


def _local_contrast(
    tomogram: torch.Tensor, pixel_spacing: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log contrast of blocks relative to their column, and block centres in Å."""
    # on the CPU: it takes a second or two, and replicate padding of a large volume
    # along z silently gives wrong values on MPS (torch 2.10)
    tomogram = tomogram.float().cpu()
    fine = _box_mean(tomogram, _FINE / pixel_spacing)
    band = fine - _box_mean(tomogram, _COARSE / pixel_spacing)
    b = max(1, round(_BLOCK / pixel_spacing))
    energy = F.avg_pool3d(band[None, None] ** 2, (1, b, b))[0, 0]
    d, h, w = energy.shape
    edge_h, edge_w = int(_EDGE * h), int(_EDGE * w)
    energy = energy[:, edge_h : h - edge_h, edge_w : w - edge_w]
    contrast = energy.clamp(min=1e-12 * float(energy.max())).log()
    contrast = contrast - contrast.mean(dim=0, keepdim=True)

    depth, height, width = tomogram.shape
    z = torch.arange(d, dtype=torch.float32) - depth // 2
    y = (torch.arange(edge_h, h - edge_h) + 0.5) * b - 0.5 - height // 2
    x = (torch.arange(edge_w, w - edge_w) + 0.5) * b - 0.5 - width // 2
    positions = torch.stack(torch.meshgrid(z, y, x, indexing="ij"), dim=-1)
    return contrast.flatten(), positions.reshape(-1, 3).float() * pixel_spacing


def _box_mean(volume: torch.Tensor, width: float) -> torch.Tensor:
    """Mean over a cube about `width` voxels wide (an odd number), edges repeated."""
    half = round((width - 1) / 2)
    for dim in range(3):
        kernel = [1, 1, 1]
        kernel[dim] = 2 * half + 1
        padding = [0] * 6
        padding[4 - 2 * dim] = padding[5 - 2 * dim] = half
        padded = F.pad(volume[None, None], padding, mode="replicate")
        volume = F.avg_pool3d(padded, kernel, stride=1)[0, 0]
    return volume


def _best_slab(
    contrast: torch.Tensor,
    positions: torch.Tensor,
    slopes: tuple[float, float],
    start: SampleSlab,
    bin_width: float,
) -> tuple[float, SampleSlab]:
    """Best surfaces near those of `start` for one normal, and their variance."""
    normal = F.normalize(torch.tensor([1.0, *slopes]), dim=0)
    height = positions @ normal
    lowest = float(height.min())
    bins = ((height - lowest) / bin_width + 0.5).long()
    n_bins = int(bins.max()) + 1
    # cumulative sums give the total inside every pair of surfaces at once;
    # contrast has zero mean, so the class means follow from the inside alone
    count = torch.zeros(n_bins + 1).index_add_(0, bins + 1, torch.ones_like(contrast))
    total = torch.zeros(n_bins + 1).index_add_(0, bins + 1, contrast)
    count, total = count.cumsum(0), total.cumsum(0)
    inside, inside_total = count - count[:, None], total - total[:, None]
    fraction = inside / count[-1]
    valid = (fraction > 0.05) & (fraction < 0.95) & (inside_total > 0)
    surface = lowest + (torch.arange(n_bins + 1) - 0.5) * bin_width
    start_bottom, start_top = _start_surfaces(start, normal)
    valid &= (surface - start_bottom).abs()[:, None] <= start.thickness
    valid &= (surface - start_top).abs() <= start.thickness
    variance = inside_total**2 / (inside * (1 - fraction))
    variance = torch.where(valid, variance, 0.0)
    bottom, top = divmod(int(variance.argmax()), n_bins + 1)
    slab = SampleSlab(
        normal_zyx=normal,
        offset=lowest + ((bottom + top) / 2 - 0.5) * bin_width,
        thickness=(top - bottom) * bin_width,
    )
    return float(variance.max()), slab
