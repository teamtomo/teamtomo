"""Searching a tilt series for a template, over all positions and many rotations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch_cryo_image_models import calculate_transfer_function
from torch_fourier_slice import (
    extract_central_slices_rfft_3d,
    prepare_volume_for_slicing,
)
from torch_grid_utils import coordinate_grid
from torch_image_interpolation import sample_image_3d

from .filtering import (
    average_over_rotations,
    band_pass,
    ctf_spread,
    filter_and_backproject,
    hermitian_weights,
    pad_rfft,
    upsample,
    wait_for_gpu,
)
from .limits import OrientationLimit, fibonacci_sphere
from .peaks import find_peaks
from .tiling import tile_mask

if TYPE_CHECKING:
    from torch_cryo_image_models import TiltSeries

# the template is sampled this much finer before it is turned: linear interpolation
# between its own voxels would blur it
UPSAMPLE = 4
# errors within this part of the largest are averaged over. A ball of about this size
# has the volume of one cell of the grid of rotations
TYPICAL_ERROR = 0.7
# with less of the power available at the centre, a score is only rounding errors
LEAST_COVERAGE = 1e-3
# directions that voxels are grouped by in a search with an `OrientationLimit`: more
# leave fewer rotations to compare with each group, but smaller groups
N_POLES = 200
# part of a template's power that may be left out there, by skipping its faintest
# voxels. It changes a score by the square root of this, in units of the noise
NEGLIGIBLE = 1e-3
# numbers read from the volume at once there
MAX_READ = 2**24
# voxels of turned templates held at once there (0.5 GB)
MAX_TURNED = 2**27


@dataclass(frozen=True)
class TemplateMatches:
    """The best score at every voxel, and the rotation that gave it.

    Attributes
    ----------
    scores : torch.Tensor
        `(d, h, w)` signal-to-noise ratios: where there is only noise a score has unit
        variance for any one rotation. `-inf` where nothing was searched.
    rotation_indices : torch.Tensor
        `(d, h, w)` indices in `rotations`.
    rotations : torch.Tensor
        `(r, 3, 3)` rotations searched.
    pixel_spacing : float
        Angstroms per voxel.
    """

    scores: torch.Tensor
    rotation_indices: torch.Tensor
    rotations: torch.Tensor
    pixel_spacing: float

    def find_particles(
        self, min_distance: float, n: int, threshold: float = -math.inf
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Positions, rotations and scores of the highest peaks.

        Parameters
        ----------
        min_distance : float
            Smallest distance in Angstroms between two particles.
        n : int
            Most particles to return.
        threshold : float
            Lowest score of a particle.

        Returns
        -------
        positions, rotations, scores : tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            `(m, 3)` zyx Angstroms from the tomogram centre, `(m, 3, 3)` rotations from
            the template to the tomogram and `(m,)` scores, best first.
        """
        index = find_peaks(self.scores, min_distance / self.pixel_spacing, n, threshold)
        at = tuple(index.T)
        centre = torch.tensor([s // 2 for s in self.scores.shape], device=index.device)
        positions = (index - centre) * self.pixel_spacing
        rotations = self.rotations.to(index.device)[self.rotation_indices[at].long()]
        return positions, rotations, self.scores[at]


def match_template(
    images: torch.Tensor,
    tilt_series: TiltSeries,
    template: torch.Tensor,
    rotations: torch.Tensor,
    volume_shape: tuple[int, int, int],
    pixel_spacing: float,
    resolution: float,
    low_resolution: float = 400.0,
    whitening: torch.Tensor | None = None,
    tilt_scale: torch.Tensor | None = None,
    sample_mask: torch.Tensor | None = None,
    min_coverage: float = 0.5,
    angular_error: float = 0.0,
    max_voxels: int = 2**22,
    orientation_limit: OrientationLimit | None = None,
) -> TemplateMatches:
    """Score a template at every voxel, with the best of many rotations.

    The score is that of comparing the template's projections with every tilt image,
    each through its own transfer function with the defocus at the particle's position.

    Parameters
    ----------
    images : torch.Tensor
        `(t, h, w)` tilt images with unit noise variance, from `whiten_tilt_images`.
        Bin them first: the search is in voxels of their pixel size.
    tilt_series : TiltSeries
        Its geometry, `ctf` and `exposures`, on the device of `images`.
    template : torch.Tensor
        `(b, b, b)` density with the pixel spacing of the images, positive where dense
        and centred on voxel `b // 2`. The side is even. Mask it softly to its shape.
    rotations : torch.Tensor
        `(r, 3, 3)` zyx rotations from the template to the tomogram, such as
        `torch_so3.uniform_grid_with_max_error`.
    volume_shape : tuple[int, int, int]
        Voxels of the tomogram, centred like `TiltSeries` positions.
    pixel_spacing : float
        Angstroms per pixel of `images`.
    resolution, low_resolution : float
        Range of detail to compare, in Angstroms.
    whitening : torch.Tensor | None
        `(t, k)` filters from `whiten_tilt_images`.
    tilt_scale : torch.Tensor | None
        `(t,)` relative signal scale of each tilt. Equal by default.
    sample_mask : torch.Tensor | None
        Where to search, for example inside cells or a segmented lamella: `(d, h, w)`
        nonzero where a particle's centre may be. It covers the same region as the
        volume and may have larger or smaller voxels. The time falls with the part of
        the volume that is left.
    min_coverage : float
        Positions that are seen with less than this fraction of the power available at
        the tomogram's centre are not searched. They are near the edges, where only
        some of the tilts see them.
    angular_error : float
        Largest angle in degrees between a particle's orientation and the nearest of
        the rotations, which `torch_so3.uniform_grid_with_max_error` takes. The
        template is averaged over the errors to expect: detail that a coarse search
        turns out of place would only add noise. It can also blur away what tells a
        particle from its surroundings, so compare with 0, which leaves `template` as
        it is.
    max_voxels : int
        Voxels to correlate at once. Larger volumes are divided in tiles, which takes
        less memory and more time.
    orientation_limit : OrientationLimit | None
        Voxels to search, each with the direction that an axis of the template must
        point in there, for example along the normal of a membrane. The time falls with
        the rotations that are left. Voxels outside `sample_mask` are not searched.
        The faintest voxels of each template, with 0.1% of its power, are skipped, which
        changes a score by about 0.03 of the noise's standard deviation.

    Returns
    -------
    TemplateMatches
        Scores and rotations on the device of `images`.
    """
    b, device = template.shape[-1], images.device
    if b % 2:
        raise ValueError("the template's side must be even")
    rotations = rotations.to(device, torch.float32)
    template = template.to(device, torch.float32)
    if angular_error > 0:
        template = average_over_rotations(template, TYPICAL_ERROR * angular_error)
    if sample_mask is None:
        searched = torch.ones(volume_shape, dtype=torch.bool, device=device)
    else:
        searched = _resample_mask(sample_mask.to(device), volume_shape)
    if orientation_limit is not None:
        orientation_limit = orientation_limit.to(device)
        searched &= orientation_limit.mask(volume_shape)

    # the CTF spreads a particle's signal: in a box that does not hold all of it, the
    # CTF oscillates faster than it is sampled and the norm is wrong
    spread = math.ceil(ctf_spread(tilt_series, resolution) / pixel_spacing)
    norms, projection_power = _projection_norms(
        F.pad(template, (spread,) * 6), tilt_series, rotations, pixel_spacing,
        resolution, low_resolution, whitening, tilt_scale,
    )  # fmt: skip
    # half a template more on each side, for particles at the edge of the volume
    larger = tuple(n + b for n in volume_shape)
    volume, power = filter_and_backproject(
        images, tilt_series, larger, pixel_spacing, resolution, low_resolution,
        projection_power, whitening, tilt_scale, needed=_reach(searched, b),
    )  # fmt: skip
    power = power[(slice(b // 2, -(b // 2)),) * 3].contiguous()
    wait_for_gpu(device, release=True)
    # relative to a particle at the centre: the norm there depends on the rotation, and
    # how it changes with position hardly does
    power /= _central_power(
        tilt_series, projection_power, pixel_spacing, resolution, low_resolution,
        whitening, tilt_scale,
    )  # fmt: skip
    searched &= power >= max(min_coverage, LEAST_COVERAGE)
    wait_for_gpu(device, release=True)

    scores = torch.full(volume_shape, -torch.inf, device=device)
    indices = torch.zeros(volume_shape, dtype=torch.int32, device=device)
    if not searched.any():
        pass
    elif orientation_limit is None:
        _search(
            volume, template, rotations, norms, searched, max_voxels, scores, indices
        )
    else:
        _search_limited(
            volume, template, rotations, norms, searched, orientation_limit, scores,
            indices,
        )  # fmt: skip
    scores = torch.where(searched, scores / power.clamp(min=1e-12).sqrt(), -torch.inf)
    return TemplateMatches(scores, indices, rotations, pixel_spacing)


def _search(
    volume: torch.Tensor,
    template: torch.Tensor,
    rotations: torch.Tensor,
    norms: torch.Tensor,
    searched: torch.Tensor,
    max_voxels: int,
    scores: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    """Correlate every rotation with every tile and keep the best, in place."""
    b, device = template.shape[-1], volume.device
    tiling = tile_mask(searched, b, max_voxels)
    size, fft_size = tiling.size, tiling.fft_size
    fine = upsample(template, UPSAMPLE)
    order = torch.arange(len(rotations))
    together = max(1, max_voxels // math.prod(fft_size))
    for first in range(0, len(tiling.corners), together):
        corners = tiling.corners[first : first + together]
        tiles = torch.stack([_cut(volume, c, fft_size) for c in corners])
        tiles_dft = torch.fft.rfftn(tiles, dim=(-3, -2, -1))
        del tiles
        wait_for_gpu(device, release=True)
        best = torch.full((len(corners), *size), -torch.inf, device=device)
        which = torch.zeros_like(best, dtype=torch.int32)
        for some, norm, number in zip(
            rotations.split(8), norms.split(8), order.split(8), strict=True
        ):
            turned = _turn_template(fine, some, b)
            dft = pad_rfft(turned / norm[:, None, None, None], fft_size).conj()
            for one, k in zip(dft, number.tolist(), strict=True):
                score = torch.fft.irfftn(tiles_dft * one, s=fft_size, dim=(-3, -2, -1))
                score = score[:, : size[0], : size[1], : size[2]]
                which.masked_fill_(score > best, k)
                torch.maximum(best, score, out=best)
                wait_for_gpu(device)

        for corner, values, numbers in zip(corners, best, which, strict=True):
            place = tuple(
                slice(c, min(c + s, n))
                for c, s, n in zip(corner, size, scores.shape, strict=True)
            )
            inside = tuple(slice(0, p.stop - p.start) for p in place)
            scores[place], indices[place] = values[inside], numbers[inside]


def _search_limited(
    volume: torch.Tensor,
    template: torch.Tensor,
    rotations: torch.Tensor,
    norms: torch.Tensor,
    searched: torch.Tensor,
    limit: OrientationLimit,
    scores: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    """`_search`, where each voxel accepts only some of the rotations.

    So few pairs of voxel and rotation are left that they are compared directly. Voxels
    with similar directions accept nearly the same rotations, so their scores are a
    product of two matrices: the volume around each voxel, and the turned templates.
    """
    b, device = template.shape[-1], volume.device
    inside = searched[tuple(limit.voxels.T)]
    voxels, directions = limit.voxels[inside], limit.directions[inside]
    axes = limit.template_axis @ rotations.mT  # where each rotation puts the axis
    axes_cpu = axes.cpu()
    fine = upsample(template, UPSAMPLE)
    strides = torch.tensor(
        [volume.shape[1] * volume.shape[2], volume.shape[2], 1], device=device
    )
    offsets = coordinate_grid((b,) * 3, device=device).long().flatten(0, 2) @ strides
    first = voxels @ strides  # voxels count from half a template into the volume
    flat = volume.reshape(-1)

    # Metal compiles again for every new shape, so there should be few: rotations,
    # template voxels and searched voxels are chosen on the CPU, and repeated up to a
    # round number. A repeated template voxel is zero
    groups = _group_directions(directions.cpu())
    highest = torch.full((len(voxels),), -torch.inf, device=device)
    numbers = torch.zeros(len(voxels), dtype=torch.long, device=device)
    signs = (1, -1) if limit.either_way else (1,)
    for block in torch.arange(len(rotations)).split(max(1, MAX_TURNED // b**3)):
        on_device = block.to(device)
        turned = _turn_template(fine, rotations[on_device], b)
        turned = (turned / norms[on_device][:, None, None, None]).flatten(1)
        filled = torch.cat([_brightest(some).cpu() for some in turned.split(128)])
        for (group, pole, spread), sign in product(groups, signs):
            cosine = axes_cpu[block] @ (sign * pole)
            accepted = (cosine >= _cos(limit.max_angle + spread)).nonzero()[:, 0]
            if len(accepted) == 0:
                continue
            support = filled[accepted].any(dim=0).nonzero()[:, 0]
            n_support = len(support)
            accepted = _repeat_last(accepted, 64).to(device)
            support = _repeat_last(support, 1024)
            counts = (torch.arange(len(support)) < n_support).to(device)
            support = support.to(device)
            templates = (turned[accepted][:, support] * counts).T
            accepted = on_device[accepted]
            size = MAX_READ // len(support)
            for part in group.split(size):
                part = _repeat_last(part, min(size, 2048)).to(device)
                score = flat[first[part, None] + offsets[support]] @ templates
                cosine = sign * directions[part] @ axes[accepted].T
                score = torch.where(cosine >= _cos(limit.max_angle), score, -torch.inf)
                best, which = score.max(dim=1)
                better = best > highest[part]
                highest[part] = torch.where(better, best, highest[part])
                numbers[part] = torch.where(better, accepted[which], numbers[part])
                wait_for_gpu(device)
    # writing to the volumes only once: on Metal each write copies all of a tensor
    scores[tuple(voxels.T)] = highest
    indices[tuple(voxels.T)] = numbers.int()


def _group_directions(
    directions: torch.Tensor,
) -> list[tuple[torch.Tensor, torch.Tensor, float]]:
    """Members, middle and largest angle from it in degrees, of similar directions."""
    poles = fibonacci_sphere(N_POLES, directions.device)
    nearest = [(some @ poles.T).max(dim=1) for some in directions.split(2**18)]
    cosine = torch.cat([n.values for n in nearest]).clamp(max=1)
    pole = torch.cat([n.indices for n in nearest])
    order = pole.argsort(stable=True)  # neighbours stay together in memory
    groups = order.split(torch.bincount(pole, minlength=N_POLES).tolist())
    return [
        (group, middle, math.degrees(math.acos(cosine[group].min().item())))
        for group, middle in zip(groups, poles, strict=True)
        if len(group) > 0
    ]


def _repeat_last(index: torch.Tensor, multiple: int) -> torch.Tensor:
    """Indices up to a length that is a multiple of a number."""
    return torch.cat([index, index[-1:].expand(-len(index) % multiple)])


def _cos(degrees: float) -> float:
    return math.cos(math.radians(min(degrees, 180.0)))


def _brightest(templates: torch.Tensor) -> torch.Tensor:
    """Which voxels of `(r, n)` templates hold all but `NEGLIGIBLE` of their power."""
    power, voxel = templates.square().sort(dim=1)
    faint = power.cumsum(dim=1) <= NEGLIGIBLE * power.sum(dim=1, keepdim=True)
    return torch.zeros_like(faint).scatter_(1, voxel, ~faint)


def _turn_template(
    fine: torch.Tensor, rotations: torch.Tensor, box: int
) -> torch.Tensor:
    """`(r, b, b, b)` templates in some rotations, from an upsampled one."""
    grid = coordinate_grid((box,) * 3, device=fine.device).float() - box // 2
    turned = []
    for some in rotations.split(8):
        points = torch.einsum("zyxi,rij->rzyxj", grid, some) + box // 2
        turned.append(sample_image_3d(fine, UPSAMPLE * points))
        wait_for_gpu(fine.device)
    return torch.cat(turned)


def _cut(
    volume: torch.Tensor, corner: tuple[int, int, int], size: tuple[int, int, int]
) -> torch.Tensor:
    """A box of the volume, zero where it ends.

    The volume starts half a template before the first position searched, and so does
    the template before its centre. Position `corner` is therefore lag 0 of a box that
    starts there.
    """
    out = volume.new_zeros(size)
    part = volume[tuple(slice(c, c + s) for c, s in zip(corner, size, strict=True))]
    out[tuple(slice(0, n) for n in part.shape)] = part
    return out


def _projection_norms(
    template: torch.Tensor,
    tilt_series: TiltSeries,
    rotations: torch.Tensor,
    pixel_spacing: float,
    resolution: float,
    low_resolution: float,
    whitening: torch.Tensor | None,
    tilt_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Norm `(r,)` of the images that each rotation predicts at the centre.

    Also the mean power `(b, b // 2 + 1)` of the projections before any filter.
    """
    b, device = template.shape[-1], template.device
    reference = prepare_volume_for_slicing(template, pad_factor=2.0) / b
    projections = (tilt_series.projection_matrices @ tilt_series.tomo2stage)[:, :3, :3]
    projections = projections.to(device, torch.float32)
    weights = _central_weights(
        tilt_series, b, pixel_spacing, resolution, low_resolution, whitening, tilt_scale
    )
    norms, mean = [], torch.zeros(b, b // 2 + 1, device=device)
    for some in rotations.split(32):
        poses = (projections @ some[:, None]).mT
        slices = extract_central_slices_rfft_3d(
            reference, poses.reshape(-1, 3, 3), output_shape=(b, b)
        ).unflatten(0, poses.shape[:2])
        power = slices.abs().square()
        norms.append((power * weights).sum(dim=(-3, -2, -1)).sqrt())
        mean += power.mean(dim=1).sum(dim=0) / len(rotations)
    return torch.cat(norms), mean


def _central_weights(
    tilt_series: TiltSeries,
    box: int,
    pixel_spacing: float,
    resolution: float,
    low_resolution: float,
    whitening: torch.Tensor | None,
    tilt_scale: torch.Tensor | None,
) -> torch.Tensor:
    """`(t, b, b // 2 + 1)` factors from projection power to image power."""
    device, t = tilt_series.device, len(tilt_series.tilt_angles)
    defocus = None
    if tilt_series.ctf is not None:
        defocus = torch.as_tensor(tilt_series.ctf.defocus_um).expand(1, t)
        defocus = defocus - 1e-4 * tilt_series.scope_z(torch.zeros(1, 3))
    transfer = calculate_transfer_function(
        tilt_series, defocus, (box, box), pixel_spacing, whitening
    ).expand(1, t, -1, -1)[0]
    band = band_pass((box, box), pixel_spacing, resolution, low_resolution, device)
    weights = (transfer * band).square() * hermitian_weights(box, device)
    if tilt_scale is not None:
        weights = weights * tilt_scale.square()[:, None, None]
    return weights


def _central_power(
    tilt_series: TiltSeries,
    projection_power: torch.Tensor,
    pixel_spacing: float,
    resolution: float,
    low_resolution: float,
    whitening: torch.Tensor | None,
    tilt_scale: torch.Tensor | None,
) -> torch.Tensor:
    weights = _central_weights(
        tilt_series, len(projection_power), pixel_spacing, resolution, low_resolution,
        whitening, tilt_scale,
    )  # fmt: skip
    return (weights * projection_power).sum()


def _resample_mask(mask: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """A mask of the same region in other voxels: true where any part of it was."""
    mask = (mask != 0).float()[None, None]
    if mask.shape[2:] != tuple(shape):
        mask = F.interpolate(mask, size=shape, mode="trilinear", align_corners=False)
    return mask[0, 0] > 0


def _reach(searched: torch.Tensor, box: int) -> torch.Tensor:
    """Which z of the larger volume templates at the searched positions can reach."""
    along_z = searched.any(dim=2).any(dim=1).float()[None, None]
    along_z = F.pad(along_z, (box - 1, box))
    return F.max_pool1d(along_z, box, stride=1)[0, 0] > 0
