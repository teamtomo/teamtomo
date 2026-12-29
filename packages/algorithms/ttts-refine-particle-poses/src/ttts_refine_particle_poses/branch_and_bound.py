"""Global alignment by branch and bound, after Punjani et al. (2017).

Orientations are scored on a coarse grid at low resolution, those that cannot be the
best are dropped, and the rest are divided on a grid twice as fine, scored at twice the
resolution, and so on.

For white noise of unit variance, a reference on the scale of the data and a pose with
model ``M``, the log-likelihood gain over no particle is ``G = <X, M> - |M|^2 / 2``. It
is a sum over frequencies, so it splits into the part up to the resolution scored so far
and the rest, of model power ``P``. If the pose is right and the particle's signal is
``a`` times the average, the rest is a Gaussian of mean ``(a - 1/2) P`` and variance
``P``. The nearest point of the grid loses ``a |M - M'|^2 / 2`` with a variance of
``|M - M'|^2``. A pose is dropped if its low part, plus both means and `sigmas` standard
deviations, is less than the full gain of a pose already found.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
from torch_so3 import uniform_grid_with_max_error

from .model import hermitian_weights, predict_images
from .poses import Poses
from .rotations import local_rotations, offset_grid
from .scoring import MAX_NUMBERS, correlate_poses

if TYPE_CHECKING:
    from torch_cryo_image_models import ParticleImages

BLOCK = 32  # orientations of one particle that are scored together
# points of the last grid to climb from: the one nearest the peak is often not the best
PEAKS = 8


@dataclass(frozen=True)
class Level:
    """One step of the search.

    Attributes
    ----------
    degrees : float
        Largest angle between any orientation and the nearest one of the grid.
    resolution : float
        Finest detail scored, in Angstroms.
    """

    degrees: float
    resolution: float


def levels_for(resolution: float, diameter: float, n: int = 3) -> list[Level]:
    """Levels that end at `resolution` Å, each twice as coarse as the next.

    The error of each grid moves the edge of the particle by 0.9 times the resolution.

    Parameters
    ----------
    resolution : float
        Resolution of the last level in Angstroms.
    diameter : float
        Diameter of the particle in Angstroms.
    n : int
        Number of levels.

    Returns
    -------
    list[Level]
        The levels, coarsest first.
    """
    finest = torch.rad2deg(torch.tensor(1.8 * resolution / diameter)).item()
    return [Level(finest * 2**k, resolution * 2**k) for k in reversed(range(n))]


def search_poses_branch_and_bound(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    tilt_scale: torch.Tensor,
    levels: list[Level],
    radius: float | tuple[float, float, float],
    sigmas: float = 3.0,
) -> tuple[Poses, torch.Tensor]:
    """Find each particle's best pose among all orientations, skipping most of them.

    Parameters
    ----------
    images : ParticleImages
        Images of `n` particles, to the resolution of the last level or finer.
    reference : torch.Tensor
        From `prepare_reference`.
    rotations : torch.Tensor
        `(n, 3, 3)` current rotations. They only set the axes of the offsets.
    tilt_scale : torch.Tensor
        `(t,)` or `(n, t)` signal scales from `tilt_scale_terms`. The bound needs their
        absolute size.
    levels : list[Level]
        From `levels_for`.
    radius : float | tuple[float, float, float]
        Range of the offsets in Angstroms along the particle's current z, y and x.
    sigmas : float
        How lucky the frequencies not yet scored may be. More is safer and slower.

    Returns
    -------
    poses, scored : tuple[Poses, torch.Tensor]
        The best poses, and how many orientations were scored for each particle at each
        level, `(n, levels)`.
    """
    n, device = len(images), images.dft.device
    scale = tilt_scale.expand(images.dft.shape[:2])
    everything = images.band_pass(levels[-1].resolution, torch.inf)
    alive = None
    # until the end, the scores of these poses are gains at full resolution
    best = Poses(
        rotations, rotations.new_zeros(n, 3), rotations.new_full((n,), -torch.inf)
    )
    counts = []
    for i, level in enumerate(levels):
        grid = _rotations(level.degrees).to(device)
        if alive is None:
            alive = torch.ones(n, len(grid), dtype=torch.bool, device=device)
        else:
            parent = _nearest(levels[i - 1].degrees, level.degrees).to(device)
            alive = alive[:, parent]
        counts.append(alive.sum(dim=1))
        coarse = images.band_pass(level.resolution, torch.inf)
        moves = offset_grid(radius, level.resolution / 4).to(device) @ rotations.mT
        gain, move = _score(coarse, reference, grid, alive, moves, scale)

        each = torch.arange(n, device=device)
        for top in gain.topk(PEAKS if level is levels[-1] else 1, dim=1).indices.T:
            pose = Poses(grid[top], moves[each, move[each, top]], gain[each, top])
            pose = _polish(everything, reference, pose, level, levels[-1], scale)
            best = best.better(pose)
        if level is levels[-1]:
            break
        low = _power(coarse, reference, best.rotations, scale)
        total = _power(everything, reference, best.rotations, scale)
        rest = (total - low).clamp(min=0)
        # signal of this particle relative to the average one that sets `tilt_scale`
        strength = (best.scores / total.clamp(min=1e-12) + 0.5).clamp(min=1)
        miss = _grid_loss(coarse, reference, best.rotations, level.degrees, scale)
        unseen = (strength - 0.5) * rest + strength * miss
        unseen = unseen + sigmas * (rest + 2 * miss).sqrt()
        alive = alive & (gain + unseen[:, None] >= best.scores[:, None])
    power = _power(everything, reference, best.rotations, scale)
    score = (best.scores + power / 2) / power.sqrt()
    return replace(best, scores=score), torch.stack(counts, dim=1)


@lru_cache(maxsize=16)
def _rotations(degrees: float) -> torch.Tensor:
    return uniform_grid_with_max_error(degrees).float()


@lru_cache(maxsize=16)
def _nearest(coarse: float, fine: float) -> torch.Tensor:
    """Index of the coarse grid's nearest rotation to each of the fine grid's."""
    a, b = _rotations(coarse).flatten(1), _rotations(fine).flatten(1)
    return torch.cat([(part @ a.T).argmax(dim=1) for part in b.split(4096)])


def _score(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    alive: torch.Tensor,
    moves: torch.Tensor,
    tilt_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Best gain `(n, r)` over `(n, j, 3)` moves, and which; -inf where not alive."""
    gain = torch.full(alive.shape, -torch.inf, device=alive.device)
    which = torch.zeros(alive.shape, dtype=torch.long, device=alive.device)
    owner, index = _blocks(alive)
    n_tilts = images.dft.shape[1]
    part = max(1, int(MAX_NUMBERS / (4 * BLOCK * n_tilts * images.box**2)))
    for i, r in zip(owner.split(part), index.split(part), strict=True):
        cross, power = correlate_poses(
            images[i], reference, rotations[r], moves[i], tilt_scale[i]
        )
        value, move = (cross - power[..., None] / 2).max(dim=-1)
        gain[i[:, None], r] = value
        which[i[:, None], r] = move
    return gain, which


def _blocks(alive: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Divide each row's true columns in blocks: their rows `(b,)` and `(b, BLOCK)`.

    The last block of a row is filled up with repeats of its last column.
    """
    owners, columns = [], []
    for i, row in enumerate(alive.cpu()):
        index = row.nonzero()[:, 0]
        fill = -len(index) % BLOCK
        columns.append(torch.cat([index, index[-1:].expand(fill)]).view(-1, BLOCK))
        owners.append(torch.full((len(columns[-1]),), i))
    return torch.cat(owners).to(alive.device), torch.cat(columns).to(alive.device)


def _polish(
    images: ParticleImages,
    reference: torch.Tensor,
    pose: Poses,
    level: Level,
    last: Level,
    tilt_scale: torch.Tensor,
) -> Poses:
    """Climb from poses on the grid of `level` to a peak at full resolution."""
    device = pose.scores.device
    each = torch.arange(len(pose), device=device)
    pose = replace(pose, scores=torch.full_like(pose.scores, -torch.inf))
    degrees, step = level.degrees / 2, level.resolution / 8
    while degrees > last.degrees / 8:
        around = local_rotations(1.8 * degrees, degrees).to(device)
        nearby = offset_grid(1.5 * step, step).to(device)
        candidates = pose.rotations[:, None] @ around
        moves = pose.offsets[:, None] + nearby
        cross, power = correlate_poses(images, reference, candidates, moves, tilt_scale)
        gain, best = (cross - power[..., None] / 2).flatten(1).max(dim=1)
        r, j = best // len(nearby), best % len(nearby)
        pose = pose.better(Poses(candidates[each, r], moves[each, j], gain))
        degrees, step = degrees / 2, step / 2
    return pose


def _model(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    tilt_scale: torch.Tensor,
) -> torch.Tensor:
    scale = tilt_scale[:, None, :, None, None]
    return predict_images(images, reference, rotations) * scale


def _power(
    images: ParticleImages,
    reference: torch.Tensor,
    rotation: torch.Tensor,
    tilt_scale: torch.Tensor,
) -> torch.Tensor:
    model = _model(images, reference, rotation[:, None], tilt_scale)[:, 0]
    weights = hermitian_weights(images.box, model.device)
    return (model.abs().square() * weights).sum(dim=(-3, -2, -1))


def _grid_loss(
    images: ParticleImages,
    reference: torch.Tensor,
    rotation: torch.Tensor,
    degrees: float,
    tilt_scale: torch.Tensor,
) -> torch.Tensor:
    """Gain `(n,)` lost by turning a right pose about the worst of the axes."""
    turned = local_rotations(degrees, degrees).to(rotation)
    model = _model(images, reference, rotation[:, None] @ turned, tilt_scale)
    middle = len(turned) // 2
    weights = hermitian_weights(images.box, model.device)
    lost = (model - model[:, middle : middle + 1]).abs().square() * weights
    # E[G(right) - G(turned)] = |M - M'|^2 / 2, with a variance of |M - M'|^2
    return lost.sum(dim=(-3, -2, -1)).amax(dim=1) / 2
