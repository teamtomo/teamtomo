"""Refining poses continuously, by gradient ascent of the matching score."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .model import hermitian_weights, predict_images
from .poses import Poses
from .rotations import rotation_from_vector
from .scoring import MAX_NUMBERS

if TYPE_CHECKING:
    from torch_cryo_image_models import ParticleImages


def refine_poses_gradient(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    tilt_scale: torch.Tensor,
    steps: int = 60,
    step_size: float = 0.5,
    lever: float = 100.0,
) -> Poses:
    """Move each particle uphill in score from its current pose.

    A search on a grid is only as fine as its steps; this ends between them. It finds
    the nearest maximum, so the poses must already be close. The best pose met on the
    way is kept, so no score gets worse.

    Parameters
    ----------
    images, reference, tilt_scale
        As in `search_poses_global`.
    rotations : torch.Tensor
        `(n, 3, 3)` current rotations.
    steps : int
        Number of gradient steps.
    step_size : float
        Largest first movement along each coordinate, in Angstroms. It decays to zero.
    lever : float
        Distance in Angstroms from the centre at which a rotation is measured, so that
        turns and displacements are in the same unit. About the particle's radius.

    Returns
    -------
    Poses
        The refined poses.
    """
    start = rotations[:, None], rotations.new_zeros(len(rotations), 1, 3)
    refined = _ascend(images, reference, *start, tilt_scale, steps, step_size, lever)
    return Poses(*(x[:, 0] for x in refined))


def search_poses_multistart(
    images: ParticleImages,
    reference: torch.Tensor,
    tilt_scale: torch.Tensor,
    starts: torch.Tensor,
    resolutions: tuple[float, ...],
    keep: tuple[int, ...],
    steps: int = 20,
    lever: float = 100.0,
) -> Poses:
    """Find each particle's best pose by climbing from many orientations at once.

    An alternative to scoring a fine grid of orientations. All starts climb at low
    resolution, where the peaks are wide enough to reach from far away. The best of them
    go on at higher resolution, and so on.

    Parameters
    ----------
    images : ParticleImages
        Images of `n` particles, to the last of `resolutions` or finer. Extract them
        within about a quarter of the first resolution of the true positions.
    reference, tilt_scale, lever
        As in `refine_poses_gradient`.
    starts : torch.Tensor
        `(r, 3, 3)` rotations from the reference to the tomogram, such as
        `torch_so3.uniform_grid_with_max_error`. For a particle of diameter `d` an error
        of up to `resolutions[0] / d` radians is close enough.
    resolutions : tuple[float, ...]
        Resolution of each stage in Angstroms, coarsest first.
    keep : tuple[int, ...]
        How many poses of each particle go on after each stage. One is left at the end.
    steps : int
        Number of gradient steps in each stage.

    Returns
    -------
    Poses
        The best poses.
    """
    if len(keep) != len(resolutions) - 1:
        raise ValueError("`keep` needs one number between every two stages")
    n, device = len(images), images.dft.device
    rotations = starts.to(device, torch.float32).expand(n, -1, -1, -1)
    offsets = rotations.new_zeros(n, len(starts), 3)
    for resolution, k in zip(resolutions, (*keep, 1), strict=True):
        coarse = images.band_pass(resolution, torch.inf)
        size = n * len(images.projections) * coarse.box**2
        parts = []
        for part in torch.arange(rotations.shape[1]).split(
            max(1, MAX_NUMBERS // (4 * size))
        ):
            some = part.to(device)
            parts.append(
                _ascend(
                    coarse, reference, rotations[:, some], offsets[:, some],
                    tilt_scale, steps, resolution / 8, lever,
                )
            )  # fmt: skip
        rotations, offsets, scores = (
            torch.cat(x, dim=1) for x in zip(*parts, strict=True)
        )
        order = scores.argsort(dim=1, descending=True)
        chosen = _distinct(rotations, order, k)
        each = torch.arange(n, device=device)[:, None]
        rotations, offsets = rotations[each, chosen], offsets[each, chosen]
    return Poses(rotations[:, 0], offsets[:, 0], scores[each, chosen][:, 0])


def _distinct(
    rotations: torch.Tensor, order: torch.Tensor, k: int, degrees: float = 5.0
) -> torch.Tensor:
    """The first `k` columns in `order` that did not climb to a better one's peak.

    Repeats fill up the rest if there are fewer than `k` peaks.
    """
    n, r = order.shape
    each = torch.arange(n, device=order.device)[:, None]
    flat = rotations[each, order].flatten(2)
    limit = 1 + 2 * math.cos(math.radians(degrees))  # trace of the rotation between
    free = torch.ones(n, r, dtype=torch.bool, device=order.device)
    ranks = []
    for _ in range(min(k, r)):
        rank = torch.where(free.any(dim=1), free.int().argmax(dim=1), 0)
        ranks.append(rank)
        same = (flat @ flat[each[:, 0], rank][..., None])[..., 0] >= limit
        free &= ~same
    return order.gather(1, torch.stack(ranks, dim=1))


def _ascend(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    offsets: torch.Tensor,
    tilt_scale: torch.Tensor,
    steps: int,
    step_size: float,
    lever: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Climb from `(n, r)` poses at once: rotations, offsets and scores."""
    # rows: turn and displacement, both in Å and along each pose's own axes
    change = rotations.new_zeros(*rotations.shape[:2], 2, 3).requires_grad_()
    optimiser = torch.optim.Adam([change], lr=step_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    best = rotations.new_full(rotations.shape[:2], -torch.inf)
    kept = torch.zeros_like(change)

    def pose(change: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        turn = rotation_from_vector(torch.rad2deg(change[:, :, 0] / lever))
        move = (rotations @ change[:, :, 1, :, None])[..., 0]
        return rotations @ turn, offsets + move

    for i in range(steps + 1):
        with torch.set_grad_enabled(i < steps):
            score = score_at(images, reference, *pose(change), tilt_scale)
        better = score.detach() > best
        best = torch.where(better, score.detach(), best)
        kept = torch.where(better[..., None, None], change.detach(), kept)
        if i < steps:
            optimiser.zero_grad()
            (-score.sum()).backward()
            optimiser.step()
            schedule.step()
    return *pose(kept), best


def score_at(
    images: ParticleImages,
    reference: torch.Tensor,
    rotations: torch.Tensor,
    offsets: torch.Tensor,
    tilt_scale: torch.Tensor,
) -> torch.Tensor:
    """Differentiable scores `(n, r)`, as in `score_poses`, one offset per rotation.

    `rotations` are `(n, r, 3, 3)` and `offsets` `(n, r, 3)` in Å along the tomogram's
    axes.
    """
    b, device = images.box, offsets.device
    model = predict_images(images, reference, rotations)
    scale = tilt_scale if tilt_scale.ndim == 1 else tilt_scale[:, None]
    shift = torch.einsum("tij,nrj->nrti", images.projections[:, 1:], offsets)
    ky = torch.fft.fftfreq(b, images.pixel_spacing, device=device)
    kx = torch.arange(b // 2 + 1, device=device) / (b * images.pixel_spacing)
    phase = shift[..., 0, None, None] * ky[:, None] + shift[..., 1, None, None] * kx
    phase = 2 * torch.pi * phase
    product = images.dft[:, None] * model.conj()
    weights = hermitian_weights(b, device)
    cross = (product.real * phase.cos() - product.imag * phase.sin()) * weights
    power = (model.real.square() + model.imag.square()) * weights
    cross = (cross.sum(dim=(-2, -1)) * scale).sum(-1)
    power = (power.sum(dim=(-2, -1)) * scale.square()).sum(-1)
    return cross / power.clamp(min=1e-24).sqrt()
