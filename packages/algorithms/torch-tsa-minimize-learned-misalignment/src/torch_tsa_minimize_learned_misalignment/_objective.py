"""The learned misalignment objective: reconstruct patches, score, weight."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from torch_reconstruct_tomogram import reconstruct_subvolume

from torch_tsa_minimize_learned_misalignment._geometry import patch_sample_fractions

if TYPE_CHECKING:
    from torch_cryo_image_models import TiltSeries
    from torch_estimate_tomogram_misalignment import MisalignmentScorer

# subvolume reconstruction as the pretrained networks saw it in training:
# 2x oversampled, no CTF, tilts weighted equally, Fourier weights clamped at 1,
# no gridding correction
RECONSTRUCTION_KWARGS: dict[str, Any] = {
    "gridding_correction": False,
    "cos_tilt_weighting": False,
    "weight_floor": 1.0,
}


@dataclass
class ScoringProblem:
    """Everything the objective needs besides the alignment being optimised.

    Attributes
    ----------
    images: torch.Tensor
        ``(n_tilts, h, w)`` preprocessed tilt images at ``pixel_spacing``.
    pixel_spacing: float
        Pixel spacing of ``images`` (and of the reconstructed patches) in Å.
    positions: torch.Tensor
        ``(n, 3)`` patch centres, ``(z, y, x)`` Å relative to the volume centre.
    model: MisalignmentScorer
        The scoring network, in eval mode.
    patch_size: int
        Reconstructed patch side length in pixels.
    batch_size: int
        Patches per gradient batch. Each patch's gradient is scaled by its
        batch's size over the number of patches, as upstream does, so this
        changes the optimisation.
    chunk_size: int or None
        Patches reconstructed and scored per forward/backward pass; only
        memory and speed depend on it. Defaults to ``batch_size``.
    gradient_weights: torch.Tensor or None
        ``(n,)`` per-patch gradient scale. Defaults to each patch's batch size
        over the number of patches; `prune_patches` keeps the original values.
    """

    images: torch.Tensor
    pixel_spacing: float
    positions: torch.Tensor
    model: MisalignmentScorer
    patch_size: int = 96
    batch_size: int = 16
    chunk_size: int | None = None
    gradient_weights: torch.Tensor | None = None

    def patch_gradient_weights(self) -> torch.Tensor:
        """``(n,)`` per-patch gradient scale (see ``gradient_weights``)."""
        if self.gradient_weights is not None:
            return self.gradient_weights
        n = len(self.positions)
        sizes = torch.tensor(
            [min(self.batch_size, n - s) for s in range(0, n, self.batch_size)]
        )
        return sizes.repeat_interleave(sizes).float() / n


def normalise_patches(patches: torch.Tensor) -> torch.Tensor:
    """Per patch: mean 0, (unbiased) std 1, as in ``optimize_global``."""
    mean = patches.mean(dim=(-3, -2, -1), keepdim=True)
    std = patches.std(dim=(-3, -2, -1), keepdim=True)
    return (patches - mean) / std.clamp(min=1e-6)


def reconstruct_patches(
    tilt_series: TiltSeries, problem: ScoringProblem, positions: torch.Tensor
) -> torch.Tensor:
    return reconstruct_subvolume(
        tilt_series,
        positions,
        problem.patch_size,
        images=problem.images,
        preprocess=False,
        edge_taper=0,
        **RECONSTRUCTION_KWARGS,
    )


def evaluate(
    tilt_series: TiltSeries, problem: ScoringProblem, backward: bool = True
) -> float:
    """Precision-weighted mean patch score; accumulates gradients if asked.

    Mirrors the closure of MissAlignment's ``_optimize_shifts_inner``:
    patches are processed in batches; for each batch the scores ``s`` and
    precisions ``p = exp(log_precision)`` (detached, unclipped) give
    ``sum(s * p)``, and ``sum(s * p) * batch / n_patches`` is backpropagated.
    The returned value is ``sum(s * p) / sum(p)`` over all patches.

    The backpropagated quantity is therefore not the gradient of the returned
    value (it is ``~sum(p)`` times larger, and reweighted per batch); this is
    kept as upstream has it, because it changes LBFGS's strong-Wolfe line
    search.

    Parameters
    ----------
    tilt_series: TiltSeries
        The alignment to score; its ``pixel_spacing`` is set to the problem's.
    problem: ScoringProblem
        Images, patch positions and network.
    backward: bool
        Accumulate gradients into the alignment parameters.

    Returns
    -------
    loss: float
        The precision-weighted mean score over all patches.
    """
    return _evaluate(tilt_series, problem, backward)[0]


def _evaluate(
    tilt_series: TiltSeries, problem: ScoringProblem, backward: bool = True
) -> tuple[float, float]:
    """`evaluate`'s loss, and the factor that makes its gradient the loss's own.

    The factor is exact when all batches have the same size.
    """
    tilt_series.pixel_spacing = problem.pixel_spacing
    positions = problem.positions
    weights = problem.patch_gradient_weights().to(positions.device)
    chunk = problem.chunk_size or problem.batch_size
    weighted, precision = 0.0, 0.0
    for start in range(0, len(positions), chunk):
        part = slice(start, start + chunk)
        with torch.set_grad_enabled(backward):
            patches = normalise_patches(
                reconstruct_patches(tilt_series, problem, positions[part])
            )
            scores, log_precisions = problem.model(patches[:, None])
            p = log_precisions.exp().detach()
            weighted_scores = scores * p
            if backward:
                (weighted_scores * weights[part]).sum().backward()
        weighted += weighted_scores.sum().item()
        precision += p.sum().item()
    if precision <= 0:
        raise ValueError(
            f"total precision is {precision}; the network output is broken"
        )
    return weighted / precision, 1.0 / (precision * weights.mean().item())


def patch_scores(
    tilt_series: TiltSeries, problem: ScoringProblem
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores and log precisions of every patch, without gradients.

    Parameters
    ----------
    tilt_series: TiltSeries
        The alignment to score; its ``pixel_spacing`` is set to the problem's.
    problem: ScoringProblem
        Images, patch positions and network.

    Returns
    -------
    scores: torch.Tensor
        ``(n,)`` score per patch (lower is better aligned).
    log_precisions: torch.Tensor
        ``(n,)`` log precision per patch.
    """
    tilt_series.pixel_spacing = problem.pixel_spacing
    scores, log_precisions = [], []
    chunk = problem.chunk_size or problem.batch_size
    with torch.no_grad():
        for start in range(0, len(problem.positions), chunk):
            batch = problem.positions[start : start + chunk]
            patches = normalise_patches(
                reconstruct_patches(tilt_series, problem, batch)
            )
            s, lp = problem.model(patches[:, None])
            scores.append(s)
            log_precisions.append(lp)
    return torch.cat(scores), torch.cat(log_precisions)


def prune_patches(
    tilt_series: TiltSeries, problem: ScoringProblem, precision_kept: float
) -> ScoringProblem:
    """The problem restricted to the patches that carry most of the precision.

    Patches are scored once through ``tilt_series``; the most precise are kept
    until they hold at least ``precision_kept`` of the total precision. Low
    precision marks patches with little sample in them (empty ice, vacuum),
    which barely move the precision-weighted loss. Kept patches keep their
    original gradient weights, so the gradient is the full one minus the
    dropped patches' terms.

    Parameters
    ----------
    tilt_series: TiltSeries
        The alignment to score the patches through.
    problem: ScoringProblem
        The full problem.
    precision_kept: float
        Fraction of the total precision to keep, in ``(0, 1]``; 1 keeps all.

    Returns
    -------
    problem: ScoringProblem
        A problem with the kept patches, in their original order.
    """
    if not 0 < precision_kept <= 1:
        raise ValueError(f"precision_kept must be in (0, 1], got {precision_kept}")
    weights = problem.patch_gradient_weights()
    if precision_kept == 1:
        return replace(problem, gradient_weights=weights)
    _, log_precisions = patch_scores(tilt_series, problem)
    p = log_precisions.cpu().double().exp()  # MPS has no float64
    order = p.argsort(descending=True)
    cumulative = p[order].cumsum(0) / p.sum()
    n_keep = int((cumulative < precision_kept).sum()) + 1
    keep = order[: min(n_keep, len(order))].sort().values
    return replace(
        problem,
        positions=problem.positions[keep.to(problem.positions.device)],
        gradient_weights=weights[keep],
    )


def select_sample_patches(
    problem: ScoringProblem,
    sample_mask: torch.Tensor,
    volume_shape: tuple[float, float, float],
    min_sample_fraction: float,
) -> ScoringProblem:
    """The problem restricted to patches that a sample mask says hold sample.

    A patch is kept if at least ``min_sample_fraction`` of its box is sample
    (`patch_sample_fractions`). Kept patches keep their original gradient
    weights, as in `prune_patches`.

    Parameters
    ----------
    problem: ScoringProblem
        The full problem.
    sample_mask: torch.Tensor
        ``(d, h, w)`` values in ``[0, 1]`` (1 = sample) covering
        ``volume_shape``, at any pixel spacing.
    volume_shape: tuple[float, float, float]
        ``(d, h, w)`` extent in Å the mask and patch grid cover.
    min_sample_fraction: float
        Smallest fraction of a patch's box that must be sample.

    Returns
    -------
    problem: ScoringProblem
        A problem with the kept patches, in their original order.
    """
    fractions = patch_sample_fractions(
        sample_mask,
        volume_shape,
        problem.positions,
        problem.patch_size * problem.pixel_spacing,
    )
    keep = (fractions >= min_sample_fraction).nonzero()[:, 0]
    if len(keep) == 0:
        raise ValueError(
            f"no patch has a sample fraction of at least {min_sample_fraction} "
            f"(largest {fractions.max().item():.3f}); check the mask's frame"
        )
    weights = problem.patch_gradient_weights().to(problem.positions.device)
    return replace(
        problem, positions=problem.positions[keep], gradient_weights=weights[keep]
    )
