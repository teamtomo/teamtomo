"""The learned misalignment objective: reconstruct patches, score, weight."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch_reconstruct_tomogram import reconstruct_subvolume

if TYPE_CHECKING:
    from torch_estimate_tomogram_misalignment import MisalignmentScorer
    from torch_tilt_series import TiltSeries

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
        Patches reconstructed and scored per backward pass.
    """

    images: torch.Tensor
    pixel_spacing: float
    positions: torch.Tensor
    model: MisalignmentScorer
    patch_size: int = 96
    batch_size: int = 16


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
    tilt_series.pixel_spacing = problem.pixel_spacing
    positions = problem.positions
    n = len(positions)
    weighted, precision = 0.0, 0.0
    for start in range(0, n, problem.batch_size):
        batch = positions[start : start + problem.batch_size]
        with torch.set_grad_enabled(backward):
            patches = normalise_patches(
                reconstruct_patches(tilt_series, problem, batch)
            )
            scores, log_precisions = problem.model(patches[:, None])
            p = log_precisions.exp().detach()
            batch_weighted = (scores * p).sum()
            if backward:
                (batch_weighted * (len(batch) / n)).backward()
        weighted += batch_weighted.item()
        precision += p.sum().item()
    if precision <= 0:
        raise ValueError(
            f"total precision is {precision}; the network output is broken"
        )
    return weighted / precision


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
    with torch.no_grad():
        for start in range(0, len(problem.positions), problem.batch_size):
            batch = problem.positions[start : start + problem.batch_size]
            patches = normalise_patches(
                reconstruct_patches(tilt_series, problem, batch)
            )
            s, lp = problem.model(patches[:, None])
            scores.append(s)
            log_precisions.append(lp)
    return torch.cat(scores), torch.cat(log_precisions)
