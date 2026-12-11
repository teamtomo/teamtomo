"""Estimate how well a tilt series was aligned, from a tomogram or a local patch.

:func:`estimate_tomogram_misalignment` reproduces ``easymode score`` (https://github.com/mgflast/easymode,
``easymode/score/inference.py``): the tomogram is resampled to 10 Å/px, the
central 96-slice slab is cut into overlapping ``96^3`` patches, each patch is
scored by the MissAlignment network, and the patch scores are averaged with
weights given by the network's own precision (confidence) for each patch.
:func:`estimate_patch_misalignment` scores one local patch at any pixel spacing.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

from torch_estimate_tomogram_misalignment._fetch import fetch_weights
from torch_estimate_tomogram_misalignment._load import load_model
from torch_estimate_tomogram_misalignment._preprocess import (
    MODEL_PIXEL_SPACING,
    central_crop,
    central_slab,
    normalize_patches,
    pad_to_min_size,
    patch_starts,
    resample_to_model_spacing,
)
from torch_estimate_tomogram_misalignment._registry import (
    DEFAULT_ITERATION,
    ITERATIONS,
)
from torch_estimate_tomogram_misalignment.model import PATCH_SIZE, MisalignmentScorer

# axis flips used for test-time augmentation; the networks were trained with
# random flips of all three axes, so each of these is in distribution
TTA_FLIPS: tuple[tuple[int, ...], ...] = (
    (),
    (-1,),
    (-2,),
    (-2, -1),
    (-3,),
    (-3, -1),
    (-3, -2),
    (-3, -2, -1),
)
LOG_PRECISION_CLIP = 20.0


@dataclass
class TomogramMisalignmentEstimate:
    """Result of :func:`estimate_tomogram_misalignment`.

    Attributes
    ----------
    score: float
        Precision-weighted mean of the patch scores. Lower means better
        aligned. The scale is arbitrary (the network is trained only to rank
        reconstructions), so compare scores between reconstructions of the
        same or similar data scored with the same ``iteration``.
    spread: float
        Precision-weighted standard deviation of the patch scores.
    n_patches: int
        Number of patches scored.
    effective_patches: float
        ``sum(p)^2 / sum(p^2)`` for patch precisions ``p``: how many patches
        effectively contribute to the weighted mean.
    patch_centers: torch.Tensor
        ``(n_patches, 3)`` patch centres, as (z, y, x) voxel coordinates of the
        input tomogram.
    patch_scores: torch.Tensor
        ``(n_patches,)`` score of each patch.
    patch_log_precisions: torch.Tensor
        ``(n_patches,)`` log precision of each patch.
    iteration: int | None
        Which pretrained network produced the scores (``None`` for a
        user-supplied model).
    """

    score: float
    spread: float
    n_patches: int
    effective_patches: float
    patch_centers: torch.Tensor
    patch_scores: torch.Tensor
    patch_log_precisions: torch.Tensor
    iteration: int | None


@dataclass
class PatchMisalignmentEstimate:
    """Result of :func:`estimate_patch_misalignment`.

    Attributes
    ----------
    score: torch.Tensor
        0-dim tensor: the patch's alignment penalty (lower = better aligned).
        Differentiable with respect to the input patch.
    log_precision: torch.Tensor
        0-dim tensor: the network's log confidence in ``score``.
    iteration: int | None
        Which pretrained network produced the score (``None`` for a
        user-supplied model).
    """

    score: torch.Tensor
    log_precision: torch.Tensor
    iteration: int | None


@functools.cache
def _cached_model(iteration: int) -> MisalignmentScorer:
    return load_model(fetch_weights(), iteration)


def load_pretrained_model(iteration: int = DEFAULT_ITERATION) -> MisalignmentScorer:
    """Download (once) and load one of the pretrained networks.

    Parameters
    ----------
    iteration: int
        Which of the eight checkpoints to load (1-8). Checkpoint ``k`` is the
        one MissAlignment applies in step ``k`` of its alignment schedule;
        checkpoints 3-8 run at 10 Å/px, 1 and 2 at 30 and 20 Å/px.

    Returns
    -------
    model: MisalignmentScorer
        A new copy of the network on the CPU, in eval mode, with gradients
        disabled for its parameters.
    """
    if iteration not in ITERATIONS:
        raise ValueError(f"iteration must be one of {list(ITERATIONS)}")
    model = MisalignmentScorer()
    model.load_state_dict(_cached_model(iteration).state_dict())
    return model.eval().requires_grad_(False)


def _score_batch(
    patches: torch.Tensor, model: MisalignmentScorer, tta: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score ``(n, d, h, w)`` normalised patches, averaging over ``tta`` flips."""
    if not 1 <= tta <= len(TTA_FLIPS):
        raise ValueError(f"tta must be between 1 and {len(TTA_FLIPS)}")
    x = patches[:, None]
    scores, log_precisions = zip(
        *(model(x.flip(dims) if dims else x) for dims in TTA_FLIPS[:tta]), strict=True
    )
    return torch.stack(scores).mean(0), torch.stack(log_precisions).mean(0)


@torch.no_grad()
def score_patches(
    patches: torch.Tensor,
    model: MisalignmentScorer,
    tta: int = 1,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score normalised patches, optionally averaging over axis flips.

    Parameters
    ----------
    patches: torch.Tensor
        ``(n, d, h, w)`` patches, each normalised to zero mean and unit std.
    model: MisalignmentScorer
        The network, on the device of ``patches``.
    tta: int
        Number of flip combinations to average over (1-8); 1 means no
        test-time augmentation, as in easymode.
    batch_size: int
        Patches per forward pass.

    Returns
    -------
    scores: torch.Tensor
        ``(n,)`` scores.
    log_precisions: torch.Tensor
        ``(n,)`` log precisions.
    """
    scores, log_precisions = [], []
    for start in range(0, patches.shape[0], batch_size):
        s, lp = _score_batch(patches[start : start + batch_size], model, tta)
        scores.append(s)
        log_precisions.append(lp)
    return torch.cat(scores), torch.cat(log_precisions)


def estimate_tomogram_misalignment(
    tomogram: torch.Tensor,
    pixel_spacing: float,
    iteration: int = DEFAULT_ITERATION,
    tta: int = 1,
    batch_size: int = 16,
    device: torch.device | str | None = None,
    model: MisalignmentScorer | None = None,
) -> TomogramMisalignmentEstimate:
    """Estimate the tilt-series misalignment of a tomogram (lower = better).

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram, as reconstructed (not denoised or filtered).
    pixel_spacing: float
        Pixel spacing of the tomogram in Å. It is resampled to 10 Å/px.
    iteration: int
        Which pretrained network to use (1-8); see
        :func:`load_pretrained_model`. Ignored if ``model`` is given.
    tta: int
        Number of axis-flip combinations to average each patch over (1-8).
        easymode uses 1.
    batch_size: int
        Patches per forward pass.
    device: torch.device | str | None
        Where to compute; defaults to the tomogram's device.
    model: MisalignmentScorer | None
        A network to use instead of a pretrained one.

    Returns
    -------
    estimate: TomogramMisalignmentEstimate
        The weighted tomogram score, its spread, and per-patch results.
    """
    if tomogram.ndim != 3:
        raise ValueError(
            f"expected a (d, h, w) tomogram, got shape {tuple(tomogram.shape)}"
        )
    if pixel_spacing <= 0:
        raise ValueError("pixel_spacing must be positive")
    device = tomogram.device if device is None else torch.device(device)
    used_iteration = iteration if model is None else None
    if model is None:
        model = load_pretrained_model(iteration)
    model = model.to(device).eval()

    volume, scale = resample_to_model_spacing(tomogram.to(device), pixel_spacing)
    volume, z0 = central_slab(volume, PATCH_SIZE)
    volume = pad_to_min_size(volume, PATCH_SIZE)

    ys = patch_starts(volume.shape[1], PATCH_SIZE)
    xs = patch_starts(volume.shape[2], PATCH_SIZE)
    patches = torch.stack(
        [volume[:, y : y + PATCH_SIZE, x : x + PATCH_SIZE] for y in ys for x in xs]
    )
    half = PATCH_SIZE // 2
    centers = torch.tensor(
        [(z0 + half, y + half, x + half) for y in ys for x in xs], dtype=torch.float64
    ) * torch.tensor(scale, dtype=torch.float64)

    scores, log_precisions = score_patches(
        normalize_patches(patches), model, tta=tta, batch_size=batch_size
    )
    scores, log_precisions = scores.double().cpu(), log_precisions.double().cpu()
    precision = log_precisions.clamp(-LOG_PRECISION_CLIP, LOG_PRECISION_CLIP).exp()
    weights = precision / precision.sum()
    mean = (weights * scores).sum()
    spread = (weights * (scores - mean) ** 2).sum().sqrt()
    effective = precision.sum() ** 2 / (precision**2).sum()
    return TomogramMisalignmentEstimate(
        score=float(mean),
        spread=float(spread),
        n_patches=len(scores),
        effective_patches=float(effective),
        patch_centers=centers,
        patch_scores=scores.float(),
        patch_log_precisions=log_precisions.float(),
        iteration=used_iteration,
    )


def estimate_patch_misalignment(
    patch: torch.Tensor,
    pixel_spacing: float,
    iteration: int = DEFAULT_ITERATION,
    tta: int = 1,
    device: torch.device | str | None = None,
    model: MisalignmentScorer | None = None,
) -> PatchMisalignmentEstimate:
    """Estimate the tilt-series misalignment of one local patch (lower = better).

    The patch is resampled to 10 Å/px as in
    :func:`estimate_tomogram_misalignment`, its central ``96^3`` voxels are
    kept (axes shorter than 96 are reflect-padded at the far end), and it is
    normalised and scored. The network therefore sees the central 960 Å cube;
    pass a patch of about that size (e.g. 96 px at 10 Å, 192 px at 5 Å).

    Unlike the tomogram function this does not disable autograd: the score is
    differentiable with respect to ``patch`` (e.g. to optimise an alignment
    through a differentiable reconstruction, as MissAlignment does).

    Parameters
    ----------
    patch: torch.Tensor
        ``(d, h, w)`` reconstructed subvolume.
    pixel_spacing: float
        Its pixel spacing in Å.
    iteration: int
        Which pretrained network to use (1-8); see
        :func:`load_pretrained_model`. Ignored if ``model`` is given.
    tta: int
        Number of axis-flip combinations to average over (1-8).
    device: torch.device | str | None
        Where to compute; defaults to the patch's device.
    model: MisalignmentScorer | None
        A network to use instead of a pretrained one.

    Returns
    -------
    estimate: PatchMisalignmentEstimate
        The patch score and log precision, as 0-dim tensors.
    """
    if patch.ndim != 3:
        raise ValueError(f"expected a (d, h, w) patch, got shape {tuple(patch.shape)}")
    if pixel_spacing <= 0:
        raise ValueError("pixel_spacing must be positive")
    device = patch.device if device is None else torch.device(device)
    used_iteration = iteration if model is None else None
    if model is None:
        model = load_pretrained_model(iteration)
    model = model.to(device).eval()

    volume, _ = resample_to_model_spacing(patch.to(device), pixel_spacing)
    volume = pad_to_min_size(central_crop(volume, PATCH_SIZE), PATCH_SIZE)
    score, log_precision = _score_batch(normalize_patches(volume[None]), model, tta)
    return PatchMisalignmentEstimate(
        score=score[0], log_precision=log_precision[0], iteration=used_iteration
    )


__all__ = [
    "MODEL_PIXEL_SPACING",
    "PatchMisalignmentEstimate",
    "TomogramMisalignmentEstimate",
    "estimate_patch_misalignment",
    "estimate_tomogram_misalignment",
    "load_pretrained_model",
    "score_patches",
]
