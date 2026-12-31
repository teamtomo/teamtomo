"""Refine a tilt-series alignment by minimising a learned misalignment score."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch_estimate_tomogram_misalignment import (
    MisalignmentScorer,
    load_pretrained_model,
)

from torch_tsa_minimize_learned_misalignment._geometry import patch_positions
from torch_tsa_minimize_learned_misalignment._images import (
    crop_for_downsampling,
    fourier_downsample,
    preprocess_images,
)
from torch_tsa_minimize_learned_misalignment._objective import (
    ScoringProblem,
    prune_patches,
    select_sample_patches,
)
from torch_tsa_minimize_learned_misalignment._optimize import (
    CurvatureMemory,
    optimize_global,
    optimize_movement_grid,
    resample_movement_nodes,
    run_anchoring,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch_cryo_image_models import TiltSeries

BASE_PIXEL_SPACING = 10.0
PIXEL_SPACING_TOLERANCE = 0.05
FAST_GRID_MAX_EVAL = 15  # evaluations per movement-grid step with ``fast``


@dataclass(frozen=True)
class Step:
    """One step of the alignment schedule.

    Attributes
    ----------
    iteration: int
        Which pretrained network scores this step (1-8).
    downsample: int
        Integer downsampling of the 10 Å/px images (pixel spacing
        ``10 * downsample`` Å).
    mode: str or tuple[int, int]
        ``"anchoring"``, ``"global"``, or ``(gh, gw)`` for a per-tilt movement
        grid with that many nodes.
    """

    iteration: int
    downsample: int
    mode: str | tuple[int, int]


# miss_alignment.pretrained.PRETRAINED_ITERATION_SETTINGS
PRETRAINED_SCHEDULE: tuple[Step, ...] = (
    Step(1, 3, "anchoring"),
    Step(2, 2, "anchoring"),
    Step(3, 1, "global"),
    Step(4, 1, "global"),
    Step(5, 1, (3, 3)),
    Step(6, 1, (3, 3)),
    Step(7, 1, (3, 3)),
    Step(8, 1, (3, 3)),
)


@dataclass
class LearnedMisalignmentResult:
    """Result of `minimize_learned_misalignment`.

    Attributes
    ----------
    tilt_series: TiltSeries
        The refined alignment (a new series; the input is not modified). Its
        ``local_shifts_2d`` holds the movement grid, if the schedule had one.
    movement_nodes: torch.Tensor or None
        ``(n_tilts, 2, gh, gw)`` movement node values in Å (x, y channels);
        ``None`` if no grid step ran.
    losses: list[list[float]]
        Every loss evaluated in each step, in schedule order.
    schedule: tuple[Step, ...]
        The schedule that was run.
    """

    tilt_series: TiltSeries
    movement_nodes: torch.Tensor | None
    losses: list[list[float]] = field(default_factory=list)
    schedule: tuple[Step, ...] = PRETRAINED_SCHEDULE


def minimize_learned_misalignment(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    sample_thickness: float,
    schedule: tuple[Step, ...] = PRETRAINED_SCHEDULE,
    patch_size: int = 96,
    patch_overlap: float = 0.1,
    batch_size: int = 16,
    initial_reliable_fraction: float = 0.5,
    chunk_size: int | None = None,
    precision_kept: float = 1.0,
    lbfgs_options: dict | None = None,
    anchoring_tilts_per_round: int = 1,
    fast: bool = False,
    sample_mask: torch.Tensor | None = None,
    min_sample_fraction: float = 0.1,
    models: dict[int, MisalignmentScorer] | None = None,
    device: torch.device | str | None = None,
    callback: Callable[[int, Step, TiltSeries, list[float]], None] | None = None,
) -> LearnedMisalignmentResult:
    """Refine a tilt-series alignment with MissAlignment's learned score.

    Runs MissAlignment's alignment schedule (by default the one the easymode
    pretrained networks were trained for): at each step, tilt images are
    downsampled and preprocessed, patches covering the tomogram are
    reconstructed through the current alignment, each patch is scored by that
    step's network, and the precision-weighted mean score is minimised with
    LBFGS by gradient descent through the reconstruction.

    Parameters
    ----------
    tilt_series: TiltSeries
        Initial alignment. Its ``pixel_spacing`` describes ``images``.
    images: torch.Tensor
        ``(n_tilts, h, w)`` raw tilt images matching ``tilt_series`` 1:1, at
        10 Å/px (the networks' downsample-1 pixel spacing).
    sample_thickness: float
        Extent of the tomogram along z, in Å; with the image field of view it
        sets where patches are placed.
    schedule: tuple[Step, ...]
        The steps to run.
    patch_size, patch_overlap, batch_size: int, float, int
        Patch side length (px), fractional overlap between patches, and
        patches per backward pass (MissAlignment: 96, 0.1, 16).
    initial_reliable_fraction: float
        Fraction of central tilts trusted at the start of anchoring.
    chunk_size: int or None
        Patches per forward/backward pass, for memory and speed only (the
        gradient batches stay ``batch_size``). Defaults to ``batch_size``.
    precision_kept: float
        Before each optimisation, keep only the patches holding this fraction
        of the total precision (`prune_patches`). 1 (the default, as
        upstream) keeps every patch.
    lbfgs_options: dict or None
        Extra `torch.optim.LBFGS` arguments for every optimisation, e.g.
        ``{"max_eval": 15}``. ``None`` keeps upstream's defaults.
    anchoring_tilts_per_round: int
        Tilts per side added to the trusted set per anchoring round
        (upstream: 1).
    fast: bool
        Fewer loss evaluations in the ``"global"`` and movement-grid steps: a
        longer first LBFGS step, a stop once the loss stalls, LBFGS curvature
        kept between grid steps, and 15 evaluations per grid step (unless
        ``lbfgs_options`` sets ``max_eval``). Anchoring steps are unchanged,
        because shortening them led to a different final alignment. ``False``
        (the default) optimises as upstream does.
    sample_mask: torch.Tensor or None
        ``(d, h, w)`` map in ``[0, 1]`` (1 = sample) over the tomogram that
        ``sample_thickness`` and the image field of view define, at any pixel
        spacing, in the frame of ``tilt_series`` (e.g. a segmentation of a
        tomogram reconstructed with it). Patches with less than
        ``min_sample_fraction`` of their box (the part inside that tomogram)
        marked as sample are not used.
        ``None`` (the default) uses every patch.
    min_sample_fraction: float
        See ``sample_mask``.
    models: dict[int, MisalignmentScorer] or None
        Networks by iteration; missing ones are loaded with
        `torch_estimate_tomogram_misalignment.load_pretrained_model`.
    device: torch.device or str or None
        Where to compute; defaults to the images' device.
    callback: callable or None
        Called as ``callback(step_index, step, tilt_series, losses)`` after
        each step.

    Returns
    -------
    result: LearnedMisalignmentResult
    """
    if images.ndim != 3 or len(images) != len(tilt_series.tilt_angles):
        raise ValueError(
            f"images must be (n_tilts, h, w) with n_tilts = "
            f"{len(tilt_series.tilt_angles)}, got shape {tuple(images.shape)}"
        )
    pixel_spacing = tilt_series.pixel_spacing
    if abs(pixel_spacing - BASE_PIXEL_SPACING) > PIXEL_SPACING_TOLERANCE:
        raise ValueError(
            f"images must be at {BASE_PIXEL_SPACING} Å/px (the pretrained "
            f"networks' downsample-1 spacing), got {pixel_spacing} Å/px; "
            "Fourier-rescale them first (e.g. torch_fourier_rescale)"
        )
    device = images.device if device is None else torch.device(device)
    models = dict(models or {})

    tilt_series = tilt_series.copy()
    tilt_series.to(device)
    base_local_shifts = tilt_series.local_shifts_2d
    h, w = images.shape[-2:]
    image_shape = (h * pixel_spacing, w * pixel_spacing)
    volume_shape = (float(sample_thickness), *image_shape)
    movement_nodes: torch.Tensor | None = None
    all_losses: list[list[float]] = []
    grid_memory: CurvatureMemory | None = None

    for index, step in enumerate(schedule):
        if step.iteration not in models:
            models[step.iteration] = load_pretrained_model(step.iteration)
        model = models[step.iteration].to(device).eval().requires_grad_(False)

        stack = fourier_downsample(
            crop_for_downsampling(images.to(device).float(), step.downsample),
            step.downsample,
        )
        spacing = pixel_spacing * step.downsample
        problem = ScoringProblem(
            images=preprocess_images(stack, patch_size=patch_size),
            pixel_spacing=spacing,
            positions=patch_positions(
                volume_shape, spacing, patch_size, patch_overlap
            ).to(device),
            model=model,
            patch_size=patch_size,
            batch_size=batch_size,
            chunk_size=chunk_size,
        )
        if sample_mask is not None:
            problem = select_sample_patches(
                problem, sample_mask, volume_shape, min_sample_fraction
            )

        memory = CurvatureMemory() if fast and step.mode == "global" else None

        def optimize(
            ts: TiltSeries,
            problem: ScoringProblem = problem,
            memory: CurvatureMemory | None = memory,
        ) -> tuple[TiltSeries, list[float]]:
            pruned = prune_patches(ts, problem, precision_kept)
            return optimize_global(ts, pruned, lbfgs_options, memory)

        if step.mode == "global":
            tilt_series, losses = optimize(tilt_series)
        elif step.mode == "anchoring":
            tilt_series, losses = run_anchoring(
                tilt_series,
                optimize,
                initial_reliable_fraction,
                anchoring_tilts_per_round,
            )
        elif isinstance(step.mode, tuple) and len(step.mode) == 2:
            grid_options = lbfgs_options
            if fast:
                grid_options = {"max_eval": FAST_GRID_MAX_EVAL} | (lbfgs_options or {})
                same_grid = movement_nodes is not None and (
                    tuple(movement_nodes.shape[-2:]) == tuple(step.mode)
                )
                if grid_memory is None or not same_grid:
                    grid_memory = CurvatureMemory()
            movement_nodes = resample_movement_nodes(
                movement_nodes, step.mode, len(tilt_series.tilt_angles)
            ).to(device)
            tilt_series, movement_nodes, losses = optimize_movement_grid(
                tilt_series,
                prune_patches(tilt_series, problem, precision_kept),
                movement_nodes,
                image_shape,
                base_local_shifts,
                grid_options,
                grid_memory,
            )
        else:
            raise ValueError(f"unknown alignment mode {step.mode!r}")

        tilt_series.pixel_spacing = pixel_spacing
        all_losses.append(losses)
        if callback is not None:
            callback(index, step, tilt_series, losses)

    return LearnedMisalignmentResult(
        tilt_series=tilt_series,
        movement_nodes=movement_nodes,
        losses=all_losses,
        schedule=tuple(schedule),
    )
