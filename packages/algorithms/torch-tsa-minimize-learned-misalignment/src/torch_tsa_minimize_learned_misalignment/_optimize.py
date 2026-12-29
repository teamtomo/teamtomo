"""MissAlignment's optimisation modes on a teamtomo TiltSeries.

Ports of ``miss_alignment.alignment.optimize_global.optimize_shifts`` (modes
"global" and a per-tilt 2D movement grid) and
``miss_alignment.alignment.optimize_iterative.run_iterative_anchoring``.
Each optimisation is one call of ``torch.optim.LBFGS.step`` with the
strong-Wolfe line search and default settings (up to 20 iterations,
25 evaluations), as upstream.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from torch_tsa_minimize_learned_misalignment._geometry import (
    MovementGrid,
    _cardinal_basis,
    recentre,
)
from torch_tsa_minimize_learned_misalignment._objective import ScoringProblem, evaluate

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch_cryo_image_models import TiltSeries

MAX_RETRIES = 3


class AlignmentNanError(RuntimeError):
    """NaN in the parameters or the loss during an optimisation."""


def _lbfgs_step(
    parameters: list[torch.Tensor],
    loss_fn: Callable[[], float],
    lbfgs_options: dict | None = None,
) -> list[float]:
    """One LBFGS step; returns every loss the closure evaluated.

    ``lbfgs_options`` are extra `torch.optim.LBFGS` arguments (e.g.
    ``max_eval``, ``tolerance_change``); upstream uses the defaults.
    """
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    optimiser = torch.optim.LBFGS(
        parameters, line_search_fn="strong_wolfe", **(lbfgs_options or {})
    )
    losses: list[float] = []

    def closure() -> float:
        optimiser.zero_grad()
        if any(torch.isnan(p).any() for p in parameters):
            raise AlignmentNanError("NaN in alignment parameters")
        loss = loss_fn()
        if math.isnan(loss):
            raise AlignmentNanError("loss is NaN")
        losses.append(loss)
        return loss

    try:
        optimiser.step(closure)
    finally:
        torch.set_float32_matmul_precision(previous)
    return losses


def optimize_global(
    tilt_series: TiltSeries,
    problem: ScoringProblem,
    lbfgs_options: dict | None = None,
) -> tuple[TiltSeries, list[float]]:
    """Optimise one 2D translation per tilt, in place.

    The translations are refined from their current values, then the zero tilt
    is recentred (`recentre`). On repeated NaN failure the series is left
    unchanged and the losses are ``[inf]``.

    Parameters
    ----------
    tilt_series: TiltSeries
        The alignment to refine; modified in place.
    problem: ScoringProblem
        Images, patch positions and network.
    lbfgs_options: dict or None
        Extra `torch.optim.LBFGS` arguments; ``None`` keeps upstream's defaults.

    Returns
    -------
    tilt_series: TiltSeries
        The same series, refined.
    losses: list[float]
        Every loss the line search evaluated.
    """
    before = tilt_series.sample_translations.detach().clone()
    for _ in range(MAX_RETRIES):
        delta = torch.zeros_like(before, requires_grad=True)

        def loss_fn(delta=delta) -> float:
            tilt_series.sample_translations = before + delta
            return evaluate(tilt_series, problem)

        try:
            losses = _lbfgs_step([delta], loss_fn, lbfgs_options)
        except AlignmentNanError:
            tilt_series.sample_translations = before.clone()
            continue
        tilt_series.sample_translations = before + delta.detach()
        recentre(tilt_series, before)
        return tilt_series, losses
    tilt_series.sample_translations = before
    return tilt_series, [float("inf")]


def resample_movement_nodes(
    nodes: torch.Tensor | None, shape: tuple[int, int], n_tilts: int
) -> torch.Tensor:
    """Movement node values resampled onto a ``shape`` lattice.

    Returns ``(n_tilts, 2, *shape)``: the existing grid evaluated at the new
    nodes, or zeros if there is none.
    """
    if nodes is None:
        return torch.zeros(n_tilts, 2, *shape)
    if tuple(nodes.shape[-2:]) == tuple(shape):
        return nodes.detach().clone()
    gh, gw = nodes.shape[-2:]
    by = _cardinal_basis(torch.linspace(0, 1, shape[0]), gh)  # (h', gh)
    bx = _cardinal_basis(torch.linspace(0, 1, shape[1]), gw)  # (w', gw)
    return torch.einsum("ai,bj,tcij->tcab", by, bx, nodes.detach())


def optimize_movement_grid(
    tilt_series: TiltSeries,
    problem: ScoringProblem,
    nodes: torch.Tensor,
    image_shape: tuple[float, float],
    base_local_shifts: Callable | None = None,
    lbfgs_options: dict | None = None,
) -> tuple[TiltSeries, torch.Tensor, list[float]]:
    """Optimise per-tilt movement-grid node values, in place.

    ``tilt_series.local_shifts_2d`` becomes a `MovementGrid` with the
    refined nodes on top of ``base_local_shifts``. On repeated NaN failure the
    nodes are returned unchanged and the losses are ``[inf]``.

    Parameters
    ----------
    tilt_series: TiltSeries
        The alignment to refine; modified in place.
    problem: ScoringProblem
        Images, patch positions and network.
    nodes: torch.Tensor
        ``(n_tilts, 2, gh, gw)`` starting node values (x, y) in Å.
    image_shape: tuple[float, float]
        ``(h, w)`` image extent in Å, which the lattice spans.
    base_local_shifts: callable or None
        Existing ``local_shifts_2d`` to keep under the movement grid.
    lbfgs_options: dict or None
        Extra `torch.optim.LBFGS` arguments; ``None`` keeps upstream's defaults.

    Returns
    -------
    tilt_series: TiltSeries
        The same series, with the refined movement grid.
    nodes: torch.Tensor
        The refined node values.
    losses: list[float]
        Every loss the line search evaluated.
    """
    start = nodes.detach().clone()
    for _ in range(MAX_RETRIES):
        leaf = start.clone().requires_grad_(True)
        tilt_series.local_shifts_2d = MovementGrid(leaf, image_shape, base_local_shifts)
        try:
            losses = _lbfgs_step(
                [leaf], lambda: evaluate(tilt_series, problem), lbfgs_options
            )
        except AlignmentNanError:
            continue
        refined = leaf.detach()
        tilt_series.local_shifts_2d = MovementGrid(
            refined, image_shape, base_local_shifts
        )
        return tilt_series, refined, losses
    tilt_series.local_shifts_2d = MovementGrid(start, image_shape, base_local_shifts)
    return tilt_series, start, [float("inf")]


def run_anchoring(
    tilt_series: TiltSeries,
    optimize_fn: Callable[[TiltSeries], tuple[TiltSeries, list[float]]],
    initial_reliable_fraction: float = 0.5,
    tilts_per_round: int = 1,
) -> tuple[TiltSeries, list[float]]:
    """Global optimisation with progressively widened tilt anchoring.

    Port of ``run_iterative_anchoring``. Only the central
    ``initial_reliable_fraction`` of tilts (by angle) are trusted at first.
    Before each optimisation the chain of relative translations of the
    untrusted (high) tilts towards the centre is stored; after it, the
    untrusted tilts are re-hung from the outermost trusted tilt with those
    relative offsets, so they follow its movement without being pulled into
    local minima. ``tilts_per_round`` more tilts per side (upstream: 1) are
    trusted each round, then a final
    optimisation runs with every tilt free. A round whose last evaluated loss
    is not below the best so far is reverted to the best translations (the
    anchoring is still applied).

    Parameters
    ----------
    tilt_series: TiltSeries
        The alignment to refine.
    optimize_fn: callable
        One global optimisation, ``optimize_fn(tilt_series) -> (tilt_series,
        losses)``, e.g. `optimize_global` with a fixed problem.
    initial_reliable_fraction: float
        Fraction of tilts, nearest to zero tilt, trusted in the first round.
    tilts_per_round: int
        Tilts per side added to the trusted set each round.

    Returns
    -------
    tilt_series: TiltSeries
        The refined series.
    losses: list[float]
        Losses of the rounds that were kept, in order.
    """
    n = len(tilt_series.tilt_angles)
    order = torch.argsort(tilt_series.tilt_angles).tolist()
    n_reliable = max(1, min(int(n * initial_reliable_fraction), n))
    per_side = (n - n_reliable) // 2

    all_losses: list[float] = []
    best = math.inf
    best_translations = tilt_series.sample_translations.detach().clone()

    while per_side > 0:
        t = tilt_series.sample_translations.detach()
        neg = [(t[order[i]] - t[order[i + 1]]).clone() for i in range(per_side)]
        pos_start = n - per_side
        pos = [(t[order[i]] - t[order[i - 1]]).clone() for i in range(pos_start, n)]

        tilt_series, losses = optimize_fn(tilt_series)
        if losses[-1] >= best:
            tilt_series.sample_translations = best_translations.clone()
        else:
            best = losses[-1]
            best_translations = tilt_series.sample_translations.detach().clone()
            all_losses.extend(losses)

        t = tilt_series.sample_translations.detach().clone()
        for i in range(per_side - 1, -1, -1):
            t[order[i]] = t[order[i + 1]] + neg[i]
        for k, i in enumerate(range(pos_start, n)):
            t[order[i]] = t[order[i - 1]] + pos[k]
        tilt_series.sample_translations = t
        per_side = max(0, per_side - tilts_per_round)

    tilt_series, losses = optimize_fn(tilt_series)
    if losses[-1] >= best:
        tilt_series.sample_translations = best_translations
    else:
        all_losses.extend(losses)
    return tilt_series, all_losses
