"""Expectation-maximisation of the classes of particles, and optionally their poses."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch_fourier_shell_correlation import fourier_shell_correlation
from torch_grid_utils import fftfreq_norm
from ttts_particle_averaging import ParticleAverage
from ttts_refine_particle_poses import prepare_reference

from .likelihood import class_log_likelihoods, noise_spectra, shells, whiten_batch
from .poses import ClassPoses, PoseSearch, search_class_poses

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .batches import ParticleBatch

# a class is not updated with particles that almost certainly are not in it
NEGLIGIBLE = 1e-3
SMALLEST_FSC = 0.02


@dataclass(frozen=True)
class Classification:
    """Particles sorted into classes.

    Attributes
    ----------
    responsibilities : torch.Tensor
        `(n, k)` probability that each particle belongs to each class.
    maps : torch.Tensor
        `(k, b, b, b)` filtered map of each class, at the resolution of the images.
    fsc : torch.Tensor
        `(k, b // 2 + 1)` FSC between the two halves of each class. The halves share
        their assignments, so it guides the filter and overstates the resolution.
    class_weights : torch.Tensor
        `(k,)` share of the particles in each class.
    noise : dict[int, torch.Tensor]
        `(t, b // 2 + 1)` noise variance of the tilt images of each series.
    history : list[dict[str, float]]
        For each iteration the mean log-likelihood per particle, and `changed`, the
        share of particles whose most likely class changed.
    poses : ClassPoses
        Pose of every particle in every class. Without a pose search, the poses that
        the images were extracted at.
    """

    responsibilities: torch.Tensor
    maps: torch.Tensor
    fsc: torch.Tensor
    class_weights: torch.Tensor
    noise: dict[int, torch.Tensor]
    history: list[dict[str, float]]
    poses: ClassPoses

    @property
    def classes(self) -> torch.Tensor:
        """`(n,)` most likely class of each particle."""
        return self.responsibilities.argmax(dim=1)


def random_responsibilities(
    n: int, k: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Assign `n` particles to `k` classes of equal size at random.

    Parameters
    ----------
    n : int
        Number of particles.
    k : int
        Number of classes.
    generator : torch.Generator | None
        Source of the random numbers. Another seed gives another start.
    """
    order = torch.randperm(n, generator=generator)
    return torch.nn.functional.one_hot(order % k, k).float()


def classify_particles(
    batches: Sequence[ParticleBatch],
    responsibilities: torch.Tensor,
    solvent_mask: torch.Tensor,
    focus_mask: torch.Tensor | None = None,
    iterations: int = 25,
    tolerance: float = 0.002,
    folds: int = 4,
    pose_searches: Sequence[PoseSearch] = (),
    device: torch.device | str | None = None,
) -> Classification:
    """Sort particles into classes, at fixed poses or refining them for every class.

    Every iteration averages the particles into one map per class, weighted by the
    probability that they belong to it, and updates these probabilities from how well
    each map predicts the tilt images. The noise spectrum of every tilt image and the
    sizes of the classes are estimated along the way.

    The result depends on the start. Run a few starts and keep the one with the highest
    log-likelihood.

    Parameters
    ----------
    batches : Sequence[ParticleBatch]
        All particles. They may live on another device than the work is done on.
    responsibilities : torch.Tensor
        `(n, k)` starting probabilities, such as `random_responsibilities`.
    solvent_mask : torch.Tensor
        `(b, b, b)` soft mask around the whole particle, with the box of the images.
    focus_mask : torch.Tensor | None
        `(b, b, b)` soft mask of a region of interest. Outside it all classes share one
        map, so only differences inside it can separate particles.
    iterations : int
        Most iterations to run.
    tolerance : float
        Stop when fewer than this share of the particles change class.
    folds : int
        An even number of parts to split the particles into. Each part is compared with
        averages of the other parts. The noise of a particle in an average agrees with
        its own images, which would keep it in the class it started in.
    pose_searches : Sequence[PoseSearch]
        Poses to try around the current ones, for every particle in every class: the
        first search in the first iteration, and so on, repeating the last. Without
        any, all poses stay as they are. Start from the responsibilities of a
        classification with fixed poses, which is much faster.
    device : torch.device | str | None
        Where to work. The device of `solvent_mask` by default.
    """
    device = torch.device(device) if device is not None else solvent_mask.device
    solvent_mask = solvent_mask.to(device)
    responsibilities = responsibilities.to(device)
    n, k = responsibilities.shape
    noise: dict[int, torch.Tensor] = {}
    history: list[dict[str, float]] = []
    poses = ClassPoses.starting(batches, n, k)
    moving = poses if pose_searches else None
    # at random, since the order of the particles may mean something
    generator = torch.Generator().manual_seed(0)
    fold_of = (torch.randperm(n, generator=generator) % folds).to(device)
    differ = solvent_mask if focus_mask is None else focus_mask.to(solvent_mask)
    parts = average_classes(
        batches, responsibilities, noise, solvent_mask, fold_of, moving
    )
    for step in range(iterations):
        search = pose_searches[min(step, len(pose_searches) - 1)] if moving else None
        maps = class_references(parts, differ, solvent_mask)
        references = [[prepare_reference(m) for m in fold] for fold in maps]
        prior = responsibilities.mean(dim=0).clamp(min=1e-6).log()
        updated = torch.zeros_like(responsibilities)
        evidence = 0.0
        residuals: dict[int, list[torch.Tensor]] = {}
        for batch in batches:
            batch = batch.to(device)
            variance = noise.get(batch.series)
            if variance is not None:
                batch = whiten_batch(batch, variance)
            for fold in range(folds):
                some = batch[(fold_of[batch.index] == fold).nonzero()[:, 0]]
                if not len(some):
                    continue
                value, residual = _compare(some, references[fold], poses, search)
                posterior = torch.softmax(value + prior, dim=1)
                updated[some.index] = posterior
                evidence += _evidence(some, value + prior, variance)
                _add_residuals(residuals, some, residual, posterior)
        changed = (updated.argmax(1) != responsibilities.argmax(1)).float().mean()
        responsibilities = updated
        for series, (power, count) in residuals.items():
            scale = noise_spectra(power, count)
            noise[series] = scale * noise[series] if series in noise else scale
        parts = average_classes(
            batches, responsibilities, noise, solvent_mask, fold_of, moving
        )
        history.append({"log_likelihood": evidence / n, "changed": float(changed)})
        if changed < tolerance and len(history) > max(2, len(pose_searches)):
            break
    maps, fsc = class_maps(parts, solvent_mask)
    return Classification(
        responsibilities, maps, fsc, responsibilities.mean(dim=0), noise, history, poses
    )  # fmt: skip


def average_classes(
    batches: Sequence[ParticleBatch],
    responsibilities: torch.Tensor,
    noise: dict[int, torch.Tensor],
    solvent_mask: torch.Tensor,
    fold_of: torch.Tensor,
    poses: ClassPoses | None = None,
) -> list[list[ParticleAverage]]:
    """Add up the particles of each class and fold; `fold_of` is `(n,)`."""
    k, box = responsibilities.shape[1], batches[0].images.box
    device, folds = solvent_mask.device, int(fold_of.max()) + 1
    parts = [[ParticleAverage(box, device) for _ in range(folds)] for _ in range(k)]
    for batch in batches:
        batch = batch.to(device)
        if batch.series in noise:
            batch = whiten_batch(batch, noise[batch.series])
        for c in range(k):
            share = responsibilities[batch.index, c]
            here = batch if poses is None else poses.apply(batch, c)
            for fold in range(folds):
                mine = (share > NEGLIGIBLE) & (fold_of[batch.index] == fold)
                index = mine.nonzero()[:, 0]
                if len(index):
                    _insert(parts[c][fold], here, index, share[index])
    return parts


def class_maps(
    parts: list[list[ParticleAverage]], solvent_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average each class by itself, filtered by the FSC of its even and odd folds.

    Returns
    -------
    maps, fsc : tuple[torch.Tensor, torch.Tensor]
        `(k, b, b, b)` masked maps and `(k, b // 2 + 1)` FSC curves.
    """
    maps, curves = [], []
    for some in parts:
        fsc = _fsc(*(_add(some[half::2]).solve() * solvent_mask for half in (0, 1)))
        maps.append(_add(some).solve(_of_sum(fsc)) * solvent_mask)
        curves.append(fsc)
    return torch.stack(maps), torch.stack(curves)


def class_references(
    parts: list[list[ParticleAverage]], mask: torch.Tensor, solvent_mask: torch.Tensor
) -> torch.Tensor:
    """Maps to compare each fold with: averages of the other folds.

    The map of a class is the average of all particles plus a difference, which is
    filtered by how well it agrees between the halves of the class. A class is thus
    pulled towards the average of everything, not towards zero, as far as its particles
    do not show that it differs. Filtering each class by itself instead would give
    small classes weaker and noisier maps, which predict every particle worse: the
    largest class would take all particles.

    Parameters
    ----------
    parts : list[list[ParticleAverage]]
        For each class and fold, from `average_classes`.
    mask : torch.Tensor
        `(b, b, b)` region where classes may differ.
    solvent_mask : torch.Tensor
        `(b, b, b)` region of the whole particle.

    Returns
    -------
    torch.Tensor
        `(folds, k, b, b, b)` maps.
    """
    folds = len(parts[0])
    whole = [_add([some[f] for some in parts]) for f in range(folds)]
    fsc = _fsc(*(_add(whole[half::2]).solve() * solvent_mask for half in (0, 1)))
    curves = []
    for some in parts:
        halves = [
            _difference(_add(some[h::2]), _add(whole[h::2]), fsc).solve() * mask
            for h in (0, 1)
        ]
        # at least a little: differences start small, and must be able to grow
        curves.append(_of_sum(_fsc(*halves)).clamp(min=SMALLEST_FSC))
    out = []
    for fold in range(folds):
        rest = [f for f in range(folds) if f != fold]
        everything = _add([whole[f] for f in rest])
        shared = everything.solve(_of_sum(fsc)) * solvent_mask
        out.append(
            torch.stack(
                [
                    shared
                    + _difference(
                        _add([some[f] for f in rest]), everything, _of_sum(fsc)
                    ).solve(curve)
                    * mask
                    for some, curve in zip(parts, curves, strict=True)
                ]
            )
        )
    return torch.stack(out)


def _difference(
    average: ParticleAverage, everything: ParticleAverage, fsc: torch.Tensor
) -> ParticleAverage:
    """What a class adds to the average of everything, as an average to be solved."""
    out = ParticleAverage(average.box, average.data.device)
    out.weights = average.weights
    out.data = average.data - average.weights * _solve_fourier(everything, fsc)
    return out


def _solve_fourier(average: ParticleAverage, fsc: torch.Tensor) -> torch.Tensor:
    """Transform of `ParticleAverage.solve`, before gridding correction."""
    n = average.weights.shape[0]
    frequency = fftfreq_norm((n,) * 3, rfft=True, device=average.weights.device)
    shell = (frequency * average.box).round().long().clamp(max=average.box // 2)
    index = shell.flatten().cpu()
    size = average.box // 2 + 1
    total = torch.bincount(index, average.weights.flatten().cpu().double(), size)
    mean = (total / torch.bincount(index, minlength=size)).float().to(fsc.device)
    f = fsc.clamp(1e-3, 0.999)
    prior = (mean * (1 - f) / f)[shell]
    return average.data / (average.weights + prior).clamp(min=1e-12)


def _fsc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    fsc = fourier_shell_correlation(a.cpu(), b.cpu())
    return torch.nan_to_num(fsc).clamp(min=0).to(a.device)


def _of_sum(fsc: torch.Tensor) -> torch.Tensor:
    """FSC with a perfect map, squared, of the sum of two halves with this FSC."""
    return 2 * fsc / (1 + fsc)


def _add(parts: list[ParticleAverage]) -> ParticleAverage:
    total = ParticleAverage(parts[0].box, parts[0].data.device)
    for part in parts:
        total.data += part.data
        total.weights += part.weights
    return total


def _compare(
    batch: ParticleBatch,
    references: list[torch.Tensor],
    poses: ClassPoses,
    search: PoseSearch | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-likelihoods `(n, k)` and squared residuals, `class_log_likelihoods`."""
    if search is None:
        return class_log_likelihoods(batch, references)
    marginal, residuals = [], []
    for c, reference in enumerate(references):
        value = search_class_poses(batch, reference, poses, c, search)
        best = class_log_likelihoods(poses.apply(batch, c), [reference])
        marginal.append(value)
        residuals.append(best[1])
    # the search leaves out the power of the data, the same for all classes
    power = batch.images.dft.abs().square() * 2.0
    power[..., 0] /= 2.0
    constant = -0.5 * power.sum(dim=(1, 2, 3))
    value = torch.stack(marginal, dim=1) + constant[:, None]
    return value, torch.cat(residuals, dim=1)


def _insert(
    average: ParticleAverage,
    batch: ParticleBatch,
    mine: torch.Tensor,
    share: torch.Tensor,
) -> None:
    root = share.sqrt()
    images = batch.images[mine]
    images = replace(images, dft=images.dft * root[:, None, None, None])
    average.insert(images, batch.rotations[mine], batch.tilt_scale * root[:, None])


def _evidence(
    batch: ParticleBatch, value: torch.Tensor, variance: torch.Tensor | None
) -> float:
    """Log-likelihood of the batch, with the part that depends on the noise variance."""
    total = float(torch.logsumexp(value, dim=1).sum())
    if variance is None:
        return total
    seen = batch.images.transfer.abs() > 0
    weights = torch.full((seen.shape[-1],), 2.0, device=seen.device)
    weights[0] = 1.0
    logs = variance.log()[:, shells(batch.images.box, seen.device)]
    return total - 0.5 * float((seen * logs * weights).sum())


def _add_residuals(
    totals: dict[int, list[torch.Tensor]],
    batch: ParticleBatch,
    residual: torch.Tensor,
    posterior: torch.Tensor,
) -> None:
    seen = (batch.images.transfer.abs() > 0).float()
    expected = (residual * posterior[:, :, None, None, None]).sum(dim=1)
    parts = [(expected * seen).sum(dim=0), seen.sum(dim=0)]
    old = totals.get(batch.series)
    totals[batch.series] = (
        parts if old is None else [a + b for a, b in zip(old, parts, strict=True)]
    )
