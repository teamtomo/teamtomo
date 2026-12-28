"""Training on pairs of independently noisy tomograms."""

import math
from collections.abc import Sequence

import torch
from torch_noise2noise_denoising import train_network
from torch_noise2noise_denoising.train import TrainingCallback

from ttts_noise2noise_and_wedge_filling._loss import _MissingWedgeLoss
from ttts_noise2noise_and_wedge_filling.config import MissingWedgeConfig, TomogramCTF
from ttts_noise2noise_and_wedge_filling.model import MissingWedgeModel


def train_missing_wedge_3d(
    volumes_a: torch.Tensor | Sequence[torch.Tensor],
    volumes_b: torch.Tensor | Sequence[torch.Tensor],
    tilt_range: tuple[float, float] | Sequence[tuple[float, float]],
    ctf: TomogramCTF | Sequence[TomogramCTF],
    config: MissingWedgeConfig | None = None,
    device: torch.device | str | None = None,
    callback: TrainingCallback | None = None,
) -> MissingWedgeModel:
    """Train a network to denoise tomograms, fill their wedge and correct their CTF.

    The network learns to predict one half from the other as in
    `torch_noise2noise_denoising.train_noise2noise_3d`. As in IsoNet2, it does so on
    patches it has filled itself and which are then rotated, so that measured
    frequencies end up in the wedge, where they are removed from the input but known in
    the target. Its predictions are multiplied by the CTF before they are compared with
    the target, so it learns to predict the tomogram without it. The CTF is only
    corrected beyond its first peak.

    Parameters
    ----------
    volumes_a : torch.Tensor | Sequence[torch.Tensor]
        `(..., d, h, w)` tomogram(s) from the first half, or a sequence of them, from
        tilts around their y axis.
    volumes_b : torch.Tensor | Sequence[torch.Tensor]
        Matching tomogram(s) from the second half.
    tilt_range : tuple[float, float] | Sequence[tuple[float, float]]
        Lowest and highest tilt angle in degrees: one pair for all tomograms or one
        per tomogram. A tilt of `angle` measures the frequencies with
        `kz / kx = tan(angle)` in the frame of the tomogram, so a tomogram which is
        flipped along z has a range of the opposite sign.
    ctf : TomogramCTF | Sequence[TomogramCTF]
        CTF to correct: one for all tomograms or one per tomogram.
    config : MissingWedgeConfig | None
        Network and training options. Defaults to `MissingWedgeConfig()`.
    device : torch.device | str | None
        Device to train on. Defaults to the device of the first volume. The
        volumes can stay on the CPU while training on a GPU.
    callback : Callable[[int, float, float | None], None] | None
        Called every `config.validation_interval` steps with the step, the mean
        training loss since the last call and the validation loss (`None` without
        validation).

    Returns
    -------
    model : MissingWedgeModel
        The network with the lowest validation loss, or the final network if
        `config.validation_fraction` is 0. Its weights are averaged over recent steps,
        see `config.averaging_decay`. Apply it with `fill_missing_wedge_3d`.
    """
    config = config if config is not None else MissingWedgeConfig()
    volumes = [volumes_a] if isinstance(volumes_a, torch.Tensor) else list(volumes_a)
    n_volumes = sum(math.prod(volume.shape[:-3]) for volume in volumes)
    device = torch.device(device) if device is not None else volumes[0].device
    model = train_network(
        volumes_a,
        volumes_b,
        ndim=3,
        loss_function=_MissingWedgeLoss(
            _tilt_range_per_volume(tilt_range, n_volumes),
            _ctf_per_volume(ctf, n_volumes),
            config=config,
            device=device,
        ),
        config=config,
        device=device,
        callback=callback,
    )
    return MissingWedgeModel(
        network=model.network, config=config, mean=model.mean, std=model.std
    )


def _tilt_range_per_volume(
    tilt_range: tuple[float, float] | Sequence[tuple[float, float]], n_volumes: int
) -> list[tuple[float, float]]:
    limits = torch.as_tensor(tilt_range, dtype=torch.float64)
    if limits.ndim == 1:
        limits = limits.expand(n_volumes, -1)
    if limits.shape != (n_volumes, 2):
        raise ValueError(
            f"expected one (lowest, highest) tilt range or one for each of the "
            f"{n_volumes} volumes, got {tilt_range}."
        )
    if torch.any(limits[:, 0] >= limits[:, 1]) or torch.any(limits.abs() > 90):
        raise ValueError(
            f"tilt ranges must be increasing and within +-90 degrees, got {tilt_range}."
        )
    return [(low, high) for low, high in limits.tolist()]


def _ctf_per_volume(
    ctf: TomogramCTF | Sequence[TomogramCTF], n_volumes: int
) -> list[TomogramCTF]:
    ctfs = [ctf] * n_volumes if isinstance(ctf, TomogramCTF) else list(ctf)
    if len(ctfs) != n_volumes:
        raise ValueError(
            f"expected one CTF or one for each of the {n_volumes} volumes, got "
            f"{len(ctfs)}."
        )
    return ctfs
