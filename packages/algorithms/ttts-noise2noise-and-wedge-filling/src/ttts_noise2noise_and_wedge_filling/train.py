"""Training on pairs of independently noisy tomograms."""

import math
from collections.abc import Sequence

import torch
from torch_cryo_image_models import TiltSeries
from torch_noise2noise import train_network
from torch_noise2noise.train import TrainingCallback

from ttts_noise2noise_and_wedge_filling._loss import _MissingWedgeLoss
from ttts_noise2noise_and_wedge_filling.config import MissingWedgeConfig
from ttts_noise2noise_and_wedge_filling.model import MissingWedgeModel


def train_missing_wedge_3d(
    volumes_a: torch.Tensor | Sequence[torch.Tensor],
    volumes_b: torch.Tensor | Sequence[torch.Tensor],
    tilt_series: TiltSeries | Sequence[TiltSeries],
    pixel_spacing: float,
    *,
    phase_flipped: bool,
    config: MissingWedgeConfig | None = None,
    device: torch.device | str | None = None,
    callback: TrainingCallback | None = None,
) -> MissingWedgeModel:
    """Train a network to denoise tomograms, fill their wedge and correct their CTF.

    The network learns to predict one half from the other as in
    `torch_noise2noise.train_noise2noise_3d`. It does so on patches it has filled
    itself and which are then rotated, so that measured frequencies end up in the
    wedge, where they are removed from the input but known in the target. Its
    predictions are multiplied by the CTF before they are compared with the target, so
    it learns to predict the tomogram without it. The CTF is only corrected beyond its
    first peak.

    Parameters
    ----------
    volumes_a : torch.Tensor | Sequence[torch.Tensor]
        `(..., d, h, w)` tomogram(s) from the first half, or a sequence of them, with
        their missing wedge around the z axis.
    volumes_b : torch.Tensor | Sequence[torch.Tensor]
        Matching tomogram(s) from the second half.
    tilt_series : TiltSeries | Sequence[TiltSeries]
        Tilt series the tomograms were reconstructed with, one for all tomograms or one
        per tomogram. Its geometry says where the missing wedge is and its `ctf` which
        CTF to correct.
    pixel_spacing : float
        Voxel size of the tomograms in Å.
    phase_flipped : bool
        Whether the phases of the images were flipped before or during reconstruction,
        as by `torch_reconstruct_tomogram.reconstruct_tomogram` with
        `ctf_weighting=True`.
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
            _tilt_series_per_volume(tilt_series, n_volumes),
            pixel_spacing=pixel_spacing,
            phase_flipped=phase_flipped,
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


def _tilt_series_per_volume(
    tilt_series: TiltSeries | Sequence[TiltSeries], n_volumes: int
) -> list[TiltSeries]:
    if isinstance(tilt_series, TiltSeries):
        return [tilt_series] * n_volumes
    if len(tilt_series) != n_volumes:
        raise ValueError(
            f"expected one tilt series or one for each of the {n_volumes} volumes, got "
            f"{len(tilt_series)}."
        )
    return list(tilt_series)
