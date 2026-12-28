"""Training on pairs of independently noisy images or volumes."""

import copy
import math
from collections.abc import Callable, Sequence
from typing import Literal, cast

import torch

from torch_denoise._losses import (
    _LossFunction,
    _MissingWedgeLoss,
    _noise2noise_loss,
)
from torch_denoise._sampling import (
    _as_image_list,
    _joint_mean_std,
    _PatchPairs,
    _Region,
    _sample_patch_pairs,
    _split_regions,
)
from torch_denoise.config import MissingWedgeConfig, Noise2NoiseConfig, TomogramCTF
from torch_denoise.model import Noise2NoiseModel
from torch_denoise.unet import UNet, _move_unet

TrainingCallback = Callable[[int, float, float | None], None]


def train_noise2noise_2d(
    images_a: torch.Tensor | Sequence[torch.Tensor],
    images_b: torch.Tensor | Sequence[torch.Tensor],
    config: Noise2NoiseConfig | None = None,
    device: torch.device | str | None = None,
    callback: TrainingCallback | None = None,
) -> Noise2NoiseModel:
    """Train a 2D denoising network on two independently noisy halves of images.

    The halves are typically sums of the odd and even frames of motion-corrected
    movies. The network learns to predict one half from the other, which removes
    noise that is independent between the halves.

    Parameters
    ----------
    images_a : torch.Tensor | Sequence[torch.Tensor]
        `(..., h, w)` image(s) from the first half, or a sequence of them.
    images_b : torch.Tensor | Sequence[torch.Tensor]
        Matching image(s) from the second half.
    config : Noise2NoiseConfig | None
        Network and training options. Defaults to `Noise2NoiseConfig()`.
    device : torch.device | str | None
        Device to train on. Defaults to the device of the first image. The images
        can stay on the CPU while training on a GPU.
    callback : Callable[[int, float, float | None], None] | None
        Called every `config.validation_interval` steps with the step, the mean
        training loss since the last call and the validation loss (`None` without
        validation).

    Returns
    -------
    model : Noise2NoiseModel
        The network with the lowest validation loss, or the final network if
        `config.validation_fraction` is 0. Its weights are averaged over recent steps,
        see `config.averaging_decay`.
    """
    config = config if config is not None else Noise2NoiseConfig()
    halves_a, halves_b = _as_paired_images(images_a, images_b, ndim=2)
    return _train(
        halves_a,
        halves_b,
        loss_function=_noise2noise_loss(config.mixed_precision),
        config=config,
        device=_training_device(device, halves_a),
        callback=callback,
    )


def train_noise2noise_3d(
    volumes_a: torch.Tensor | Sequence[torch.Tensor],
    volumes_b: torch.Tensor | Sequence[torch.Tensor],
    config: Noise2NoiseConfig | None = None,
    device: torch.device | str | None = None,
    callback: TrainingCallback | None = None,
) -> Noise2NoiseModel:
    """Train a 3D denoising network on two independently noisy halves of volumes.

    The halves are typically tomograms reconstructed from the odd and even frame
    sums of each tilt. The network learns to predict one half from the other,
    which removes noise that is independent between the halves.

    Parameters
    ----------
    volumes_a : torch.Tensor | Sequence[torch.Tensor]
        `(..., d, h, w)` volume(s) from the first half, or a sequence of them.
    volumes_b : torch.Tensor | Sequence[torch.Tensor]
        Matching volume(s) from the second half.
    config : Noise2NoiseConfig | None
        Network and training options. Defaults to `Noise2NoiseConfig()`.
    device : torch.device | str | None
        Device to train on. Defaults to the device of the first volume. The
        volumes can stay on the CPU while training on a GPU.
    callback : Callable[[int, float, float | None], None] | None
        Called every `config.validation_interval` steps with the step, the mean
        training loss since the last call and the validation loss (`None` without
        validation).

    Returns
    -------
    model : Noise2NoiseModel
        The network with the lowest validation loss, or the final network if
        `config.validation_fraction` is 0. Its weights are averaged over recent steps,
        see `config.averaging_decay`.
    """
    config = config if config is not None else Noise2NoiseConfig()
    halves_a, halves_b = _as_paired_images(volumes_a, volumes_b, ndim=3)
    return _train(
        halves_a,
        halves_b,
        loss_function=_noise2noise_loss(config.mixed_precision),
        config=config,
        device=_training_device(device, halves_a),
        callback=callback,
    )


def train_missing_wedge_3d(
    volumes_a: torch.Tensor | Sequence[torch.Tensor],
    volumes_b: torch.Tensor | Sequence[torch.Tensor],
    tilt_range: tuple[float, float] | Sequence[tuple[float, float]],
    config: MissingWedgeConfig | None = None,
    device: torch.device | str | None = None,
    callback: TrainingCallback | None = None,
    ctf: TomogramCTF | Sequence[TomogramCTF] | None = None,
) -> Noise2NoiseModel:
    """Train a 3D network to denoise tomograms and fill their missing wedge.

    The network learns to predict one half from the other as in
    `train_noise2noise_3d`. As in IsoNet2, it does so on patches it has filled itself
    and which are then rotated, so that measured frequencies end up in the wedge,
    where they are removed from the input but known in the target.

    Given the CTF of the tomograms, the network also learns to correct it.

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
    config : MissingWedgeConfig | None
        Network and training options. Defaults to `MissingWedgeConfig()`.
    device : torch.device | str | None
        Device to train on. Defaults to the device of the first volume. The
        volumes can stay on the CPU while training on a GPU.
    callback : Callable[[int, float, float | None], None] | None
        Called every `config.validation_interval` steps with the step, the mean
        training loss since the last call and the validation loss (`None` without
        validation).
    ctf : TomogramCTF | Sequence[TomogramCTF] | None
        CTF to correct: one for all tomograms or one per tomogram. Defaults to leaving
        the CTF in place.

    Returns
    -------
    model : Noise2NoiseModel
        The network with the lowest validation loss, or the final network if
        `config.validation_fraction` is 0. Its weights are averaged over recent steps,
        see `config.averaging_decay`. Apply it with `fill_missing_wedge_3d`.
    """
    config = config if config is not None else MissingWedgeConfig()
    halves_a, halves_b = _as_paired_images(volumes_a, volumes_b, ndim=3)
    training_device = _training_device(device, halves_a)
    model = _train(
        halves_a,
        halves_b,
        loss_function=_MissingWedgeLoss(
            _tilt_range_per_volume(tilt_range, n_volumes=len(halves_a)),
            config=config,
            device=training_device,
            ctfs=_ctf_per_volume(ctf, n_volumes=len(halves_a)),
        ),
        config=config,
        device=training_device,
        callback=callback,
    )
    model.corrects_ctf = ctf is not None
    return model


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
    ctf: TomogramCTF | Sequence[TomogramCTF] | None, n_volumes: int
) -> list[TomogramCTF] | None:
    if ctf is None:
        return None
    ctfs = [ctf] * n_volumes if isinstance(ctf, TomogramCTF) else list(ctf)
    if len(ctfs) != n_volumes:
        raise ValueError(
            f"expected one CTF or one for each of the {n_volumes} volumes, got "
            f"{len(ctfs)}."
        )
    return ctfs


def _as_paired_images(
    images_a: torch.Tensor | Sequence[torch.Tensor],
    images_b: torch.Tensor | Sequence[torch.Tensor],
    ndim: Literal[2, 3],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Flatten both halves into lists of images and check that they match."""
    halves_a = _as_image_list(images_a, ndim=ndim)
    halves_b = _as_image_list(images_b, ndim=ndim)
    if len(halves_a) != len(halves_b):
        raise ValueError(
            f"got {len(halves_a)} images in the first half and {len(halves_b)} in "
            "the second."
        )
    for a, b in zip(halves_a, halves_b, strict=True):
        if a.shape != b.shape:
            raise ValueError(
                f"paired images must have the same shape, got {tuple(a.shape)} "
                f"and {tuple(b.shape)}."
            )
    return halves_a, halves_b


def _training_device(
    device: torch.device | str | None, images: list[torch.Tensor]
) -> torch.device:
    return torch.device(device) if device is not None else images[0].device


def _train(
    halves_a: list[torch.Tensor],
    halves_b: list[torch.Tensor],
    loss_function: _LossFunction,
    config: Noise2NoiseConfig,
    device: torch.device,
    callback: TrainingCallback | None,
) -> Noise2NoiseModel:
    mean, std = _joint_mean_std(halves_a + halves_b)
    training_regions, validation_regions = _split_regions(
        [tuple(a.shape) for a in halves_a],
        patch_sidelength=config.patch_sidelength,
        validation_fraction=config.validation_fraction,
    )
    generator = torch.Generator().manual_seed(config.seed)

    def sample(
        regions: Sequence[_Region], n_patches: int, augment: bool
    ) -> _PatchPairs:
        pairs = _sample_patch_pairs(
            halves_a,
            halves_b,
            regions,
            patch_sidelength=config.patch_sidelength,
            n_patches=n_patches,
            generator=generator,
            augment=augment,
            device=device,
        )
        return pairs._replace(
            inputs=(pairs.inputs.float() - mean) / std,
            targets=(pairs.targets.float() - mean) / std,
        )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        network = UNet(
            ndim=cast("Literal[2, 3]", halves_a[0].ndim),
            depth=config.depth,
            base_channels=config.base_channels,
            residual=config.residual,
        )
    _move_unet(network, device)
    averaged = copy.deepcopy(network).eval()
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    validation_set = (
        sample(validation_regions, config.n_validation_patches, augment=False)
        if validation_regions
        else None
    )

    best_validation_loss = math.inf
    best_state = None
    running_loss = torch.zeros((), device=device)
    n_running = 0
    for step in range(1, config.n_steps + 1):
        pairs = sample(training_regions, config.batch_size, augment=True)
        loss = loss_function(network, pairs, generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        _update_average(averaged, network, step, decay=config.averaging_decay)
        running_loss += loss.detach()
        n_running += 1

        if step % config.validation_interval == 0 or step == config.n_steps:
            training_loss = float(running_loss) / n_running
            running_loss.zero_()
            n_running = 0
            validation_loss = None
            if validation_set is not None:
                validation_loss = _evaluate(
                    averaged, validation_set, loss_function, config=config
                )
                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    best_state = {
                        name: value.detach().clone()
                        for name, value in averaged.state_dict().items()
                    }
            if callback is not None:
                callback(step, training_loss, validation_loss)

    if best_state is not None:
        averaged.load_state_dict(best_state)
    return Noise2NoiseModel(network=averaged, config=config, mean=mean, std=std)


@torch.no_grad()
def _update_average(averaged: UNet, network: UNet, step: int, decay: float) -> None:
    """Update a running average of the weights after a training step, counted from 1.

    The decay builds up over the first steps, so that the average forgets the random
    weights training starts from.
    """
    decay = min(decay, step / (step + 10))
    for average, current in zip(
        averaged.parameters(), network.parameters(), strict=True
    ):
        average.lerp_(current, 1 - decay)


def _evaluate(
    network: UNet,
    validation_set: _PatchPairs,
    loss_function: _LossFunction,
    config: Noise2NoiseConfig,
) -> float:
    """Mean loss over a fixed set of patch pairs, with the same random choices."""
    network.eval()
    generator = torch.Generator().manual_seed(config.seed)
    n_patches = len(validation_set.inputs)
    total = 0.0
    with torch.no_grad():
        for start in range(0, n_patches, config.batch_size):
            batch = _PatchPairs(
                *(field[start : start + config.batch_size] for field in validation_set)
            )
            loss = loss_function(network, batch, generator)
            total += float(loss) * len(batch.inputs)
    return total / n_patches
