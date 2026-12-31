"""Training on pairs of independently noisy images or volumes."""

import copy
import functools
import math
from collections.abc import Callable, Sequence
from typing import Literal

import torch
import torch.nn.functional as F

from torch_noise2noise._sampling import (
    PatchPairs,
    _as_image_list,
    _joint_mean_std,
    _Region,
    _sample_patch_pairs,
    _split_regions,
)
from torch_noise2noise.config import Noise2NoiseConfig
from torch_noise2noise.model import Noise2NoiseModel
from torch_noise2noise.unet import UNet, _move_unet, _run_unet

TrainingCallback = Callable[[int, float, float | None], None]
Predictor = Callable[[torch.Tensor], torch.Tensor]
LossFunction = Callable[[Predictor, PatchPairs, torch.Generator], torch.Tensor]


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
    return train_network(
        images_a,
        images_b,
        ndim=2,
        loss_function=_noise2noise_loss,
        config=config if config is not None else Noise2NoiseConfig(),
        device=device,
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
    return train_network(
        volumes_a,
        volumes_b,
        ndim=3,
        loss_function=_noise2noise_loss,
        config=config if config is not None else Noise2NoiseConfig(),
        device=device,
        callback=callback,
    )


def train_network(
    images_a: torch.Tensor | Sequence[torch.Tensor],
    images_b: torch.Tensor | Sequence[torch.Tensor],
    ndim: Literal[2, 3],
    loss_function: LossFunction,
    config: Noise2NoiseConfig,
    device: torch.device | str | None = None,
    callback: TrainingCallback | None = None,
) -> Noise2NoiseModel:
    """Train a network on two independently noisy halves with a loss of your own.

    This is what `train_noise2noise_2d` and `train_noise2noise_3d` do with the mean
    squared error between the prediction from one half and the other half. Use it for
    methods which build on Noise2Noise.

    Parameters
    ----------
    images_a : torch.Tensor | Sequence[torch.Tensor]
        `(..., h, w)` image(s) or `(..., d, h, w)` volume(s) from the first half, or a
        sequence of them.
    images_b : torch.Tensor | Sequence[torch.Tensor]
        Matching image(s) or volume(s) from the second half.
    ndim : Literal[2, 3]
        Number of spatial dimensions.
    loss_function : Callable[[Predictor, PatchPairs, torch.Generator], torch.Tensor]
        Called with the network, a batch of normalized patch pairs and a generator for
        random choices; returns a scalar. The network maps `(b, 1, *patch_shape)`
        patches to patches of the same shape. Patches of volumes are only flipped in
        ways which keep a missing wedge from tilts around y in place;
        `PatchPairs.orientations` says how.
    config : Noise2NoiseConfig
        Network and training options.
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
    halves_a, halves_b = _as_paired_images(images_a, images_b, ndim=ndim)
    device = torch.device(device) if device is not None else halves_a[0].device
    mean, std = _joint_mean_std(halves_a + halves_b)
    training_regions, validation_regions = _split_regions(
        [tuple(a.shape) for a in halves_a],
        patch_sidelength=config.patch_sidelength,
        validation_fraction=config.validation_fraction,
    )
    generator = torch.Generator().manual_seed(config.seed)

    def sample(regions: Sequence[_Region], n_patches: int, augment: bool) -> PatchPairs:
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
            ndim=ndim,
            depth=config.depth,
            base_channels=config.base_channels,
            residual=config.residual,
        )
    _move_unet(network, device)
    averaged = copy.deepcopy(network).eval()
    predict, predict_averaged = (
        functools.partial(_run_unet, unet, mixed_precision=config.mixed_precision)
        for unet in (network, averaged)
    )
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
        loss = loss_function(predict, pairs, generator)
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
                    predict_averaged, validation_set, loss_function, config=config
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


def _noise2noise_loss(
    predict: Predictor, pairs: PatchPairs, generator: torch.Generator
) -> torch.Tensor:
    """Mean squared error between the prediction from one half and the other half."""
    return F.mse_loss(predict(pairs.inputs), pairs.targets)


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
    predict: Predictor,
    validation_set: PatchPairs,
    loss_function: LossFunction,
    config: Noise2NoiseConfig,
) -> float:
    """Mean loss over a fixed set of patch pairs, with the same random choices."""
    generator = torch.Generator().manual_seed(config.seed)
    n_patches = len(validation_set.inputs)
    total = 0.0
    with torch.no_grad():
        for start in range(0, n_patches, config.batch_size):
            batch = PatchPairs(
                *(field[start : start + config.batch_size] for field in validation_set)
            )
            loss = loss_function(predict, batch, generator)
            total += float(loss) * len(batch.inputs)
    return total / n_patches
