"""Noise2Noise training on pairs of independently noisy images or volumes."""

import math
from collections.abc import Callable, Sequence
from typing import Literal

import torch
import torch.nn.functional as F

from torch_denoise._sampling import (
    _as_image_list,
    _joint_mean_std,
    _Region,
    _sample_patch_pairs,
    _split_regions,
)
from torch_denoise.config import Noise2NoiseConfig
from torch_denoise.model import Noise2NoiseModel
from torch_denoise.unet import UNet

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
        `config.validation_fraction` is 0.
    """
    return _train_noise2noise(
        images_a, images_b, ndim=2, config=config, device=device, callback=callback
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
        `config.validation_fraction` is 0.
    """
    return _train_noise2noise(
        volumes_a, volumes_b, ndim=3, config=config, device=device, callback=callback
    )


def _train_noise2noise(
    images_a: torch.Tensor | Sequence[torch.Tensor],
    images_b: torch.Tensor | Sequence[torch.Tensor],
    ndim: Literal[2, 3],
    config: Noise2NoiseConfig | None,
    device: torch.device | str | None,
    callback: TrainingCallback | None,
) -> Noise2NoiseModel:
    config = config if config is not None else Noise2NoiseConfig()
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
    training_device = torch.device(device) if device is not None else halves_a[0].device

    mean, std = _joint_mean_std(halves_a + halves_b)
    training_regions, validation_regions = _split_regions(
        [tuple(a.shape) for a in halves_a],
        patch_sidelength=config.patch_sidelength,
        validation_fraction=config.validation_fraction,
    )
    generator = torch.Generator().manual_seed(config.seed)

    def sample(
        regions: Sequence[_Region], n_patches: int, augment: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, targets = _sample_patch_pairs(
            halves_a,
            halves_b,
            regions,
            patch_sidelength=config.patch_sidelength,
            n_patches=n_patches,
            generator=generator,
            augment=augment,
        )
        inputs = (inputs.to(training_device, torch.float32) - mean) / std
        targets = (targets.to(training_device, torch.float32) - mean) / std
        return inputs, targets

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        network = UNet(
            ndim=ndim,
            depth=config.depth,
            base_channels=config.base_channels,
            residual=config.residual,
        )
    network.to(training_device)
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    validation_set = (
        sample(validation_regions, config.n_validation_patches, augment=False)
        if validation_regions
        else None
    )

    best_validation_loss = math.inf
    best_state = None
    running_loss = torch.zeros((), device=training_device)
    n_running = 0
    for step in range(1, config.n_steps + 1):
        network.train()
        inputs, targets = sample(training_regions, config.batch_size, augment=True)
        with torch.autocast(
            training_device.type, dtype=torch.bfloat16, enabled=config.mixed_precision
        ):
            predictions = network(inputs)
        loss = F.mse_loss(predictions.float(), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running_loss += loss.detach()
        n_running += 1

        if step % config.validation_interval == 0 or step == config.n_steps:
            training_loss = float(running_loss) / n_running
            running_loss.zero_()
            n_running = 0
            validation_loss = None
            if validation_set is not None:
                validation_loss = _evaluate(
                    network, *validation_set, config=config, device=training_device
                )
                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    best_state = {
                        name: value.detach().clone()
                        for name, value in network.state_dict().items()
                    }
            if callback is not None:
                callback(step, training_loss, validation_loss)

    if best_state is not None:
        network.load_state_dict(best_state)
    network.eval()
    return Noise2NoiseModel(network=network, config=config, mean=mean, std=std)


def _evaluate(
    network: UNet,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    config: Noise2NoiseConfig,
    device: torch.device,
) -> float:
    """Mean squared error of the network over a fixed set of patch pairs."""
    network.eval()
    total = 0.0
    with (
        torch.no_grad(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=config.mixed_precision
        ),
    ):
        for start in range(0, len(inputs), config.batch_size):
            batch = slice(start, start + config.batch_size)
            predictions = network(inputs[batch]).float()
            total += float(F.mse_loss(predictions, targets[batch], reduction="sum"))
    return total / targets.numel()
