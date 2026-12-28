"""Tiled denoising of images and volumes with a trained network."""

import math
from typing import Literal, cast

import torch
from torch_grid_utils import merge_patch_grid, patch_grid

from torch_denoise.model import Noise2NoiseModel

_Shape = tuple[int, int] | tuple[int, int, int]


def denoise_image_2d(
    image: torch.Tensor,
    model: Noise2NoiseModel,
    patch_sidelength: int | None = None,
    overlap: int | None = None,
    batch_size: int = 16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Denoise image(s) with a trained 2D network.

    The image is split into overlapping patches, which are denoised in batches
    and blended back together.

    Parameters
    ----------
    image : torch.Tensor
        `(..., h, w)` image(s) to denoise.
    model : Noise2NoiseModel
        Model from `train_noise2noise_2d`.
    patch_sidelength : int | None
        Sidelength of the patches passed through the network. Must be divisible
        by `2 ** model.config.depth`. Defaults to the training patch sidelength.
    overlap : int | None
        Overlap between neighbouring patches in pixels, at most half the patch
        sidelength. Defaults to a quarter of the patch sidelength.
    batch_size : int
        Number of patches passed through the network at once.
    device : torch.device | str | None
        Device to run the network on. Defaults to the device the network is on.
        Passing a device moves the network there.

    Returns
    -------
    denoised : torch.Tensor
        `(..., h, w)` denoised image(s), on the same device as `image`.
    """
    return _denoise(
        image,
        model,
        ndim=2,
        patch_sidelength=patch_sidelength,
        overlap=overlap,
        batch_size=batch_size,
        device=device,
    )


def denoise_volume_3d(
    volume: torch.Tensor,
    model: Noise2NoiseModel,
    patch_sidelength: int | None = None,
    overlap: int | None = None,
    batch_size: int = 16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Denoise volume(s) with a trained 3D network.

    The volume is split into overlapping patches, which are denoised in batches
    and blended back together.

    Parameters
    ----------
    volume : torch.Tensor
        `(..., d, h, w)` volume(s) to denoise.
    model : Noise2NoiseModel
        Model from `train_noise2noise_3d`.
    patch_sidelength : int | None
        Sidelength of the patches passed through the network. Must be divisible
        by `2 ** model.config.depth`. Defaults to the training patch sidelength.
    overlap : int | None
        Overlap between neighbouring patches in voxels, at most half the patch
        sidelength. Defaults to a quarter of the patch sidelength.
    batch_size : int
        Number of patches passed through the network at once.
    device : torch.device | str | None
        Device to run the network on. Defaults to the device the network is on.
        Passing a device moves the network there.

    Returns
    -------
    denoised : torch.Tensor
        `(..., d, h, w)` denoised volume(s), on the same device as `volume`.
    """
    return _denoise(
        volume,
        model,
        ndim=3,
        patch_sidelength=patch_sidelength,
        overlap=overlap,
        batch_size=batch_size,
        device=device,
    )


def _denoise(
    image: torch.Tensor,
    model: Noise2NoiseModel,
    ndim: Literal[2, 3],
    patch_sidelength: int | None,
    overlap: int | None,
    batch_size: int,
    device: torch.device | str | None,
) -> torch.Tensor:
    if model.ndim != ndim:
        raise ValueError(f"model works in {model.ndim}D, not {ndim}D.")
    if image.ndim < ndim:
        raise ValueError(
            f"expected {ndim}D input, got a tensor of shape {tuple(image.shape)}."
        )
    sidelength = (
        patch_sidelength
        if patch_sidelength is not None
        else model.config.patch_sidelength
    )
    factor = 2**model.config.depth
    if sidelength % factor != 0:
        raise ValueError(
            f"patch_sidelength ({sidelength}) must be divisible by {factor}."
        )
    overlap = overlap if overlap is not None else sidelength // 4
    if not 0 <= overlap <= sidelength // 2:
        raise ValueError(
            f"overlap ({overlap}) must be between 0 and half the patch sidelength."
        )
    step = sidelength - overlap
    network = model.network
    if device is not None:
        network.to(device)
    network_device = next(network.parameters()).device
    network.eval()

    image_shape = tuple(image.shape[-ndim:])
    batch_shape = image.shape[:-ndim]
    images = image.reshape(-1, *image_shape).float()

    # pad so the patch grid tiles the image exactly, with context at the edges
    pad_widths = [
        _pad_widths(length, sidelength, step, margin=overlap // 2)
        for length in image_shape
    ]
    padded = _reflect_pad(images, pad_widths)
    padded_shape = cast("_Shape", tuple(padded.shape[-ndim:]))
    patch_step = cast("_Shape", (step,) * ndim)
    patches, _ = patch_grid(
        padded,
        patch_shape=cast("_Shape", (sidelength,) * ndim),
        patch_step=patch_step,
    )
    patch_batches = patches.reshape(-1, *patches.shape[-ndim:])
    with (
        torch.no_grad(),
        torch.autocast(
            network_device.type,
            dtype=torch.bfloat16,
            enabled=model.config.mixed_precision,
        ),
    ):
        for start in range(0, len(patch_batches), batch_size):
            batch = slice(start, start + batch_size)
            inputs = (patch_batches[batch].to(network_device) - model.mean) / model.std
            outputs = network(inputs[:, None])[:, 0].float()
            patch_batches[batch] = (outputs * model.std + model.mean).to(
                patch_batches.device
            )

    merged = merge_patch_grid(
        patch_batches.reshape(patches.shape),
        image_shape=padded_shape,
        patch_step=patch_step,
        taper_margin=overlap,
    )
    crop = tuple(
        slice(before, before + length)
        for (before, _), length in zip(pad_widths, image_shape, strict=True)
    )
    denoised = merged[(..., *crop)].reshape(*batch_shape, *image_shape)
    return denoised.to(image.dtype) if image.is_floating_point() else denoised


def _pad_widths(
    length: int, patch_length: int, patch_step: int, margin: int
) -> tuple[int, int]:
    """Padding which a `patch_grid` with this patch length and step tiles exactly.

    At least `margin` pixels are added on either side, so pixels at the edge of
    the image are not at the edge of a patch. For even patch lengths `patch_grid`
    never covers the last pixel, so one more pixel of padding is added.
    """
    uncovered = 1 if patch_length % 2 == 0 else 0
    n_steps = max(0, math.ceil((length + 2 * margin - patch_length) / patch_step))
    padded_length = patch_length + uncovered + n_steps * patch_step
    return margin, padded_length - length - margin


def _reflect_pad(
    images: torch.Tensor, pad_widths: list[tuple[int, int]]
) -> torch.Tensor:
    """Pad the last dimensions by reflection, repeating the reflection if needed."""
    first_dim = images.ndim - len(pad_widths)
    for dim, (before, after) in enumerate(pad_widths, start=first_dim):
        length = images.shape[dim]
        period = max(2 * (length - 1), 1)
        indices = torch.arange(-before, length + after, device=images.device)
        indices = indices.remainder(period)
        indices = torch.where(indices > length - 1, period - indices, indices)
        images = images.index_select(dim, indices)
    return images
