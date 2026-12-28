"""Tiled denoising of images and volumes with a trained network."""

import itertools
import math
from collections.abc import Callable
from typing import Literal

import torch

from torch_noise2noise_denoising.model import Noise2NoiseModel
from torch_noise2noise_denoising.unet import _move_unet, _run_unet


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
    return apply_network(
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
    if type(model) is not Noise2NoiseModel:
        raise TypeError(
            f"model is a {type(model).__name__}, whose network expects other inputs; "
            "use the function made for it."
        )
    return apply_network(
        volume,
        model,
        ndim=3,
        patch_sidelength=patch_sidelength,
        overlap=overlap,
        batch_size=batch_size,
        device=device,
    )


def apply_network(
    image: torch.Tensor,
    model: Noise2NoiseModel,
    ndim: Literal[2, 3],
    patch_sidelength: int | None = None,
    overlap: int | None = None,
    batch_size: int = 16,
    device: torch.device | str | None = None,
    prepare_patches: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply a network from `train_network` to image(s) in overlapping patches.

    This is what `denoise_image_2d` and `denoise_volume_3d` do. Use it for a network
    whose loss prepares its inputs, which have to be prepared the same way here.

    Parameters
    ----------
    image : torch.Tensor
        `(..., h, w)` image(s) or `(..., d, h, w)` volume(s).
    model : Noise2NoiseModel
        The network with its configuration and normalization.
    ndim : Literal[2, 3]
        Number of spatial dimensions.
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
    prepare_patches : Callable[[torch.Tensor], torch.Tensor] | None
        Applied to each `(b, *patch_shape)` batch of normalized patches, on `device`,
        before the network. Defaults to leaving them as they are.

    Returns
    -------
    output : torch.Tensor
        Output of the same shape as `image`, on the same device.
    """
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
    network_device = torch.device(device) if device is not None else model.device
    network = _move_unet(model.network, network_device)
    network.eval()

    image_shape = tuple(image.shape[-ndim:])
    batch_shape = image.shape[:-ndim]
    images = image.reshape(-1, *image_shape).float()

    # pad so that patches tile the image exactly, with context at the edges
    pad_widths = [
        _pad_widths(length, sidelength, step, margin=overlap // 2)
        for length in image_shape
    ]
    padded = _reflect_pad(images, pad_widths)
    starts = [
        range(0, length - sidelength + 1, step) for length in padded.shape[-ndim:]
    ]
    # patches at the same position along the first axis
    row = [
        tuple(slice(start, start + sidelength) for start in corner)
        for corner in itertools.product(*starts[1:])
    ]
    window_1d = _taper_window(sidelength, overlap, device=network_device)
    window = math.prod(
        window_1d.reshape(-1, *(1,) * trailing_dims) for trailing_dims in range(ndim)
    )

    # work on one slab at a time: adding up overlapping patches is slow on the CPU, and
    # a whole tomogram may not fit on the GPU. Small images share a slab so that batches
    # are full
    images_per_slab = max(1, batch_size // len(row))
    merged = torch.zeros_like(padded)
    with torch.no_grad():
        for image_start, slab_start in itertools.product(
            range(0, len(padded), images_per_slab), starts[0]
        ):
            slab = (
                slice(image_start, image_start + images_per_slab),
                slice(slab_start, slab_start + sidelength),
            )
            slab_input = (padded[slab].to(network_device) - model.mean) / model.std
            slab_output = torch.zeros_like(slab_input)
            crops = [
                (index, slice(None), *corner)
                for index, corner in itertools.product(range(len(slab_input)), row)
            ]
            for start in range(0, len(crops), batch_size):
                batch = crops[start : start + batch_size]
                inputs = torch.stack([slab_input[crop] for crop in batch])
                if prepare_patches is not None:
                    inputs = prepare_patches(inputs)
                outputs = _run_unet(
                    network, inputs[:, None], model.config.mixed_precision
                )[:, 0]
                outputs = window * (outputs * model.std + model.mean)
                for crop, output in zip(batch, outputs, strict=True):
                    slab_output[crop] += output
            merged[slab] += slab_output.to(merged.device)

    # the window is separable, so the total weight of the patches is too
    window_1d = window_1d.to(merged.device)
    for dim, dim_starts in enumerate(starts, start=1):
        weight = torch.zeros(merged.shape[dim], device=merged.device)
        for start in dim_starts:
            weight[start : start + sidelength] += window_1d
        merged /= weight.reshape(-1, *(1,) * (ndim - dim))

    crop = tuple(
        slice(before, before + length)
        for (before, _), length in zip(pad_widths, image_shape, strict=True)
    )
    denoised = merged[(..., *crop)].reshape(*batch_shape, *image_shape)
    return denoised.to(image.dtype) if image.is_floating_point() else denoised


def _pad_widths(
    length: int, patch_length: int, patch_step: int, margin: int
) -> tuple[int, int]:
    """Padding which patches of this length and step tile exactly.

    At least `margin` pixels are added on either side, so pixels at the edge of
    the image are not at the edge of a patch.
    """
    n_steps = max(0, math.ceil((length + 2 * margin - patch_length) / patch_step))
    padded_length = patch_length + n_steps * patch_step
    return margin, padded_length - length - margin


def _taper_window(length: int, margin: int, device: torch.device) -> torch.Tensor:
    """1D window with cosine ramps, which add up to 1 where patches overlap by `margin`.

    The ramps never reach 0, so a pixel covered by a single patch keeps its value once
    divided by the total weight.
    """
    window = torch.ones(length, device=device)
    if margin > 0:
        positions = torch.arange(1, margin + 1, device=device)
        ramp = 0.5 * (1 - torch.cos(torch.pi * positions / (margin + 1)))
        window[:margin] = ramp
        window[-margin:] = ramp.flip(0)
    return window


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
