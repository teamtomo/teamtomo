"""Rescale n-dimensional images between pixel spacings in Fourier space."""

from __future__ import annotations

import numpy as np
import torch

from .utils import (
    calculate_new_spacing,
    calculate_target_shape_from_spacing,
    fourier_rescale_dimension,
    make_rfft_hermitian,
    normalize_spacing,
)


def fourier_rescale_nd(
    image: torch.Tensor,
    ndim: int,
    source_spacing: float | tuple[float, ...] | None = None,
    target_spacing: float | tuple[float, ...] | None = None,
    target_shape: tuple[int, ...] | None = None,
    preserve_mean: bool = True,
) -> tuple[torch.Tensor, tuple[float, ...]]:
    """Rescale the last ``ndim`` dimensions of an image in Fourier space.

    See ``fourier_rescale_2d`` for the parameters; ``ndim`` gives the number of
    trailing dimensions that make up one image.
    """
    if target_spacing is not None:
        if source_spacing is None:
            raise ValueError(
                "source_spacing is required when target_spacing is specified"
            )
        if target_shape is not None:
            raise ValueError("Cannot specify both target_spacing and target_shape")
        source = normalize_spacing(source_spacing, ndim)
        target = normalize_spacing(target_spacing, ndim)
        if np.allclose(source, target, atol=1e-8):
            return image, source
        target_shape = calculate_target_shape_from_spacing(
            tuple(image.shape[-ndim:]), source, target
        )
    elif target_shape is not None:
        source = normalize_spacing(
            1.0 if source_spacing is None else source_spacing, ndim
        )
    else:
        raise ValueError("Either target_spacing or target_shape must be specified")
    if len(target_shape) != ndim:
        raise ValueError(f"target_shape must have {ndim} entries, got {target_shape}")

    dims = tuple(range(-ndim, 0))
    image_shape = tuple(image.shape[-ndim:])

    # ifftshift moves the centre [n // 2] to [0]; fftshift would move [(n + 1) // 2]
    # there, one sample off along odd dimensions
    dft = torch.fft.rfftn(torch.fft.ifftshift(image, dim=dims), dim=dims)
    dft = fourier_rescale_rfft_nd(dft, image_shape, target_shape, fftshift=False)

    if preserve_mean:
        # the DFT changed size: undo irfftn's 1/n with the source n, not the target
        rescaled = torch.fft.irfftn(dft, dim=dims, s=target_shape, norm="forward")
        rescaled = rescaled * (1 / np.prod(image_shape))
    else:
        rescaled = torch.fft.irfftn(dft, dim=dims, s=target_shape)
    rescaled = torch.fft.fftshift(rescaled, dim=dims)

    return rescaled, calculate_new_spacing(source, image_shape, target_shape)


def fourier_rescale_rfft_nd(
    dft: torch.Tensor,
    image_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
    fftshift: bool = True,
) -> torch.Tensor:
    """Crop or pad the rfft of the last ``len(image_shape)`` dimensions.

    See ``fourier_rescale_rfft_2d`` for the parameters and the result.
    """
    if tuple(target_shape) == tuple(image_shape):
        return dft
    ndim = len(image_shape)
    for i, (n, target) in enumerate(zip(image_shape, target_shape, strict=True)):
        dft = fourier_rescale_dimension(
            dft,
            dim=i - ndim,
            source_dim_length=n,
            target_dim_length=target,
            is_rfft=i == ndim - 1,
            fftshifted=fftshift,
        )
    return make_rfft_hermitian(dft, tuple(target_shape), fftshifted=fftshift)
