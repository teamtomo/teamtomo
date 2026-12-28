"""Utilities for merging a grid of patches back into an image."""

import math

import torch

from ._patch_grid_indices import patch_grid_indices


def merge_patch_grid(
    patches: torch.Tensor,
    image_shape: tuple[int, int] | tuple[int, int, int],
    patch_step: tuple[int, int] | tuple[int, int, int],
    distribute_patches: bool = True,
    taper_margin: int | tuple[int, int] | tuple[int, int, int] = 0,
) -> torch.Tensor:
    """Merge a grid of patches into an image, averaging where patches overlap.

    This is the inverse of `patch_grid`. Each patch is placed at the position
    `patch_grid` extracts it from for the same `image_shape`, `patch_step` and
    `distribute_patches`. Overlapping patches are combined with a weighted average.

    Parameters
    ----------
    patches: torch.Tensor
        `(..., grid_h, grid_w, patch_h, patch_w)` or
        `(..., grid_d, grid_h, grid_w, patch_d, patch_h, patch_w)` grid of patches,
        as returned by `patch_grid`.
    image_shape: tuple[int, int] | tuple[int, int, int]
        `(h, w)` or `(d, h, w)` shape of the image the patches were extracted from.
    patch_step: tuple[int, int] | tuple[int, int, int]
        The target distance between patch centers, as passed to `patch_grid`.
    distribute_patches: bool
        Whether patches were distributed across the entire dimension length,
        as passed to `patch_grid`.
    taper_margin: int | tuple[int, int] | tuple[int, int, int]
        Width in pixels of a cosine taper on the weight of each patch at its edges,
        per dimension. `0` weights every pixel of a patch equally. Tapering over the
        overlap between patches avoids seams where neighbouring patches disagree.

    Returns
    -------
    image: torch.Tensor
        `(..., h, w)` or `(..., d, h, w)` merged image. Pixels not covered by any
        patch are zero.
    """
    ndim = len(image_shape)
    if ndim not in (2, 3):
        raise NotImplementedError("only 2D and 3D patches currently supported")
    if len(patch_step) != ndim:
        raise ValueError("image shape and patch step must have the same length.")
    if patches.ndim < 2 * ndim:
        raise ValueError(
            f"patches must have at least {2 * ndim} dimensions for a {ndim}D image."
        )
    patch_shape = tuple(patches.shape[-ndim:])
    margins = (
        (taper_margin,) * ndim if isinstance(taper_margin, int) else tuple(taper_margin)
    )
    if len(margins) != ndim:
        raise ValueError("taper margin must be an int or have one value per dimension.")
    for margin, length in zip(margins, patch_shape, strict=True):
        if margin < 0 or 2 * margin > length:
            raise ValueError(
                f"taper margin {margin} must be between 0 and half the patch length "
                f"({length})."
            )

    indices = patch_grid_indices(
        image_shape=image_shape,
        patch_shape=patch_shape,  # type: ignore[arg-type]
        patch_step=patch_step,
        distribute_patches=distribute_patches,
        device=patches.device,
    )
    # linear index into the flattened image for every pixel of every patch
    strides = [math.prod(image_shape[i + 1 :]) for i in range(ndim)]
    flat_indices = sum(
        idx * stride for idx, stride in zip(indices, strides, strict=True)
    )
    grid_and_patch_shape = patches.shape[-2 * ndim :]
    if flat_indices.shape != grid_and_patch_shape:
        raise ValueError(
            f"patches with grid and patch shape {tuple(grid_and_patch_shape)} do "
            f"not match the patch grid {tuple(flat_indices.shape)} for this image "
            "shape and patch step."
        )

    window = _cosine_taper_window(
        patch_shape=patch_shape,
        taper_margin=margins,
        device=patches.device,
    )
    weighted_patches = patches * window
    weights = window.expand(grid_and_patch_shape)

    batch_shape = patches.shape[: -2 * ndim]
    n_pixels = math.prod(image_shape)
    image = torch.zeros(
        (math.prod(batch_shape), n_pixels),
        dtype=weighted_patches.dtype,
        device=patches.device,
    )
    image.index_add_(
        1,
        flat_indices.flatten(),
        weighted_patches.reshape(image.shape[0], -1),
    )
    weight_sum = torch.zeros(n_pixels, dtype=window.dtype, device=patches.device)
    weight_sum.index_add_(0, flat_indices.flatten(), weights.flatten())

    covered = weight_sum > 0
    image[:, covered] /= weight_sum[covered]
    return image.reshape(*batch_shape, *image_shape)


def _cosine_taper_window(
    patch_shape: tuple[int, ...],
    taper_margin: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Separable window which is 1 in the middle and tapers towards the edges.

    The taper never reaches 0, so a pixel covered only by the edge of a single
    patch still gets a value. A margin equal to the overlap between neighbouring
    patches gives weights which sum to 1 across the overlap.
    """
    window = torch.ones(patch_shape, device=device)
    for dim, (length, margin) in enumerate(zip(patch_shape, taper_margin, strict=True)):
        if margin == 0:
            continue
        positions = torch.arange(1, margin + 1, device=device)
        ramp = 0.5 * (1 - torch.cos(torch.pi * positions / (margin + 1)))
        window_1d = torch.ones(length, device=device)
        window_1d[:margin] = ramp
        window_1d[-margin:] = ramp.flip(0)
        shape = [1] * len(patch_shape)
        shape[dim] = length
        window = window * window_1d.reshape(shape)
    return window
