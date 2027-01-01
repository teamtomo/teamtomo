"""Sampling of paired training patches from two noisy halves of the same data."""

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch


class _Region(NamedTuple):
    """Part of an image which patches can be sampled from, split along its last axis."""

    image_index: int
    start: int
    stop: int


class PatchPairs(NamedTuple):
    """A batch of patches at matching positions in both halves.

    Attributes
    ----------
    inputs : torch.Tensor
        `(b, 1, *patch_shape)` patches from one half.
    targets : torch.Tensor
        `(b, 1, *patch_shape)` patches from the other half.
    image_indices : torch.Tensor
        `(b,)` indices of the images the patches come from, with leading dimensions
        flattened.
    orientations : torch.Tensor
        `(b, ndim, ndim)` rotations and reflections the patches have been augmented
        with. They act on yx or zyx column vectors: what was at `r` from the centre of
        the patch is now at `orientation @ r`.
    """

    inputs: torch.Tensor
    targets: torch.Tensor
    image_indices: torch.Tensor
    orientations: torch.Tensor


def _as_image_list(
    images: torch.Tensor | Sequence[torch.Tensor], ndim: int
) -> list[torch.Tensor]:
    """Flatten a tensor or sequence of tensors into a list of `ndim`-D images."""
    if isinstance(images, torch.Tensor):
        images = [images]
    image_list = []
    for image in images:
        if image.ndim < ndim:
            raise ValueError(
                f"expected {ndim}D images, got a tensor of shape {tuple(image.shape)}."
            )
        image_list.extend(image.reshape(-1, *image.shape[-ndim:]))
    return image_list


def _joint_mean_std(images: Sequence[torch.Tensor]) -> tuple[float, float]:
    """Mean and standard deviation over all pixels of all images."""
    per_image = [
        torch.stack(torch.var_mean(image.float(), correction=0)).cpu()
        for image in images
    ]
    variances, means = torch.stack(per_image).double().unbind(-1)
    counts = torch.tensor([image.numel() for image in images], dtype=torch.float64)
    mean = (counts * means).sum() / counts.sum()
    variance = (counts * (variances + (means - mean) ** 2)).sum() / counts.sum()
    return float(mean), float(variance.sqrt())


def _split_regions(
    image_shapes: Sequence[tuple[int, ...]],
    patch_sidelength: int,
    validation_fraction: float,
) -> tuple[list[_Region], list[_Region]]:
    """Split each image along its last axis into a training and a validation region.

    The regions don't overlap, so no validation pixel is ever seen in training.
    """
    training_regions, validation_regions = [], []
    for index, shape in enumerate(image_shapes):
        if min(shape) < patch_sidelength:
            raise ValueError(
                f"image of shape {shape} is smaller than the patch sidelength "
                f"({patch_sidelength})."
            )
        width = shape[-1]
        n_validation = round(validation_fraction * width)
        if n_validation == 0:
            training_regions.append(_Region(index, 0, width))
            continue
        n_training = width - n_validation
        if min(n_training, n_validation) < patch_sidelength:
            raise ValueError(
                f"can't hold out {validation_fraction:.0%} of an image of width "
                f"{width} for validation with a patch sidelength of "
                f"{patch_sidelength}; use a smaller validation_fraction or "
                "patch_sidelength."
            )
        training_regions.append(_Region(index, 0, n_training))
        validation_regions.append(_Region(index, n_training, width))
    return training_regions, validation_regions


def _sample_patch_pairs(
    images_a: Sequence[torch.Tensor],
    images_b: Sequence[torch.Tensor],
    regions: Sequence[_Region],
    patch_sidelength: int,
    n_patches: int,
    generator: torch.Generator,
    augment: bool,
    device: torch.device | None = None,
) -> PatchPairs:
    """Sample patches at matching positions in both halves.

    Patches are moved to `device` as soon as they are cut out, because flipping and
    stacking them is slow on the CPU.

    Returns
    -------
    pairs : PatchPairs
        Inputs from `images_a` and targets from `images_b`. With `augment`, inputs
        and targets are randomly swapped.
    """
    ndim = images_a[0].ndim
    n_positions = []
    for region in regions:
        shape = images_a[region.image_index].shape
        lengths = (*shape[:-1], region.stop - region.start)
        n_positions.append(math.prod(n - patch_sidelength + 1 for n in lengths))
    region_indices = torch.multinomial(
        torch.tensor(n_positions, dtype=torch.float64),
        n_patches,
        replacement=True,
        generator=generator,
    )
    inputs, targets, orientations = [], [], []
    for region_index in region_indices.tolist():
        region = regions[region_index]
        a, b = images_a[region.image_index], images_b[region.image_index]
        lows = [0] * (ndim - 1) + [region.start]
        highs = [*a.shape[:-1], region.stop]
        starts = [
            int(
                torch.randint(
                    low, high - patch_sidelength + 1, (1,), generator=generator
                )
            )
            for low, high in zip(lows, highs, strict=True)
        ]
        crop = tuple(slice(start, start + patch_sidelength) for start in starts)
        pair = torch.stack([image[crop].to(device=device) for image in (a, b)])
        orientation = torch.eye(ndim)
        if augment:
            pair, orientation = _augment(pair, generator=generator)
        inputs.append(pair[0])
        targets.append(pair[1])
        orientations.append(orientation)
    return PatchPairs(
        inputs=torch.stack(inputs)[:, None],
        targets=torch.stack(targets)[:, None],
        image_indices=torch.tensor(
            [regions[index].image_index for index in region_indices.tolist()]
        ),
        orientations=torch.stack(orientations),
    )


def _augment(
    pair: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same random flips (and 2D rotation) to both patches of a pair.

    In 3D only the flips are used which keep the missing wedge of a tomogram in
    place, for any range of tilts around y: along y, and along z and x together. A
    flip along z or x alone would mirror the tilt range. The pair is also randomly
    swapped.

    Returns
    -------
    pair : torch.Tensor
        The augmented pair.
    orientation : torch.Tensor
        Matrix of the flips and rotation, see `PatchPairs`.
    """
    if pair.ndim == 3:
        k = int(torch.randint(4, (1,), generator=generator))
        pair = torch.rot90(pair, k=k, dims=(1, 2))
        quarter_turn = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
        orientation = torch.linalg.matrix_power(quarter_turn, k)
        if _coin_flip(generator):
            pair = pair.flip(1)
            orientation = torch.diag(torch.tensor([-1.0, 1.0])) @ orientation
    else:
        signs = torch.ones(3)
        if _coin_flip(generator):
            pair = pair.flip(2)
            signs[1] = -1
        if _coin_flip(generator):
            pair = pair.flip((1, 3))
            signs[[0, 2]] = -1
        orientation = torch.diag(signs)
    if _coin_flip(generator):
        pair = pair.flip(0)
    return pair, orientation


def _coin_flip(generator: torch.Generator) -> bool:
    return bool(torch.rand(1, generator=generator) < 0.5)
