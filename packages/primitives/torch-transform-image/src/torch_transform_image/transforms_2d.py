"""Real-space affine transforms for 2D images."""

from typing import Literal, Optional

import einops
import torch
from torch_affine_utils import homogenise_coordinates
from torch_affine_utils.transforms_2d import R, T
from torch_grid_utils import coordinate_grid, dft_center
from torch_image_interpolation import sample_image_2d


def affine_transform_image_2d(
    image: torch.Tensor,
    matrices: torch.Tensor,
    interpolation: Literal["nearest", "bilinear", "bicubic"],
    output_shape: Optional[tuple] = None,
) -> torch.Tensor:
    """Resample a 2D image at affine-transformed pixel coordinates.

    ``output[p] = image[M @ p]`` (a pull transform): the content moves by
    ``M^-1``.

    Parameters
    ----------
    image : torch.Tensor
        ``(h, w)`` image.
    matrices : torch.Tensor
        ``(..., 3, 3)`` affine matrices acting on homogeneous ``yxw`` column
        vectors, ordered like the array axes, e.g. from
        ``torch_affine_utils.transforms_2d``.
    interpolation : Literal["nearest", "bilinear", "bicubic"]
        Interpolation method.
    output_shape : tuple | None
        ``(h, w)`` of the output; defaults to the image's shape.

    Returns
    -------
    torch.Tensor
        ``(..., h, w)`` transformed images.
    """
    # grab image dimensions
    if output_shape:
        h, w = output_shape
    else:
        h, w = image.shape[-2:]

    # generate grid of pixel coordinates
    grid = coordinate_grid(image_shape=(h, w), device=image.device)

    # apply matrix to coordinates
    grid = homogenise_coordinates(grid)  # (h, w, yxw)
    grid = einops.rearrange(grid, "h w yxw -> h w yxw 1")
    matrices = einops.rearrange(matrices, "... i j -> ... 1 1 i j")
    grid = matrices @ grid
    grid = grid[
        ..., :2, 0
    ]  # dehomogenise coordinates: (..., h, w, yxw, 1) -> (..., h, w, yx)

    # sample image at transformed positions
    result = sample_image_2d(image, coordinates=grid, interpolation=interpolation)
    return result


def rotate_then_shift_image_2d(
    image: torch.Tensor,
    rotate: int | float = 0,
    shift_yx: list[float | int] | tuple[float | int, float | int] = (0, 0),
    interpolation: Literal["nearest", "bilinear", "bicubic"] = "bicubic",
) -> torch.Tensor:
    """Wrapper function to easily rotate and shift a 2D image.

    The image is rotated CCW around its center by the specified number
    of degrees and then shifted up/left by the specified number of
    pixels (see note about direction conventions below!). Currently,
    only a single shift and a single rotation are allowed.

    Parameters
    ----------
    image : torch.Tensor
        The image to be shifted/rotated.
    rotate : int | float, optional
        The angle in degrees by which to rotate the image.
    shift_yx : list[float | int] | tuple[float | int, float | int], optional
        The number of pixels by which to shift the image. Positive
        values shift up/right. Must be a list or tuple of length 2 in
        the form (y, x).
    interpolation : Literal["nearest", "bilinear", "bicubic"], optional
        The interpolation method to use. Default is "bicubic".

    Returns
    -------
    torch.Tensor
        The shifted and/or rotated image.

    Notes
    -----
    The description of operations assumes the origin (0,0) of the image
    is in the lower left (following convention in cryo-EM image
    processing). This is NOT the default for images displayed by
    matplotlib, plotly, etc. so images may be transformed in the opposite
    direction from expected. If you want to transform the other
    direction, just reverse the sign of your rotate and shift arguments.
    """
    image_center = torch.as_tensor(0, device=image.device, dtype=torch.float32)
    if rotate != 0:
        h, w = image.shape[-2:]
        image_center = dft_center(
            image_shape=(h, w), device=image.device, fftshift=True, rfft=False
        )

    matrix = _build_rotate_shift_matrix_2d(
        rotate, shift_yx, image_center, rotate_first=True
    )
    return affine_transform_image_2d(
        image=image,
        matrices=matrix,
        interpolation=interpolation,
    )


def shift_then_rotate_image_2d(
    image: torch.Tensor,
    rotate: int | float = 0,
    shift_yx: list[float | int] | tuple[float | int, float | int] = (0, 0),
    interpolation: Literal["nearest", "bilinear", "bicubic"] = "bicubic",
):
    """Wrapper function to easily shift and rotate a 2D image.

    The image is shifted up/left by the specified number of pixels and
    then rotated CCW around its center by the specified number of
    degrees (see note about direction conventions below!). Currently,
    only a single shift and a single rotation are allowed.

    Parameters
    ----------
    image : torch.Tensor
        The image to be shifted/rotated.
    rotate : int | float, optional
        The angle in degrees by which to rotate the image.
    shift_yx : list[float | int] | tuple[float | int, float | int], optional
        The number of pixels by which to shift the image. Positive
        values shift up/right. Must be a list or tuple of length 2 in
        the form (y, x).
    interpolation : Literal["nearest", "bilinear", "bicubic"], optional
        The interpolation method to use. Default is "bicubic".

    Returns
    -------
    torch.Tensor
        The shifted and/or rotated image.

    Notes
    -----
    The description of operations assumes the origin (0,0) of the image
    is in the lower left (following convention in cryo-EM image
    processing). This is NOT the default for images displayed by
    matplotlib, plotly, etc. so images may be transformed in the opposite
    direction from expected. If you want to transform the other
    direction, just reverse the sign of your rotate and shift arguments.
    """
    image_center = torch.as_tensor(0, device=image.device, dtype=torch.float32)
    if rotate != 0:
        h, w = image.shape[-2:]
        image_center = dft_center(
            image_shape=(h, w), device=image.device, fftshift=True, rfft=False
        )

    matrix = _build_rotate_shift_matrix_2d(
        rotate, shift_yx, image_center, rotate_first=False
    )
    return affine_transform_image_2d(
        image=image,
        matrices=matrix,
        interpolation=interpolation,
    )


def _build_rotate_shift_matrix_2d(
    rotate: int | float,
    shift_yx: list[float | int] | tuple[float | int, ...],
    center_tensor: torch.Tensor,
    rotate_first: bool,
) -> torch.Tensor:

    if (num_shifts := len(shift_yx)) != 2:
        e = f"2 shifts (yx) are required but {num_shifts} were supplied: {shift_yx}"
        raise ValueError(e)

    device = center_tensor.device
    rotation_matrix = R(rotate, device=device)
    translation_matrix = T(shift_yx, device=device)

    if rotate_first:
        inner_matrix = translation_matrix @ rotation_matrix
    else:
        inner_matrix = rotation_matrix @ translation_matrix
    matrix = (
        T(center_tensor, device=device)
        @ inner_matrix
        @ T(-center_tensor, device=device)
    )
    # Matrix is inverted because it is applied to the coordinate grid,
    # not the image directly.
    return torch.inverse(matrix)
