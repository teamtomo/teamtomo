"""Cropping the tilt images around projected 3D points."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch_grid_utils import dft_center
from torch_subpixel_crop import subpixel_crop_2d

if TYPE_CHECKING:
    import torch

    from torch_cryo_image_models.tilt_series import TiltSeries


def crop_at_points(
    images: torch.Tensor,
    tilt_series: TiltSeries,
    points_zyx: torch.Tensor,
    sidelength: int,
    pixel_spacing: float,
    return_rfft: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop a square patch around the projection of each point in every tilt image.

    Parameters
    ----------
    images : torch.Tensor
        `(t, h, w)` tilt images.
    tilt_series : TiltSeries
        Projection geometry, on the device of `images`.
    points_zyx : torch.Tensor
        `(n, 3)` zyx coordinates in Angstroms, relative to the tomogram center.
    sidelength : int
        Patch sidelength in pixels.
    pixel_spacing : float
        Angstroms per pixel of `images`, which may be binned.
    return_rfft : bool
        Return the rfft of each patch, with its real-space origin at the patch
        center and DC at the array origin, instead of the patch.

    Returns
    -------
    patches, positions_yx : tuple[torch.Tensor, torch.Tensor]
        `(n, t, sidelength, sidelength)` patches, or
        `(n, t, sidelength, sidelength // 2 + 1)` with `return_rfft`, and the
        `(n, t, 2)` array coordinates of the points in the images, in pixels.
        Patches are 0 where they leave the image.
    """
    center = dft_center(
        images.shape[-2:], rfft=False, fftshift=True, device=images.device
    )
    positions_yx = tilt_series.project_points(points_zyx) / pixel_spacing + center
    patches = subpixel_crop_2d(
        images,
        positions_yx,
        sidelength,
        return_rfft=return_rfft,
        decenter=return_rfft,
    )
    return patches, positions_yx
