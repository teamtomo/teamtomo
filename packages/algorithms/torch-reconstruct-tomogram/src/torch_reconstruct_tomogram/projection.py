"""Project 3D points into tilt images and crop patches for reconstruction."""

from typing import Any

import torch
from torch_cryo_image_models import (
    TiltSeries,
    load_tilt_series_images,
    preprocess_tilt_series_images,
)
from torch_grid_utils import dft_center
from torch_subpixel_crop import subpixel_crop_2d


def project_points(tilt_series: TiltSeries, points_zyx: torch.Tensor) -> torch.Tensor:
    """Project 3D points to 2D image pixel coordinates.

    Parameters
    ----------
    tilt_series : TiltSeries
        Projection geometry. `tilt_series.project_points` works in Angstroms;
        `tilt_series.pixel_spacing` (which must be set) converts the projected
        positions to pixels.
    points_zyx : torch.Tensor
        `(n, 3)` zyx coordinates in Angstroms, relative to the tomogram
        center.

    Returns
    -------
    torch.Tensor
        `(n, n_tilts, 2)` yx positions in pixels, relative to the center of
        each image.
    """
    return tilt_series.project_points(points_zyx) / tilt_series.pixel_spacing


def _extract_particle_tilt_series(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    points_zyx: torch.Tensor,
    sidelength: int,
    return_rfft: bool = True,
) -> torch.Tensor:
    """Extract a subtilt-series given already-loaded images."""
    projected_yx = project_points(tilt_series, points_zyx)
    projected_yx = projected_yx + dft_center(
        images.shape[-2:], rfft=False, fftshift=True, device=images.device
    )
    return subpixel_crop_2d(
        image=images,
        positions=projected_yx,
        sidelength=sidelength,
        return_rfft=return_rfft,
        decenter=return_rfft,
    )


def extract_particle_tilt_series(
    tilt_series: TiltSeries,
    points_zyx: torch.Tensor,
    sidelength: int,
    return_rfft: bool = True,
    preprocess: bool = True,
    **preprocessing_kwargs: Any,
) -> torch.Tensor:
    """Extract a subtilt-series at 3D location(s) in the sample.

    Loads the raw tilt images matching `tilt_series` via
    `tilt_series.image_path` / `image_indices` and crops a square patch
    around each point's projection in every tilt.

    Parameters
    ----------
    tilt_series : TiltSeries
        Projection geometry, plus `image_path` / `image_indices` to load the
        raw images and `pixel_spacing`.
    points_zyx : torch.Tensor
        `(n, 3)` zyx coordinates in Angstroms, relative to the tomogram
        center.
    sidelength : int
        Patch sidelength in pixels.
    return_rfft : bool
        Return the rfft of each patch, with its real-space origin at the patch
        center and DC at the array origin, instead of the patch.
    preprocess : bool
        Preprocess the images with
        `torch_cryo_image_models.preprocess_tilt_series_images` before cropping:
        plane subtraction, a bandpass that by default only removes the mean,
        and central-crop normalization.
    **preprocessing_kwargs : Any
        Forwarded to `preprocess_tilt_series_images`, overriding its defaults
        (`low`, `high`, `falloff`, `bandpass_padding`, `subtract_background`,
        `normalize`); see its docstring.

    Returns
    -------
    torch.Tensor
        `(n, n_tilts, sidelength, sidelength)` patches, or
        `(n, n_tilts, sidelength, sidelength // 2 + 1)` with `return_rfft`.
    """
    images = load_tilt_series_images(tilt_series)
    if preprocess:
        images = preprocess_tilt_series_images(images, **preprocessing_kwargs)
    return _extract_particle_tilt_series(
        tilt_series,
        images,
        points_zyx,
        sidelength,
        return_rfft=return_rfft,
    )
