"""Detect local maxima (peaks) in 2D/3D images."""

import math
from typing import Literal

import einops
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import KDTree


def _find_peaks_2d_torch(
    image: torch.Tensor,
    min_distance: int = 1,
    threshold_abs: float = 0.0,
    exclude_border: int = 0,
) -> torch.Tensor:
    """Internal function to find local peaks in a 2D tensor."""
    image = einops.rearrange(image, "h w -> 1 1 h w")
    mask = F.max_pool2d(
        image,
        kernel_size=(min_distance * 2 + 1, min_distance * 2 + 1),
        stride=1,
        padding=min_distance,
    )
    mask = einops.rearrange(mask, "1 1 h w -> h w")
    image = einops.rearrange(image, "1 1 h w -> h w")
    mask = (image == mask) & (image > threshold_abs)
    if exclude_border > 0:
        mask[:exclude_border, :] = False
        mask[-exclude_border:, :] = False
        mask[:, :exclude_border] = False
        mask[:, -exclude_border:] = False

    coords = torch.nonzero(mask, as_tuple=False)
    heights = image[mask]
    return coords, heights


def find_peaks_2d(
    image: torch.Tensor | np.ndarray,
    min_distance: int = 1,
    threshold_abs: float = 0.0,
    exclude_border: int = 0,
    return_as: Literal["torch", "numpy", "dataframe"] = "torch",
) -> torch.Tensor:
    """
    Find local peaks in a 2D image.

    Accepts various input types (torch.Tensor, numpy.ndarray) and attempts
    to convert them to torch.Tensor before processing.

    Parameters
    ----------
    image : Any
        A 2D tensor-like object (e.g., torch.Tensor, numpy.ndarray)
        representing the input image.
    min_distance : int, optional
        Minimum distance between peaks. Default is 1.
    threshold_abs : float, optional
        Minimum intensity value for a peak to be considered. Default is 0.0.
    exclude_border : int, optional
        Width of the border to exclude from peak detection. Default is 0.
    return_as : str, optional
        The format of the output. Default is "torch".
        Other options are "numpy" and "dataframe".

    Returns
    -------
    torch.Tensor
        A tensor of shape (N, 2), where N is the number of peaks, and each row
        contains the (Y, X) coordinates of a peak.

    Raises
    ------
    TypeError
        If the input image cannot be converted to a torch.Tensor.
    ValueError
        If the input image is not 2-dimensional after conversion.
    """
    if isinstance(image, torch.Tensor):
        image_tensor = image
    elif isinstance(image, np.ndarray):
        image_tensor = torch.from_numpy(image)
    # Add checks for pandas/polars DataFrames/Series here if needed
    # elif pd and isinstance(image, pd.DataFrame):
    #     image_tensor = torch.from_numpy(image.values)
    # elif pl and isinstance(image, pl.DataFrame):
    #     image_tensor = torch.from_numpy(image.to_numpy())
    else:
        try:
            # Attempt a general conversion for other array-like objects
            image_tensor = torch.as_tensor(image)
        except Exception as e:
            raise TypeError(
                f"Input type {type(image)} not supported or conversion failed: {e}"
            ) from e

    if image_tensor.ndim != 2:
        raise ValueError(
            f"Input image must be 2-dimensional, but got {image_tensor.ndim} "
            "dimensions."
        )

    found_peaks, heights = _find_peaks_2d_torch(
        image=image_tensor,
        min_distance=min_distance,
        threshold_abs=threshold_abs,
        exclude_border=exclude_border,
    )

    if return_as == "torch":
        return found_peaks, heights
    elif return_as == "numpy":
        return found_peaks.numpy(), heights.numpy()
    elif return_as == "dataframe":
        # Use einops.pack to properly handle tensors with different dimensions
        # First tensor has shape [N, 2], second has shape [N]
        # We're packing them along the second dimension (dim=1)
        packed, _ = einops.pack([found_peaks, heights], "n *")
        return pd.DataFrame(packed.cpu(), columns=["y", "x", "height"])
    else:
        raise ValueError(f"Invalid return_as value: {return_as}")


def _find_peaks_3d_torch(
    volume: torch.Tensor,
    min_distance: int = 1,
    threshold_abs: float = 0.0,
    exclude_border: int = 0,
) -> torch.Tensor:
    """Internal function to find local peaks in a 3D tensor."""
    volume = einops.rearrange(volume, "d h w -> 1 1 d h w")
    size, pad = min_distance * 2 + 1, min_distance
    # one axis at a time: the same maxima as a cube, with far fewer comparisons
    mask = F.max_pool3d(volume, (size, 1, 1), stride=1, padding=(pad, 0, 0))
    mask = F.max_pool3d(mask, (1, size, 1), stride=1, padding=(0, pad, 0))
    mask = F.max_pool3d(mask, (1, 1, size), stride=1, padding=(0, 0, pad))
    mask = einops.rearrange(mask, "1 1 d h w -> d h w")
    volume = einops.rearrange(volume, "1 1 d h w -> d h w")
    mask = (volume == mask) & (volume > threshold_abs)
    if exclude_border > 0:
        mask[:exclude_border, :, :] = False
        mask[-exclude_border:, :, :] = False
        mask[:, :exclude_border, :] = False
        mask[:, -exclude_border:, :] = False
        mask[:, :, :exclude_border] = False
        mask[:, :, -exclude_border:] = False

    coords = torch.nonzero(mask, as_tuple=False)
    heights = volume[mask]
    return coords, heights


def _separate_points(points: torch.Tensor, min_distance: float) -> torch.Tensor:
    """Indices of the points at least `min_distance` from all kept before them.

    `points` are `(n, 3)` integer coordinates, the ones to prefer first.
    """
    if len(points) == 0:
        return torch.zeros(0, dtype=torch.long, device=points.device)
    coordinates = points.cpu().numpy()
    tree = KDTree(coordinates)
    # Squared distances are integers. A radius between two of them leaves out points
    # at exactly min_distance, whatever the rounding.
    radius = math.sqrt(max(math.ceil(min_distance**2) - 0.5, 0))
    free = np.ones(len(coordinates), dtype=bool)
    keep = []
    for i, point in enumerate(coordinates):
        if free[i]:
            keep.append(i)
            free[tree.query_ball_point(point, radius)] = False
    return torch.tensor(keep, device=points.device)


def find_peaks_3d(
    volume: torch.Tensor | np.ndarray,
    min_distance: float = 1,
    threshold_abs: float = 0.0,
    exclude_border: int = 0,
    return_as: Literal["torch", "numpy", "dataframe"] = "torch",
    exclusion: Literal["cube", "sphere"] = "cube",
) -> torch.Tensor:
    """
    Find local peaks in a 3D volume.

    Accepts various input types (torch.Tensor, numpy.ndarray) and attempts
    to convert them to torch.Tensor before processing.

    Parameters
    ----------
    volume : Any
        A 3D tensor-like object (e.g., torch.Tensor, numpy.ndarray)
        representing the input volume.
    min_distance : float, optional
        Minimum distance between peaks in voxels, see `exclusion`. Must be an integer
        for "cube". Default is 1.
    threshold_abs : float, optional
        Minimum intensity value for a peak to be considered. Default is 0.0.
    exclude_border : int, optional
        Width of the border to exclude from peak detection. Default is 0.
    return_as : str, optional
        The format of the output. Default is "torch".
        Other options are "numpy" and "dataframe".
    exclusion : str, optional
        The region around a peak that can hold no other peak. Default is "cube".
        "cube": a peak is the maximum of the cube that reaches `min_distance` voxels
        from it along each axis. Peaks are returned in the order of their coordinates.
        "sphere": local maxima are accepted from the highest down, each if it is at
        least `min_distance` from all accepted ones in a straight line. Peaks are
        returned highest first.

    Returns
    -------
    torch.Tensor
        A tensor of shape (N, 3), where N is the number of peaks, and each row
        contains the (Z, Y, X) coordinates of a peak.

    Raises
    ------
    TypeError
        If the input volume cannot be converted to a torch.Tensor.
    ValueError
        If the input volume is not 3-dimensional after conversion, `exclusion` is not
        one of the options, or `min_distance` is not an integer for "cube".
    """
    if isinstance(volume, torch.Tensor):
        volume_tensor = volume
    elif isinstance(volume, np.ndarray):
        volume_tensor = torch.from_numpy(volume)
    # Add checks for pandas/polars DataFrames/Series here if needed
    else:
        try:
            # Attempt a general conversion for other array-like objects
            volume_tensor = torch.as_tensor(volume)
        except Exception as e:
            raise TypeError(
                f"Input type {type(volume)} not supported or conversion failed: {e}"
            ) from e

    if volume_tensor.ndim != 3:
        raise ValueError(
            f"Input volume must be 3-dimensional, but got {volume_tensor.ndim} "
            "dimensions."
        )

    if exclusion == "cube":
        reach = int(min_distance)
        if reach != min_distance:
            raise ValueError(
                f'min_distance must be an integer for "cube", but got {min_distance}'
            )
    elif exclusion == "sphere":
        # the cube inside the sphere: this only thins out the candidates
        reach = int(min_distance / math.sqrt(3))
    else:
        raise ValueError(f"Invalid exclusion value: {exclusion}")

    found_peaks, heights = _find_peaks_3d_torch(
        volume=volume_tensor,
        min_distance=reach,
        threshold_abs=threshold_abs,
        exclude_border=exclude_border,
    )
    if exclusion == "sphere":
        order = heights.argsort(descending=True, stable=True)
        found_peaks, heights = found_peaks[order], heights[order]
        keep = _separate_points(found_peaks, min_distance)
        found_peaks, heights = found_peaks[keep], heights[keep]

    if return_as == "torch":
        return found_peaks, heights
    elif return_as == "numpy":
        return found_peaks.cpu().numpy(), heights.cpu().numpy()
    elif return_as == "dataframe":
        # Use einops.pack to properly handle tensors with different dimensions
        # First tensor has shape [N, 3], second has shape [N]
        # We're packing them along the second dimension (dim=1)
        packed, _ = einops.pack([found_peaks, heights], "n *")
        return pd.DataFrame(packed.cpu(), columns=["z", "y", "x", "height"])
    else:
        raise ValueError(f"Invalid return_as value: {return_as}")
