"""A tomogram seen through along the views of a tilt series."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch_image_interpolation import sample_image_3d

if TYPE_CHECKING:
    from collections.abc import Iterator

SAMPLES_AT_ONCE = 2**22  # each takes some 100 bytes of memory while it is worked on


def project_tomogram(
    tomogram: torch.Tensor,
    projection_matrices: torch.Tensor,
    shape: tuple[int, int],
    voxel_spacing: float,
    pixel_spacing: float,
    average: float = 0.0,
    mode: Literal["min", "max"] = "min",
) -> Iterator[torch.Tensor]:
    """Draw the darkest (or brightest) density along every line of sight.

    With the matrices of the tilt images, original or aligned, the pictures have the
    same orientation, scale and centre as those images, so the two can be shown side by
    side. Thin dark structures such as membranes stand out in a minimum intensity
    projection, where a sum along the line would bury them.

    Parameters
    ----------
    tomogram : torch.Tensor
        `(d, h, w)` density, dark on light for `mode="min"`. The extreme of many voxels
        is mostly noise, so smooth the tomogram first, with `smooth_tomogram`.
    projection_matrices : torch.Tensor
        `(t, 4, 4)` matrices from the tomogram to the images, as in `align_tilt_images`.
    shape : tuple of int
        `(h, w)` of the pictures.
    voxel_spacing, pixel_spacing : float
        Of the tomogram and of the pictures, in Angstroms.
    average : float
        Length in Angstroms of a running average along the line of sight, taken before
        the extreme. It favours what extends in depth, such as membranes seen edge-on.
    mode : "min" or "max"
        Which extreme to draw.

    Yields
    ------
    picture : torch.Tensor
        `(h, w)`, one for every matrix, on the device of `tomogram`. NaN where the line
        of sight misses the tomogram.
    """
    if projection_matrices.ndim != 3 or projection_matrices.shape[1:] != (4, 4):
        raise ValueError(
            "expected (t, 4, 4) projection matrices, got shape"
            f" {tuple(projection_matrices.shape)}"
        )
    if mode not in ("min", "max"):
        raise ValueError(f"expected mode 'min' or 'max', got {mode!r}")
    sign = 1.0 if mode == "min" else -1.0
    window = 2 * int(average / voxel_spacing / 2) + 1  # odd, to stay centred
    matrices = projection_matrices.detach().cpu().double()
    tomogram = tomogram.float()
    return (
        _darkest(tomogram, matrix, shape, voxel_spacing, pixel_spacing, window, sign)
        for matrix in matrices
    )


def smooth_tomogram(
    tomogram: torch.Tensor, sigma: float, voxel_spacing: float
) -> torch.Tensor:
    """Blur a tomogram with a Gaussian of standard deviation `sigma`, in Angstroms."""
    width = sigma / voxel_spacing
    reach = math.ceil(3 * width)
    x = torch.arange(-reach, reach + 1, device=tomogram.device)
    kernel = torch.exp(-(x**2) / (2 * max(width, 1e-6) ** 2))
    kernel = kernel / kernel.sum()
    out = tomogram.float()
    for _ in range(3):  # each axis is the last one once
        rows = F.pad(out.flatten(0, 1)[:, None], (reach, reach), mode="replicate")
        out = F.conv1d(rows, kernel[None, None]).view(out.shape).permute(2, 0, 1)
        out = out.contiguous()
    return out


def _darkest(
    tomogram: torch.Tensor,
    matrix: torch.Tensor,
    shape: tuple[int, int],
    voxel_spacing: float,
    pixel_spacing: float,
    window: int,
    sign: float,
) -> torch.Tensor:
    """One picture, from samples a voxel apart along the lines of sight."""
    device = tomogram.device
    size = torch.tensor(tomogram.shape).double()
    centre = torch.tensor([n // 2 for n in tomogram.shape]).double()
    corners = torch.cartesian_prod(*[torch.tensor([0.0, n - 1.0]) for n in size])
    corners = (corners.double() - centre) * voxel_spacing
    depth = corners @ matrix[0, :3] + matrix[0, 3]
    steps = int((depth.max() - depth.min()) / voxel_spacing) + 2
    back = torch.linalg.inv(matrix)
    # from (step, row, column) to voxels
    spacing = torch.tensor([voxel_spacing, pixel_spacing, pixel_spacing]).double()
    first = torch.tensor([float(depth.min()), 0.0, 0.0]).double()
    first[1:] = -torch.tensor([n // 2 for n in shape]).double() * pixel_spacing
    linear = back[:3, :3] * spacing / voxel_spacing
    offset = (back[:3, :3] @ first + back[:3, 3]) / voxel_spacing + centre
    linear, offset = linear.float().to(device), offset.float().to(device)
    last = (size - 1).float().to(device)

    h, w = shape
    step, column = (torch.arange(n, device=device).float() for n in (steps, w))
    n_rows = max(1, SAMPLES_AT_ONCE // (steps * w))
    parts = []
    for row in torch.arange(h, device=device).float().split(n_rows):
        index = torch.stack(torch.meshgrid(step, row, column, indexing="ij"), dim=-1)
        voxel = index @ linear.T + offset
        inside = ((voxel >= 0) & (voxel <= last)).all(dim=-1)
        values = sign * sample_image_3d(tomogram, voxel)
        if window > 1:
            values, inside = _running_mean(values, inside, window)
        values = values.masked_fill(~inside, math.inf)
        nearest = values.amin(dim=0)
        parts.append((sign * nearest).masked_fill(nearest.isinf(), math.nan))
    return torch.cat(parts)


def _running_mean(
    values: torch.Tensor, inside: torch.Tensor, window: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average over `window` steps, only where all of them are inside."""
    kernel = torch.ones(1, 1, window, 1, device=values.device) / window

    def mean(x: torch.Tensor) -> torch.Tensor:
        steps = x.flatten(1)[None, None]
        return F.conv2d(steps, kernel, padding=(window // 2, 0)).view(x.shape)

    return mean(values), mean(inside.float()) > 1 - 0.5 / window
