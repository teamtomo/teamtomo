"""Particles drawn as they lie in the images of a tilt series."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from teamtomo_render_map import render_surface

from .align import align_tilt_images

if TYPE_CHECKING:
    from collections.abc import Iterator

    from teamtomo_render_map import Surface


def render_tilt_images(
    surface: Surface,
    light: torch.Tensor,
    projection_matrices: torch.Tensor,
    rotation: torch.Tensor | None = None,
    size: int = 256,
    scale: float = 1.0,
    **style: Any,
) -> torch.Tensor:
    """Draw a particle as it lies in every image of a tilt series.

    The pictures match crops of `size` pixels around the particle's position in the tilt
    images: same orientation, scale and centre.

    Parameters
    ----------
    surface, light
        As in `teamtomo_render_map.render_surface`.
    projection_matrices : torch.Tensor
        `(t, 3, 3)` or `(t, 4, 4)` matrices from the tomogram to the detector, acting on
        zyx column vectors, such as `TiltSeries.projection_matrices @
        TiltSeries.tomo2sample` of `torch_tilt_series`. Their translations are not used:
        the particle is always in the middle.
    rotation : torch.Tensor, optional
        `(3, 3)` orientation of the particle: the matrix from the map to the tomogram.
    size : int
        Side of the pictures, in pixels.
    scale : float
        Voxel spacing of the map divided by the pixel spacing of the tilt images.
    **style
        `color`, `background`, `outline`, `brightness` or `supersample` of
        `render_surface`.

    Returns
    -------
    images : torch.Tensor
        `(t, size, size, 3)` RGB, from 0 to 1, or `(t, size, size, 4)` with opacity if
        `background` is `None`.
    """
    if projection_matrices.ndim != 3 or projection_matrices.shape[1:] not in (
        (3, 3), (4, 4),
    ):  # fmt: skip
        raise ValueError(
            "expected (t, 3, 3) or (t, 4, 4) projection matrices, got shape"
            f" {tuple(projection_matrices.shape)}"
        )
    poses = projection_matrices[:, :3, :3]
    if rotation is not None:
        poses = poses @ rotation.to(poses)
    images = [
        render_surface(surface, light, pose, size, scale=scale, **style)
        for pose in poses
    ]
    return torch.stack(images)


def render_tilt_series(
    images: torch.Tensor,
    surface: Surface,
    light: torch.Tensor,
    positions: torch.Tensor,
    rotations: torch.Tensor,
    projection_matrices: torch.Tensor,
    tilt_axis_angle: torch.Tensor | float,
    pixel_spacing: float,
    voxel_spacing: float,
    shifts: torch.Tensor | None = None,
    supersample: int = 2,
    outline: float = 1.0,
    **style: Any,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Draw all particles of a tilt series over its images.

    Images and particles are drawn in one frame, in which the sample turns smoothly: the
    shifts are taken out of the images, the tilt axis runs along y, and the middle depth
    of the particles stays in the middle (see `align_tilt_images`).

    Parameters
    ----------
    images : torch.Tensor
        `(t, h, w)` tilt images.
    surface, light
        The particle, as in `teamtomo_render_map.render_surface`.
    positions : torch.Tensor
        `(n, 3)` zyx positions of the particles, in Angstroms from the centre of the
        tomogram.
    rotations : torch.Tensor
        `(n, 3, 3)` matrices from the map to the tomogram.
    projection_matrices, tilt_axis_angle, pixel_spacing
        As in `align_tilt_images`.
    voxel_spacing : float
        Of the map that `surface` came from, in Angstroms.
    shifts : torch.Tensor, optional
        `(n, t, 2)` yx shifts of the particles in the tilt images from refinement, in
        Angstroms, added to their projected positions. Their median in each tilt moves
        the image, and the rest the particle.
    supersample : int
        Pixels drawn per pixel of the picture, in y and in x. Particles are placed on
        these finer pixels.
    outline : float
        Width of the black lines, in pixels of the picture.
    **style
        `color` or `brightness` of `render_surface`.

    Yields
    ------
    image, particles : tuple of torch.Tensor
        For every tilt the `(h, w)` aligned image, and an `(h, w, 4)` picture to lay
        over it: RGB from 0 to 1, and opacity.
    """
    n, n_tilts = len(positions), len(images)
    if shifts is None:
        shifts = torch.zeros(n, n_tilts, 2)
    if shifts.shape != (n, n_tilts, 2) or rotations.shape != (n, 3, 3):
        raise ValueError(
            f"expected ({n}, {n_tilts}, 2) shifts and ({n}, 3, 3) rotations, got shapes"
            f" {tuple(shifts.shape)} and {tuple(rotations.shape)}"
        )
    positions, rotations, shifts = (
        a.detach().cpu().float() for a in (positions, rotations, shifts)
    )
    matrices = projection_matrices.detach().cpu().float().clone()
    centre = torch.zeros(3)
    if n > 0:
        common = shifts.median(dim=0).values
        shifts = shifts - common
        matrices[:, 1:3, 3] += common
        centre[0] = (positions[:, 0].min() + positions[:, 0].max()) / 2
    aligned, new = align_tilt_images(
        images, matrices, tilt_axis_angle, pixel_spacing, centre
    )
    # the shifts turn with the image
    turn = new[:, 1:3, :3] @ torch.linalg.inv(matrices[:, :3, :3])[:, :, 1:3]
    projected = torch.einsum("tij,nj->tni", new[:, :3, :3], positions)
    projected = projected + new[:, None, :3, 3]
    projected[..., 1:] += torch.einsum("tij,ntj->tni", turn, shifts)

    def draw() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        h, w = images.shape[-2:]
        middle = torch.tensor([h // 2, w // 2])
        for image, matrix, zyx in zip(aligned, new, projected, strict=True):
            particles = _draw_particles(
                surface,
                light,
                matrix[:3, :3] @ rotations,
                zyx[:, 0],
                zyx[:, 1:] / pixel_spacing + middle,
                (h, w),
                voxel_spacing / pixel_spacing,
                supersample,
                outline,
                **style,
            )
            yield image, particles

    return draw()


def _draw_particles(
    surface: Surface,
    light: torch.Tensor,
    poses: torch.Tensor,
    depth: torch.Tensor,
    yx: torch.Tensor,
    shape: tuple[int, int],
    scale: float,
    supersample: int,
    outline: float,
    **style: Any,
) -> torch.Tensor:
    """Particles at pixels `yx`, the ones with the smallest depth in front."""
    h, w = (side * supersample for side in shape)
    if len(surface.faces) == 0:
        return torch.zeros(*shape, 4, device=surface.vertices.device)
    centre = torch.tensor([side // 2 for side in surface.shape]).to(surface.vertices)
    radius = float((surface.vertices - centre).norm(dim=-1).max()) * scale + outline
    half = math.ceil(radius * supersample) + 1
    # a margin of a whole picture, so that ones that stick out need no clipping
    margin = 2 * half
    canvas = torch.zeros(
        h + 2 * margin, w + 2 * margin, 4, device=surface.vertices.device
    )
    # the middle of the group of drawn pixels that make up one pixel of the picture
    fine = (yx * supersample + (supersample - 1) / 2).round().long()
    seen = ((fine > -half) & (fine < torch.tensor([h, w]) + half)).all(dim=-1)
    for i in depth.argsort(descending=True).tolist():
        if not seen[i]:
            continue
        picture = render_surface(
            surface,
            light,
            poses[i],
            2 * half,
            background=None,
            outline=outline * supersample,
            supersample=1,
            scale=scale * supersample,
            **style,
        )
        top, left = (fine[i] - half + margin).tolist()
        behind = canvas[top : top + 2 * half, left : left + 2 * half]
        opacity = picture[..., 3:]
        front = torch.cat([picture[..., :3] * opacity, opacity], dim=-1)
        behind.copy_(front + behind * (1 - opacity))
    canvas = canvas[margin : margin + h, margin : margin + w]
    small = F.avg_pool2d(canvas.permute(2, 0, 1), supersample).permute(1, 2, 0)
    return torch.cat(
        [small[..., :3] / small[..., 3:].clamp(min=1e-6), small[..., 3:]], dim=-1
    )
