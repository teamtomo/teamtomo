"""Particles drawn as they lie in the images of a tilt series."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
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
        TiltSeries.tomo2stage` of `torch_tilt_series`. Their translations are not used:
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


@dataclass
class Particles:
    """Copies of one map in a tomogram.

    Attributes
    ----------
    surface, light
        The map, as in `teamtomo_render_map.render_surface`.
    voxel_spacing : float
        Of the map, in Angstroms.
    positions : torch.Tensor
        `(n, 3)` zyx, in Angstroms from the centre of the tomogram.
    rotations : torch.Tensor
        `(n, 3, 3)` matrices from the map to the tomogram.
    shifts : torch.Tensor, optional
        `(n, t, 2)` yx shifts in the tilt images from refinement, in Angstroms, added to
        the projected positions.
    """

    surface: Surface
    light: torch.Tensor
    voxel_spacing: float
    positions: torch.Tensor
    rotations: torch.Tensor
    shifts: torch.Tensor | None = None


def render_tilt_series(
    images: torch.Tensor,
    projection_matrices: torch.Tensor,
    pixel_spacing: float,
    tilt_axis_angle: torch.Tensor | float | None = None,
    particles: Particles | None = None,
    align: bool = True,
    **style: Any,
) -> Iterator[torch.Tensor]:
    """Draw a tilt series, aligned or as recorded, with or without its particles.

    This puts `align_tilt_images`, `render_particles` and `lay_over` together. Call them
    yourself for anything else, such as particles that fade in and out.

    Parameters
    ----------
    images, projection_matrices, pixel_spacing, tilt_axis_angle
        As in `align_tilt_images`. The angle is only needed to align.
    particles : Particles, optional
        Drawn over the images.
    align : bool
        Take the shifts and the in-plane rotation out of the images, so that the sample
        turns smoothly about a vertical axis, with the middle depth of the particles in
        the middle. Otherwise the images stay as they are.
    **style
        As in `render_particles`.

    Yields
    ------
    frame : torch.Tensor
        `(h, w, 3)` RGB from 0 to 1, one for every tilt.
    """
    if align:
        if tilt_axis_angle is None:
            raise ValueError("aligning the images needs the tilt_axis_angle")
        centre = torch.zeros(3)
        if particles is not None and len(particles.positions) > 0:
            depth = particles.positions[:, 0]
            centre[0] = (depth.min() + depth.max()) / 2
        images, projection_matrices, shifts = align_tilt_images(
            images,
            projection_matrices,
            tilt_axis_angle,
            pixel_spacing,
            centre,
            None if particles is None else particles.shifts,
        )
        if particles is not None:
            particles = replace(particles, shifts=shifts)
    if particles is None:
        return (lay_over(image) for image in images)
    h, w = images.shape[-2:]
    pictures = render_particles(
        particles, projection_matrices, (h, w), pixel_spacing, **style
    )
    return (
        lay_over(image, picture)
        for image, picture in zip(images, pictures, strict=True)
    )


def render_particles(
    particles: Particles,
    projection_matrices: torch.Tensor,
    shape: tuple[int, int],
    pixel_spacing: float,
    supersample: int = 2,
    outline: float = 1.0,
    **style: Any,
) -> Iterator[torch.Tensor]:
    """Draw all particles as they lie in every image of a tilt series.

    Parameters
    ----------
    particles : Particles
        What to draw. Their shifts must be in the frame of the matrices, like those that
        `align_tilt_images` returns.
    projection_matrices : torch.Tensor
        `(t, 4, 4)` matrices from the tomogram to the images, original or aligned, as in
        `align_tilt_images`.
    shape : tuple of int
        `(h, w)` of the images.
    pixel_spacing : float
        Of the images, in Angstroms.
    supersample : int
        Pixels drawn per pixel of the picture, in y and in x. Particles are placed on
        these finer pixels.
    outline : float
        Width of the black lines, in pixels of the picture.
    **style
        `color` or `brightness` of `teamtomo_render_map.render_surface`.

    Yields
    ------
    picture : torch.Tensor
        `(h, w, 4)` RGB from 0 to 1 and opacity, one for every tilt, on the device of
        the surface.
    """
    matrices = projection_matrices.detach().cpu().float()
    positions = particles.positions.detach().cpu().float()
    rotations = particles.rotations.detach().cpu().float()
    n, n_tilts = len(positions), len(matrices)
    if matrices.shape != (n_tilts, 4, 4) or rotations.shape != (n, 3, 3):
        raise ValueError(
            f"expected (t, 4, 4) projection matrices and ({n}, 3, 3) rotations, got"
            f" shapes {tuple(matrices.shape)} and {tuple(rotations.shape)}"
        )
    projected = torch.einsum("tij,nj->tni", matrices[:, :3, :3], positions)
    projected = projected + matrices[:, None, :3, 3]
    if particles.shifts is not None:
        if particles.shifts.shape != (n, n_tilts, 2):
            raise ValueError(
                f"expected ({n}, {n_tilts}, 2) shifts, got shape"
                f" {tuple(particles.shifts.shape)}"
            )
        projected[..., 1:] += particles.shifts.detach().cpu().float().transpose(0, 1)
    middle = torch.tensor([side // 2 for side in shape])
    return (
        _draw_particles(
            particles.surface,
            particles.light,
            matrix[:3, :3] @ rotations,
            zyx[:, 0],
            zyx[:, 1:] / pixel_spacing + middle,
            shape,
            particles.voxel_spacing / pixel_spacing,
            supersample,
            outline,
            **style,
        )
        for matrix, zyx in zip(matrices, projected, strict=True)
    )


def lay_over(image: torch.Tensor, picture: torch.Tensor | None = None) -> torch.Tensor:
    """Show an image in grey, with a transparent picture over it.

    Parameters
    ----------
    image : torch.Tensor
        `(h, w)` image. Its lowest 0.4% are black and its highest 0.3% white.
    picture : torch.Tensor, optional
        `(h, w, 4)` RGB from 0 to 1 and opacity. Multiply the opacity to fade it.

    Returns
    -------
    frame : torch.Tensor
        `(h, w, 3)` RGB, from 0 to 1, on the device of the image.
    """
    ordered = image.flatten().sort().values
    last = len(ordered) - 1
    black, white = ordered[round(0.004 * last)], ordered[round(0.997 * last)]
    grey = ((image - black) / (white - black).clamp(min=1e-12)).clamp(0, 1)
    frame = grey[..., None].expand(-1, -1, 3)
    if picture is None:
        return frame.clone()
    picture = picture.to(image.device)
    return frame + (picture[..., :3] - frame) * picture[..., 3:]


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
