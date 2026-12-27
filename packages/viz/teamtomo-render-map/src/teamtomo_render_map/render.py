"""Pictures of maps: white density, soft light and outlines."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .marching_cubes import Surface, marching_cubes, remove_dust
from .raster import DEPTH_SCALE, EMPTY, light_from_depth, raster_colors, raster_depth

Color = tuple[float, float, float]


def render_map(
    volume: torch.Tensor,
    level: float | None = None,
    rotation: torch.Tensor | None = None,
    size: int = 1000,
    color: Color = (1.0, 1.0, 1.0),
    background: Color | None = (1.0, 1.0, 1.0),
    outline: float = 1.5,
    dust: float = 0.0,
    scale: float | None = None,
) -> torch.Tensor:
    """Draw the surface of a map.

    Parameters
    ----------
    volume : torch.Tensor
        `(d, h, w)` map with cubic voxels.
    level : float, optional
        Density of the surface. By default 1% of the voxels are inside it.
    rotation : torch.Tensor, optional
        `(3, 3)` matrix that turns the map about its centre before it is drawn, acting
        on zyx column vectors. The view is along z: x points right, y down and z away
        from the viewer. The same matrix gives `torch_fourier_slice.project_3d_to_2d`
        the projection in the same orientation.
    size : int
        Side of the square picture, in pixels.
    color, background : tuple of float
        RGB, from 0 to 1. The far half of the surface fades into the background. With
        `None` as background nothing fades and the picture is transparent around the
        surface, to lay over an image.
    outline : float
        Width of the black lines around the surface and its folds, in pixels.
    dust : float
        Leave out separate pieces that are smaller than this, in voxels.
    scale : float, optional
        Pixels of the picture per voxel. The centre of the map, voxel `n // 2`, is then
        drawn at pixel `size // 2`, so the picture lies exactly over an image of the
        particle. By default the surface is centred and fills the picture.

    Returns
    -------
    image : torch.Tensor
        `(size, size, 3)` RGB, from 0 to 1, on the device of `volume`. A fourth channel
        holds the opacity if `background` is `None`.
    """
    if level is None:
        level = _level_of_fraction(volume, 0.01)
    surface = marching_cubes(volume, level)
    if dust > 0:
        surface = remove_dust(surface, dust)
    light = soft_light(surface)
    return render_surface(
        surface, light, rotation, size, color, background, outline, scale=scale
    )


def soft_light(
    surface: Surface, directions: int = 64, size: int = 128, bias: float = 0.01
) -> torch.Tensor:
    """Light that reaches every vertex when it comes evenly from all around.

    The surface shadows itself: crevices are dark and exposed parts bright. This is the
    ambient shadowing of ChimeraX's soft lighting. It does not depend on the view, so
    one result serves every picture of a surface.

    Parameters
    ----------
    surface : Surface
        The mesh.
    directions : int
        Number of light directions.
    size : int
        Side in pixels of the depth map of each direction. Fewer give softer shadows.
    bias : float
        How much nearer to the light, as a fraction of the surface's diameter, something
        must be to shadow a vertex.

    Returns
    -------
    light : torch.Tensor
        `(v,)`, 1 where nothing shadows the surface.
    """
    if len(surface.faces) == 0:
        return torch.ones_like(surface.vertices[:, 0])
    device = surface.vertices.device
    toward = _sphere_points(directions).to(device)
    views = _views(surface.vertices, _frames(toward), size)
    depth = raster_depth(surface.vertices, surface.faces, views, (size, size))
    return light_from_depth(
        surface.vertices, surface.normals, views, toward, depth, bias
    )


def render_surface(
    surface: Surface,
    light: torch.Tensor,
    rotation: torch.Tensor | None = None,
    size: int = 1000,
    color: Color | torch.Tensor = (1.0, 1.0, 1.0),
    background: Color | None = (1.0, 1.0, 1.0),
    outline: float = 1.5,
    brightness: float = 1.2,
    supersample: int = 3,
    scale: float | None = None,
) -> torch.Tensor:
    """Draw a lit surface.

    Parameters
    ----------
    surface : Surface
        The mesh.
    light : torch.Tensor
        `(v,)` light on every vertex, from `soft_light`.
    rotation, size, background, outline, scale
        As in `render_map`.
    color : tuple of float or torch.Tensor
        RGB, one for the surface or `(v, 3)` for its vertices.
    brightness : float
        Factor on the light.
    supersample : int
        Pixels drawn per pixel of the picture, in y and in x.

    Returns
    -------
    image : torch.Tensor
        `(size, size, 3)` RGB, from 0 to 1, or `(size, size, 4)` with opacity if
        `background` is `None`.
    """
    device = surface.vertices.device
    clear = background is None
    paper = torch.tensor(background or (0, 0, 0), dtype=torch.float32, device=device)
    if len(surface.faces) == 0:
        return paper.new_zeros(size, size, 4) if clear else paper.repeat(size, size, 1)
    if rotation is None:
        rotation = torch.eye(3)
    rotation = rotation.to(device, torch.float32)
    fine = size * supersample
    if scale is None:
        view = _views(surface.vertices, rotation[None], fine)
    else:
        view = _view_at_scale(surface, rotation, size, scale, supersample)
    stored = raster_depth(surface.vertices, surface.faces, view, (fine, fine))
    colors = torch.as_tensor(color, dtype=torch.float32, device=device)
    colors = (colors * (brightness * light)[:, None]).clamp(0, 1).contiguous()
    image = raster_colors(
        surface.vertices, surface.faces, view[0], stored[0], colors, paper
    )
    depth = (stored[0].float() / DEPTH_SCALE).clamp(max=1)
    drawn = stored[0] != EMPTY
    if not clear:
        # the far half fades into the background, which shows what is in front
        fade = (2 * (1 - depth)).clamp(0, 1)[..., None]
        image = paper + (image - paper) * fade
    if outline > 0:
        # writing through a boolean index sometimes hits the wrong pixels on MPS
        line = _outline(depth, outline * supersample)
        image = image.masked_fill(line[..., None], 0)
        drawn = drawn | line
    if clear:
        # undrawn pixels are 0, so this averages the colour of the drawn ones
        image = torch.cat([image, drawn[..., None].float()], dim=-1)
    image = F.avg_pool2d(image.permute(2, 0, 1), supersample).permute(1, 2, 0)
    if clear:
        color, opacity = image[..., :3], image[..., 3:]
        image = torch.cat([color / opacity.clamp(min=1e-6), opacity], dim=-1)
    return image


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
        As in `render_surface`.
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


def _outline(depth: torch.Tensor, width: float, jump: float = 0.03) -> torch.Tensor:
    """Pixels within `width` of something nearer to the viewer by more than `jump`."""
    r = int(width)
    h, w = depth.shape
    padded = F.pad(depth[None, None], (r, r, r, r), value=1.0)[0, 0]
    nearest = depth.clone()
    for y in range(-r, r + 1):
        for x in range(-r, r + 1):
            if x * x + y * y <= width * width:
                moved = padded[r + y : r + y + h, r + x : r + x + w]
                torch.minimum(nearest, moved, out=nearest)
    return depth - nearest > jump


def _views(vertices: torch.Tensor, rotations: torch.Tensor, size: int) -> torch.Tensor:
    """`(n, 3, 4)` maps from zyx1 to depth, row and column for rotated vertices.

    Every view fits the sphere around the surface, so its scale never changes.
    """
    centre = (vertices.amin(0) + vertices.amax(0)) / 2
    radius = (vertices - centre).norm(dim=-1).max() * 1.02
    scale = torch.stack([0.5 / radius, *[0.5 * size / radius] * 2])
    middle = torch.tensor([0.5, *[(size - 1) / 2] * 2], device=vertices.device)
    linear = scale[:, None] * rotations
    return torch.cat([linear, (middle - linear @ centre)[..., None]], dim=-1)


def _view_at_scale(
    surface: Surface, rotation: torch.Tensor, size: int, scale: float, supersample: int
) -> torch.Tensor:
    """`(1, 3, 4)` view as in `_views`, with the map's centre at pixel `size // 2`."""
    vertices = surface.vertices
    centre = torch.tensor([n // 2 for n in surface.shape]).to(vertices)
    radius = (vertices - centre).norm(dim=-1).max() * 1.02
    yx = scale * supersample
    linear = torch.stack([0.5 / radius, *[radius.new_tensor(yx)] * 2])[:, None]
    linear = linear * rotation
    # the middle of the group of drawn pixels that make up one pixel of the picture
    pixel = (size // 2) * supersample + (supersample - 1) / 2
    middle = torch.tensor([0.5, pixel, pixel], device=vertices.device)
    return torch.cat([linear, (middle - linear @ centre)[:, None]], dim=-1)[None]


def _frames(directions: torch.Tensor) -> torch.Tensor:
    """Rotations whose view looks along each direction: `(n, 3, 3)`, zyx."""
    across = torch.zeros_like(directions)
    across[torch.arange(len(directions)), directions.abs().argmin(dim=-1)] = 1
    y = F.normalize(torch.linalg.cross(directions, across), dim=-1)
    return torch.stack([directions, y, torch.linalg.cross(y, directions)], dim=1)


def _sphere_points(n: int) -> torch.Tensor:
    """`n` evenly spread unit vectors, on a spiral (Bauer, 2000)."""
    polar = torch.acos((2 * torch.arange(n) + 1) / n - 1)
    turn = polar * math.sqrt(n * math.pi)
    return torch.stack(
        [polar.cos(), polar.sin() * turn.sin(), polar.sin() * turn.cos()], dim=-1
    )


def _level_of_fraction(volume: torch.Tensor, fraction: float) -> float:
    """Density that a fraction of the voxels exceed."""
    values = volume.detach().flatten().float()
    k = max(1, int(fraction * len(values)))
    return float(values.cpu().kthvalue(len(values) - k + 1).values)
