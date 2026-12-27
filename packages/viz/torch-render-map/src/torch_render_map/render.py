"""Pictures of maps: white density, soft light and outlines."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .marching_cubes import Surface, marching_cubes, remove_dust
from .raster import DEPTH_SCALE, light_from_depth, raster_colors, raster_depth

Color = tuple[float, float, float]


def render_map(
    volume: torch.Tensor,
    level: float | None = None,
    rotation: torch.Tensor | None = None,
    size: int = 1000,
    color: Color = (1.0, 1.0, 1.0),
    background: Color = (1.0, 1.0, 1.0),
    outline: float = 1.5,
    dust: float = 0.0,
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
        from the viewer.
    size : int
        Side of the square picture, in pixels.
    color, background : tuple of float
        RGB, from 0 to 1.
    outline : float
        Width of the black lines around the surface and its folds, in pixels.
    dust : float
        Leave out separate pieces that are smaller than this, in voxels.

    Returns
    -------
    image : torch.Tensor
        `(size, size, 3)` RGB, from 0 to 1, on the device of `volume`.
    """
    if level is None:
        level = _level_of_fraction(volume, 0.01)
    surface = marching_cubes(volume, level)
    if dust > 0:
        surface = remove_dust(surface, dust)
    light = soft_light(surface)
    return render_surface(surface, light, rotation, size, color, background, outline)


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
    background: Color = (1.0, 1.0, 1.0),
    outline: float = 1.5,
    brightness: float = 1.2,
    supersample: int = 3,
) -> torch.Tensor:
    """Draw a lit surface.

    Parameters
    ----------
    surface : Surface
        The mesh.
    light : torch.Tensor
        `(v,)` light on every vertex, from `soft_light`.
    rotation, size, background, outline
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
        `(size, size, 3)` RGB, from 0 to 1.
    """
    device = surface.vertices.device
    paper = torch.tensor(background, dtype=torch.float32, device=device)
    if len(surface.faces) == 0:
        return paper.expand(size, size, 3).clone()
    if rotation is None:
        rotation = torch.eye(3)
    rotation = rotation.to(device, torch.float32)
    fine = size * supersample
    view = _views(surface.vertices, rotation[None], fine)
    stored = raster_depth(surface.vertices, surface.faces, view, (fine, fine))
    colors = torch.as_tensor(color, dtype=torch.float32, device=device)
    colors = (colors * (brightness * light)[:, None]).clamp(0, 1).contiguous()
    image = raster_colors(
        surface.vertices, surface.faces, view[0], stored[0], colors, paper
    )
    depth = (stored[0].float() / DEPTH_SCALE).clamp(max=1)
    # the far half fades into the background, which shows what is in front
    fade = (2 * (1 - depth)).clamp(0, 1)[..., None]
    image = paper + (image - paper) * fade
    if outline > 0:
        # writing through a boolean index sometimes hits the wrong pixels on MPS
        line = _outline(depth, outline * supersample)
        image = image.masked_fill(line[..., None], 0)
    return F.avg_pool2d(image.permute(2, 0, 1), supersample).permute(1, 2, 0)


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
