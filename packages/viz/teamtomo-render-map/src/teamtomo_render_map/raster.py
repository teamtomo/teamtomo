"""Drawing a mesh seen along parallel lines, and the light that reaches it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ._kernels import launch, use_mojo

if TYPE_CHECKING:
    from collections.abc import Iterator

DEPTH_SCALE = 2**30  # depths in [0, 1] are stored as integers, for atomic minima
EMPTY = 2**31 - 1


def raster_depth(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    views: torch.Tensor,
    shape: tuple[int, int],
) -> torch.Tensor:
    """Nearest depth `(n, h, w)` of a mesh in every pixel of every view.

    `views` `(n, 3, 4)` take a zyx1 vertex to its depth, from 0 (near) to 1, row and
    column. Depths are int32, multiplied by `DEPTH_SCALE`; pixels without a triangle
    are `EMPTY`.
    """
    n, (h, w) = len(views), shape
    depth = torch.full((n, h, w), EMPTY, dtype=torch.int32, device=vertices.device)
    if len(faces) and use_mojo(vertices.device):
        launch("depth", (n, len(faces), h, w), 0.0, vertices, faces, views, depth)
        return depth
    for view, out in zip(views, depth, strict=True):
        for pixel, _, _, value in _fragments(vertices, faces, view, shape):
            out.view(-1).scatter_reduce_(0, pixel, value, "amin")
    return depth


def raster_colors(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    view: torch.Tensor,
    depth: torch.Tensor,
    colors: torch.Tensor,
    background: torch.Tensor,
) -> torch.Tensor:
    """Image `(h, w, 3)` of the vertex colours `(v, 3)`, given its `raster_depth`."""
    h, w = depth.shape
    image = background.expand(h, w, 3).contiguous()
    if len(faces) and use_mojo(vertices.device):
        launch(
            "color", (1, len(faces), h, w), 0.0,
            vertices, faces, view[None].contiguous(), depth, colors, image,
        )  # fmt: skip
        return image
    for pixel, face, weights, value in _fragments(vertices, faces, view, (h, w)):
        front = depth.view(-1)[pixel] == value
        color = (weights[front, :, None] * colors[faces[face[front]].long()]).sum(1)
        image.view(-1, 3)[pixel[front]] = color
    return image


def light_from_depth(
    vertices: torch.Tensor,
    normals: torch.Tensor,
    views: torch.Tensor,
    directions: torch.Tensor,
    depth: torch.Tensor,
    bias: float,
) -> torch.Tensor:
    """Light `(v,)` that reaches every vertex from directions spread over a sphere.

    A direction adds the cosine of its angle to the normal, unless `depth`, from its own
    view, has something nearer than the vertex by more than `bias`. The result is 1 for
    a surface that nothing shadows.
    """
    n, h, w = depth.shape
    if len(vertices) and use_mojo(vertices.device):
        light = torch.empty(len(vertices), device=vertices.device)
        launch(
            "light", (n, len(vertices), h, w), bias,
            vertices, normals, views, directions, depth, light,
        )  # fmt: skip
        return light
    total = torch.zeros(len(vertices), device=vertices.device)
    for view, direction, nearest in zip(views, directions, depth, strict=True):
        facing = (-normals @ direction).clamp(min=0)
        z, y, x = (vertices @ view[:, :3].T + view[:, 3]).unbind(-1)
        limit = ((z - bias).clamp(0, 1) * DEPTH_SCALE).int()
        y0, x0 = y.floor(), x.floor()
        for oy, ox in ((0, 0), (0, 1), (1, 0), (1, 1)):
            weight = (1 - (y - y0 - oy).abs()) * (1 - (x - x0 - ox).abs())
            row = (y0.long() + oy).clamp(0, h - 1)
            column = (x0.long() + ox).clamp(0, w - 1)
            total += facing * weight * (nearest[row, column] >= limit)
    return total / (0.25 * n)


def _fragments(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    view: torch.Tensor,
    shape: tuple[int, int],
    batch: int = 20_000,
) -> Iterator[tuple[torch.Tensor, ...]]:
    """Yield pixels covered by triangles: `(pixel, face, weights, depth)`."""
    h, w = shape
    corners = (vertices @ view[:, :3].T + view[:, 3])[faces.long()]
    limit = torch.tensor([h - 1, w - 1], device=vertices.device)
    low = corners[..., 1:].amin(1).ceil().clamp(min=0).long()
    high = torch.minimum(corners[..., 1:].amax(1).floor().long(), limit)
    size = (high - low + 1).clamp(min=0)
    for some in torch.arange(len(faces), device=vertices.device).split(batch):
        number = size[some].prod(-1)
        face = some.repeat_interleave(number)
        start = (number.cumsum(0) - number).repeat_interleave(number)
        k = torch.arange(len(face), device=vertices.device) - start
        yx = low[face] + torch.stack(
            [k // size[face, 1].clamp(min=1), k % size[face, 1].clamp(min=1)], dim=-1
        )
        a, b, c = (corners[face, i, 1:] - yx for i in range(3))
        area = _cross(b - a, c - a)
        wa, wb = _cross(b, c) / area, _cross(c, a) / area
        weights = torch.stack([wa, wb, 1 - wa - wb], dim=-1)
        ok = (weights >= -1e-4).all(-1) & (area != 0)
        face, yx, weights = face[ok], yx[ok], weights[ok]
        z = corners[face, :, 0]
        value = (weights * z).sum(-1).clamp(z.amin(-1), z.amax(-1)).clamp(0, 1)
        yield yx[:, 0] * w + yx[:, 1], face, weights, (value * DEPTH_SCALE).int()


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
