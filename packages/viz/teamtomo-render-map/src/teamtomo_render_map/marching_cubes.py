"""Marching cubes: the surface of a map at one density level."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ._cases import EDGES, triangle_table
from ._kernels import launch, use_mojo


@dataclass
class Surface:
    """A triangle mesh. Positions are zyx, in voxels of the map it came from.

    Attributes
    ----------
    vertices : torch.Tensor
        `(v, 3)` positions; triangles that meet share their vertices.
    normals : torch.Tensor
        `(v, 3)` unit vectors that point away from the density.
    faces : torch.Tensor
        `(f, 3)` int32 vertex indices, counter-clockwise seen from outside, with
        x, y and z right-handed.
    shape : tuple[int, int, int]
        Shape of the map. Its centre is voxel `n // 2` of each axis.
    """

    vertices: torch.Tensor
    normals: torch.Tensor
    faces: torch.Tensor
    shape: tuple[int, int, int]


def marching_cubes(volume: torch.Tensor, level: float) -> Surface:
    """Extract the surface where a map crosses a density level.

    The surface is closed, except where it leaves the map.

    Parameters
    ----------
    volume : torch.Tensor
        `(d, h, w)` map.
    level : float
        Density of the surface; higher values are inside.

    Returns
    -------
    surface : Surface
        The mesh, on the device of `volume`.
    """
    if volume.ndim != 3 or min(volume.shape) < 2:
        raise ValueError(f"expected a (d, h, w) map, got shape {tuple(volume.shape)}")
    volume = volume.detach().float().contiguous()
    if use_mojo(volume.device):
        return _marching_cubes_mojo(volume, level)
    return _marching_cubes_torch(volume, level)


def _marching_cubes_mojo(volume: torch.Tensor, level: float) -> Surface:
    device = volume.device
    d, h, w = volume.shape
    count, edges = (table.to(device) for table in triangle_table())
    counts = torch.empty(d * h, 4, dtype=torch.int32, device=device)
    sizes = (d, h, w, 0)
    launch("count_rows", sizes, level, volume, count, counts)
    end = counts.cumsum(dim=0, dtype=torch.int32)
    nx, ny, nz, n_faces = end[-1].tolist()
    # vertices on edges along x come first, then y, then z
    start = torch.tensor([0, nx, nx + ny, 0], dtype=torch.int32, device=device)
    first = (end - counts + start).contiguous()
    vertices = torch.empty(nx + ny + nz, 3, device=device)
    normals = torch.empty_like(vertices)
    faces = torch.empty(n_faces, 3, dtype=torch.int32, device=device)
    if n_faces == 0 and volume.amin() <= level < volume.amax():
        raise RuntimeError(
            "the GPU kernel found no surface in a map that crosses the level: it "
            "could not read or write its buffers, which can happen on Metal when "
            "memory is short"
        )
    if n_faces > 0:
        launch(
            "emit_rows", sizes, level,
            volume, count, edges, counts, first, vertices, normals, faces,
        )  # fmt: skip
    return Surface(vertices, normals, faces, (d, h, w))


def _marching_cubes_torch(volume: torch.Tensor, level: float) -> Surface:
    device = volume.device
    inside = volume > level
    gradient = _gradient(volume)
    vertices, normals, index = [], [], {}
    total = 0
    for axis in (2, 1, 0):
        n = volume.shape[axis]
        cut = inside.narrow(axis, 0, n - 1) != inside.narrow(axis, 1, n - 1)
        at = cut.nonzero()
        step = torch.zeros(3, dtype=torch.long, device=device)
        step[axis] = 1
        low, high = tuple(at.T), tuple((at + step).T)
        t = ((level - volume[low]) / (volume[high] - volume[low]))[:, None]
        vertices.append(at + t * step)
        normals.append(-((1 - t) * gradient[low] + t * gradient[high]))
        number = torch.zeros(volume.shape, dtype=torch.int32, device=device)
        number[low] = torch.arange(len(at), dtype=torch.int32, device=device) + total
        index[axis] = number
        total += len(at)

    corner = [slice(None, -1), slice(1, None)]
    case = torch.zeros([n - 1 for n in volume.shape], dtype=torch.long, device=device)
    for i in range(8):
        case |= inside[corner[i >> 2], corner[i >> 1 & 1], corner[i & 1]].long() << i
    count, edges = (table.to(device) for table in triangle_table())
    cells = (count[case] > 0).nonzero()
    case = case[tuple(cells.T)]
    ends = torch.tensor(EDGES, device=device)
    axes = [2 - int(b - a).bit_length() + 1 for a, b in EDGES]
    of_edge = torch.stack(
        [
            index[axis][tuple((cells + torch.stack([a >> 2, a >> 1 & 1, a & 1])).T)]
            for axis, (a, _) in zip(axes, ends, strict=True)
        ],
        dim=1,
    )
    faces = of_edge.gather(1, edges[case].flatten(1).long()).view(-1, 5, 3)
    keep = torch.arange(5, device=device) < count[case][:, None]
    return Surface(
        torch.cat(vertices),
        F.normalize(torch.cat(normals), dim=-1),
        faces[keep],
        (volume.shape[0], volume.shape[1], volume.shape[2]),
    )


def remove_dust(surface: Surface, size: float) -> Surface:
    """Drop the separate pieces of a surface that are smaller than `size` voxels.

    Parameters
    ----------
    surface : Surface
        The mesh.
    size : float
        Pieces whose extent is below this along z, y and x are dropped.

    Returns
    -------
    surface : Surface
        The remaining pieces.
    """
    vertices, faces = surface.vertices, surface.faces.long()
    n = len(vertices)
    piece = torch.arange(n, dtype=torch.int32, device=vertices.device)
    while True:
        # every vertex, and the one it is named after, takes the lowest name in reach
        lowest = piece[faces].amin(dim=1, keepdim=True).expand(-1, 3).reshape(-1)
        new = piece.scatter_reduce(0, piece[faces.reshape(-1)].long(), lowest, "amin")
        new = new.scatter_reduce(0, faces.reshape(-1), lowest, "amin")
        new = new[new.long()]
        if torch.equal(new, piece):
            break
        piece = new
    piece = piece.long()
    index = piece[:, None].expand(-1, 3)
    high = torch.full_like(vertices, -torch.inf)
    high = high.scatter_reduce(0, index, vertices, "amax")
    low = torch.full_like(vertices, torch.inf)
    low = low.scatter_reduce(0, index, vertices, "amin")
    keep = ((high - low).amax(dim=-1) >= size)[piece]
    number = (keep.cumsum(0) - 1).int()
    return Surface(
        vertices[keep],
        surface.normals[keep],
        number[surface.faces[keep[faces[:, 0]]].long()].contiguous(),
        surface.shape,
    )


def _gradient(volume: torch.Tensor) -> torch.Tensor:
    """Central differences, one-sided at the faces of the map: `(d, h, w, 3)`."""
    return torch.stack(torch.gradient(volume), dim=-1)
