"""Distance-to-surface geometry for continuum solvent models."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .vdw import DEFAULT_VDW_RADIUS_A, _resolve_atom_radii

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch_calculate_electrostatic_potential.grid import GridConfig

# Sentinel for voxels never updated by an atom neighborhood.
_DIST_INIT = 1.0e6

# Cap on (centres x stencil offsets) per batch. At about 100 bytes per candidate
# this bounds the working memory of a batch near 1 GB at any voxel size.
_MAX_CANDIDATES = 2**23


def voxel_centers_zyx(grid_config: GridConfig) -> torch.Tensor:
    """Return voxel-center coordinates for a 3D ``GridConfig``.

    Parameters
    ----------
    grid_config : GridConfig
        Must be three-dimensional.

    Returns
    -------
    torch.Tensor
        Shape ``(D, H, W, 3)`` in Angstroms (ZYX).
    """
    if grid_config.ndim != 3:
        raise ValueError(
            f"solvent geometry requires a 3D grid, got ndim={grid_config.ndim}"
        )
    shape = tuple(int(s) for s in grid_config.grid_shape.tolist())
    axes = [
        grid_config.left_bottom_point[axis]
        + torch.arange(shape[axis], device=grid_config.device, dtype=grid_config.dtype)
        * grid_config.voxel_size[axis]
        for axis in range(3)
    ]
    zz, yy, xx = torch.meshgrid(*axes, indexing="ij")
    return torch.stack((zz, yy, xx), dim=-1)


def distance_to_surface(
    positions_zyx: torch.Tensor,
    atomic_numbers: torch.Tensor,
    grid_config: GridConfig,
    *,
    r_asymptote: float = 7.5,
    batch_size: int = 256,
    vdw_radii: Mapping[int, float] | None = None,
    default_radius: float | None = DEFAULT_VDW_RADIUS_A,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimum surface distance and nearest atomic number on a 3D grid.

    Surface distance is ``|x - atom| - radius(Z)``. Only voxels closer than
    ``r_asymptote`` to an atom's surface are updated; the rest keep a large
    positive distance (treated as bulk solvent). Atoms whose radius is ``<= 0``
    take no part, which is how `SHANG_SIGWORTH_RADII_A` ignores hydrogens.
    When two atoms are equally close, the one listed first wins.

    Enclosed cavities are not flood-filled; voids can receive solvent density.

    Parameters
    ----------
    positions_zyx : torch.Tensor
        Atom positions in Angstroms, shape ``(n_atoms, 3)``.
    atomic_numbers : torch.Tensor
        Atomic numbers, shape ``(n_atoms,)``.
    grid_config : GridConfig
        Three-dimensional output grid.
    r_asymptote : float
        Distance beyond each atom's surface (Angstroms) within which voxels are
        updated.
    batch_size : int
        Maximum number of atoms processed together. Fine grids, where each atom
        reaches many voxels, use smaller batches to bound the memory.
    vdw_radii : Mapping[int, float] | None
        Radius table keyed by atomic number. Defaults to `VDW_RADII_A`.
    default_radius : float | None
        Radius for elements missing from ``vdw_radii``, with a warning that
        names them. ``None`` skips those atoms instead.

    Returns
    -------
    dist_map : torch.Tensor
        Minimum surface distance in Angstroms, shape ``(D, H, W)``.
    nearest_atomic_numbers : torch.Tensor
        Atomic number of the nearest surface atom, shape ``(D, H, W)``, int64.
        Unvisited voxels are ``0``.
    """
    if positions_zyx.ndim != 2 or positions_zyx.shape[-1] != 3:
        raise ValueError("positions_zyx must have shape (n_atoms, 3)")
    if atomic_numbers.ndim != 1 or atomic_numbers.shape[0] != positions_zyx.shape[0]:
        raise ValueError("atomic_numbers must have shape (n_atoms,)")
    if grid_config.ndim != 3:
        raise ValueError(
            f"solvent geometry requires a 3D grid, got ndim={grid_config.ndim}"
        )
    if r_asymptote <= 0:
        raise ValueError("r_asymptote must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    device = grid_config.device
    dtype = grid_config.dtype
    positions = positions_zyx.to(device=device, dtype=dtype)
    z_numbers = atomic_numbers.to(device=device, dtype=torch.int64)
    radii = _resolve_atom_radii(
        z_numbers,
        radii=vdw_radii,
        default_radius=default_radius,
        device=device,
        dtype=dtype,
    )

    shape = tuple(int(s) for s in grid_config.grid_shape.tolist())
    n_voxels = math.prod(shape)
    # One extra slot at the end collects writes from out-of-range candidates.
    dist_flat = torch.full((n_voxels + 1,), _DIST_INIT, device=device, dtype=dtype)

    keep = radii > 0
    if not bool(keep.any()):
        return (
            dist_flat[:-1].reshape(shape),
            torch.zeros(shape, device=device, dtype=torch.int64),
        )
    positions, z_numbers, radii = positions[keep], z_numbers[keep], radii[keep]
    n_atoms = positions.shape[0]
    stencil = _ball_offsets(
        r_asymptote + float(radii.max()), grid_config.voxel_size, device
    )
    batch_size = _limit_batch_size(batch_size, stencil.shape[0])

    # Pass 1: minimum surface distance per voxel.
    for start in range(0, n_atoms, batch_size):
        stop = min(start + batch_size, n_atoms)
        flat, dist = _chunk_candidates(
            positions[start:stop],
            radii[start:stop],
            stencil,
            grid_config,
            r_asymptote=r_asymptote,
            n_voxels=n_voxels,
        )
        dist_flat.scatter_reduce_(0, flat.reshape(-1), dist.reshape(-1), "amin")

    # Pass 2: lowest atom index reaching that minimum (first-listed atom wins).
    # MPS has no scatter-min for int64, so the indices are int32.
    nearest_index = torch.full(
        (n_voxels + 1,), n_atoms, device=device, dtype=torch.int32
    )
    for start in range(0, n_atoms, batch_size):
        stop = min(start + batch_size, n_atoms)
        flat, dist = _chunk_candidates(
            positions[start:stop],
            radii[start:stop],
            stencil,
            grid_config,
            r_asymptote=r_asymptote,
            n_voxels=n_voxels,
        )
        atom_index = torch.arange(start, stop, device=device, dtype=torch.int32)
        atom_index = atom_index[:, None]
        atom_index = torch.where(
            dist == dist_flat[flat], atom_index, torch.full_like(atom_index, n_atoms)
        )
        nearest_index.scatter_reduce_(
            0, flat.reshape(-1), atom_index.reshape(-1), "amin"
        )

    # Index n_atoms (unvisited) maps to Z = 0.
    z_lookup = torch.cat([z_numbers, z_numbers.new_zeros(1)])
    nearest_z = z_lookup[nearest_index[:-1].to(torch.int64)]
    return dist_flat[:-1].reshape(shape), nearest_z.reshape(shape)


def _limit_batch_size(batch_size: int, n_offsets: int) -> int:
    """Largest batch up to ``batch_size`` that stays within `_MAX_CANDIDATES`."""
    return max(1, min(batch_size, _MAX_CANDIDATES // n_offsets))


def _ball_offsets(
    radius: float, voxel_size: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Integer ZYX voxel offsets that can lie within ``radius`` of a point.

    The point is snapped to its nearest voxel, so offsets are kept up to half
    a voxel diagonal beyond ``radius``.

    Returns
    -------
    torch.Tensor
        Shape ``(n_offsets, 3)``, int64.
    """
    # MPS has no float64 and cannot cast to it while copying to the CPU, so the
    # copy and the cast are separate steps.
    spacing = voxel_size.cpu().to(torch.float64)
    reach = radius + 0.5 * float(torch.linalg.norm(spacing))
    half_widths = [math.ceil(reach / s) for s in spacing.tolist()]
    axes = [torch.arange(-k, k + 1) for k in half_widths]
    offsets = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    keep = torch.linalg.norm(offsets * spacing, dim=-1) <= reach
    return offsets[keep].to(device)


def _flat_index(
    index_zyx: torch.Tensor, grid_shape: torch.Tensor, n_voxels: int
) -> torch.Tensor:
    """Row-major flat index, or ``n_voxels`` for indices outside the grid."""
    in_grid = ((index_zyx >= 0) & (index_zyx < grid_shape)).all(dim=-1)
    z, y, x = index_zyx.unbind(dim=-1)
    flat = (z * grid_shape[1] + y) * grid_shape[2] + x
    return torch.where(in_grid, flat, torch.full_like(flat, n_voxels))


def _chunk_candidates(
    centers: torch.Tensor,
    radii: torch.Tensor,
    stencil: torch.Tensor,
    grid_config: GridConfig,
    r_asymptote: float,
    n_voxels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Surface distances from a chunk of atoms to the voxels around them.

    Returns
    -------
    flat : torch.Tensor
        Flat voxel index, shape ``(n_chunk, n_offsets)``. Candidates outside the
        grid or not within ``r_asymptote`` of the surface point at the spare
        slot ``n_voxels``.
    dist : torch.Tensor
        Surface distance, shape ``(n_chunk, n_offsets)``.
    """
    voxel_size = grid_config.voxel_size
    left = grid_config.left_bottom_point
    base = torch.round((centers - left) / voxel_size).to(torch.int64)
    index = base[:, None, :] + stencil[None, :, :]
    coords = left + index.to(centers.dtype) * voxel_size
    delta = coords - centers[:, None, :]
    dist = (
        torch.sqrt(delta[..., 0] ** 2 + delta[..., 1] ** 2 + delta[..., 2] ** 2)
        - radii[:, None]
    )
    flat = _flat_index(index, grid_config.grid_shape, n_voxels)
    flat = torch.where(dist < r_asymptote, flat, torch.full_like(flat, n_voxels))
    return flat, dist
