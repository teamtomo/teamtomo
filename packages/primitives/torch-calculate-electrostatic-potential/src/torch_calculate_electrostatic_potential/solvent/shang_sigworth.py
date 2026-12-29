"""Shang & Sigworth (2012) continuum solvent density."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .geometry import _ball_offsets, _flat_index, _limit_batch_size
from .vdw import DEFAULT_VDW_RADIUS_A, SHANG_SIGWORTH_RADII_A, _resolve_atom_radii

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


# Table 1, Shang & Sigworth, J Struct Biol 180 (2012).
@dataclass(frozen=True)
class _ShangSigworthParams:
    a2: float
    a3: float
    r1: float
    r2: float
    r3: float
    sig1: float
    sig2: float
    sig3: float


_POLAR = _ShangSigworthParams(
    a2=0.2,
    a3=-0.15,
    r1=0.5,
    r2=1.7,
    r3=1.7,
    sig1=1.0,
    sig2=1.77,
    sig3=1.06,
)
_NONPOLAR = _ShangSigworthParams(
    a2=0.15,
    a3=-0.12,
    r1=1.0,
    r2=2.2,
    r3=3.6,
    sig1=1.0,
    sig2=1.77,
    sig3=0.85,
)

# Carbon uses the nonpolar profile; every other element uses the polar one (Fig. 2).
_NONPOLAR_ATOMIC_NUMBER = 6
_SQRT2 = math.sqrt(2.0)


def _density_from_params(
    rad_dist: torch.Tensor, params: _ShangSigworthParams
) -> torch.Tensor:
    """Eq. 1, Shang & Sigworth (2012)."""
    erf_term = 0.5 + 0.5 * torch.erf((rad_dist - params.r1) / (_SQRT2 * params.sig1))
    g2 = params.a2 * torch.exp(-((rad_dist - params.r2) ** 2) / (2.0 * params.sig2**2))
    g3 = params.a3 * torch.exp(-((rad_dist - params.r3) ** 2) / (2.0 * params.sig3**2))
    return erf_term + g2 + g3


def shang_sigworth_density(
    dist_map: torch.Tensor,
    nearest_atomic_numbers: torch.Tensor,
) -> torch.Tensor:
    """Normalized continuum water density from surface distance.

    Density asymptotes to ~1 in bulk solvent. Carbon (Z=6) uses the nonpolar
    Table-1 parameters; all other nearest atoms use the polar set.

    Parameters
    ----------
    dist_map : torch.Tensor
        Surface distances in Angstroms.
    nearest_atomic_numbers : torch.Tensor
        Nearest-atom Z map (same shape as ``dist_map``).

    Returns
    -------
    torch.Tensor
        Relative water density (dimensionless), same shape as ``dist_map``.
    """
    if dist_map.shape != nearest_atomic_numbers.shape:
        raise ValueError(
            "dist_map and nearest_atomic_numbers must have the same shape, "
            f"got {tuple(dist_map.shape)} and {tuple(nearest_atomic_numbers.shape)}"
        )
    polar = _density_from_params(dist_map, _POLAR)
    nonpolar = _density_from_params(dist_map, _NONPOLAR)
    is_nonpolar = nearest_atomic_numbers == _NONPOLAR_ATOMIC_NUMBER
    # Unvisited voxels (Z=0) use polar bulk profile (rho→1 for large dist).
    return torch.where(is_nonpolar, nonpolar, polar)


# Mask construction: Results, "A model for water density", and Fig. 3.
SHANG_SIGWORTH_PROBE_RADIUS_A = 1.7
_BOUNDARY_WIDTH_A = 1.8


def _default_boundary_width(voxel_size: torch.Tensor) -> float:
    """Width of the band of boundary points used by the shrink step.

    Fig. 3 uses 1.8 Angstroms on a 1 Angstrom grid, chosen to exceed sqrt(3)
    times the grid spacing so that the band has no gaps (the PMC text drops the
    radical, but 1.8 > sqrt(3) = 1.73). Coarser grids scale it with the largest
    voxel dimension.
    """
    return _BOUNDARY_WIDTH_A * max(1.0, float(voxel_size.max()))


def shang_sigworth_mask(
    dist_map: torch.Tensor,
    nearest_atomic_numbers: torch.Tensor,
    voxel_size: float | Sequence[float] | torch.Tensor,
    *,
    probe_radius: float = SHANG_SIGWORTH_PROBE_RADIUS_A,
    boundary_width: float | None = None,
    vdw_radii: Mapping[int, float] | None = None,
    default_radius: float | None = DEFAULT_VDW_RADIUS_A,
    batch_size: int = 2048,
) -> torch.Tensor:
    """Protein-interior mask m(r) of Shang & Sigworth (2012), Fig. 3.

    Built in two steps:

    1. Probe: ``m = 0`` within ``probe_radius`` of the van der Waals surface
       (``dist_map < probe_radius``), ``m = 1`` elsewhere.
    2. Shrink: every boundary point ``b`` with
       ``probe_radius <= dist_map < probe_radius + boundary_width`` sets
       ``m = 1`` at all grid points within ``r_shrink(b)`` of ``b``, where
       ``r_shrink(b) = dist_map(b) + radius(nearest atom)`` is the distance
       from ``b`` to the centre of its nearest atom.

    The result is 0 in the protein interior and 1 from the centres of the
    surface atoms outward, so the hydration profile of Eq. 1, not the mask,
    describes the water at the protein surface. Cavities wide enough to hold
    boundary points are filled with water.

    Warnings
    --------
    The mask is only correct for a ``dist_map`` computed with matching settings,
    and a mismatch cannot be detected here. Call `distance_to_surface` with:

    - the same ``vdw_radii`` and ``default_radius``. The defaults differ: pass
      ``vdw_radii=SHANG_SIGWORTH_RADII_A`` there to match the default here.
      Otherwise ``r_shrink`` is wrong.
    - ``r_asymptote >= probe_radius + boundary_width``. Otherwise the boundary
      band is cut short and too much volume stays excluded.

    `solvent_potential_from_structure_3d` takes care of both.

    Parameters
    ----------
    dist_map : torch.Tensor
        Surface distances in Angstroms, shape ``(D, H, W)``, from
        `distance_to_surface` with settings that match this call (see Warnings).
    nearest_atomic_numbers : torch.Tensor
        Nearest-atom Z map, same shape as ``dist_map``.
    voxel_size : float | Sequence[float] | torch.Tensor
        Voxel size in Angstroms, one value or ZYX.
    probe_radius : float
        Probe radius in Angstroms (1.7 in the paper).
    boundary_width : float | None
        Thickness of the boundary band in Angstroms. Defaults to 1.8, scaled
        up with the voxel size for voxels larger than 1 Angstrom.
    vdw_radii : Mapping[int, float] | None
        Radius table used to compute ``dist_map``. Defaults to
        `SHANG_SIGWORTH_RADII_A`.
    default_radius : float | None
        Radius for elements missing from ``vdw_radii``, as passed to
        `distance_to_surface`.
    batch_size : int
        Maximum number of boundary points processed together. Fine grids use
        smaller batches to bound the memory.

    Returns
    -------
    torch.Tensor
        Boolean mask, same shape as ``dist_map`` (``True`` = solvent allowed).
    """
    if dist_map.ndim != 3:
        raise ValueError(f"dist_map must be 3D, got shape {tuple(dist_map.shape)}")
    if dist_map.shape != nearest_atomic_numbers.shape:
        raise ValueError(
            "dist_map and nearest_atomic_numbers must have the same shape, "
            f"got {tuple(dist_map.shape)} and {tuple(nearest_atomic_numbers.shape)}"
        )
    if probe_radius < 0:
        raise ValueError("probe_radius must be non-negative")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    device = dist_map.device
    dtype = dist_map.dtype
    spacing = torch.as_tensor(voxel_size, dtype=dtype, device=device)
    if spacing.ndim == 0:
        spacing = spacing.expand(3)
    if spacing.shape != (3,):
        raise ValueError(
            f"voxel_size must be a scalar or have 3 values, got {voxel_size}"
        )
    if boundary_width is None:
        boundary_width = _default_boundary_width(spacing)
    if vdw_radii is None:
        vdw_radii = SHANG_SIGWORTH_RADII_A

    mask = dist_map >= probe_radius
    boundary = mask & (dist_map < probe_radius + boundary_width)
    boundary_index = boundary.nonzero()
    n_boundary = boundary_index.shape[0]
    if n_boundary == 0:
        return mask

    nearest_radius = _resolve_atom_radii(
        nearest_atomic_numbers[boundary],
        radii=vdw_radii,
        default_radius=default_radius,
        device=device,
        dtype=dtype,
        warn=False,
    ).clamp(min=0.0)
    r_shrink_sq = (dist_map[boundary] + nearest_radius) ** 2
    stencil = _ball_offsets(float(r_shrink_sq.max().sqrt()), spacing, device)
    stencil_dist_sq = ((stencil * spacing) ** 2).sum(dim=-1)
    batch_size = _limit_batch_size(batch_size, stencil.shape[0])

    grid_shape = torch.tensor(dist_map.shape, device=device)
    n_voxels = dist_map.numel()
    # One extra slot at the end collects writes that fall outside the grid.
    reset = torch.zeros(n_voxels + 1, dtype=torch.bool, device=device)
    for start in range(0, n_boundary, batch_size):
        stop = min(start + batch_size, n_boundary)
        index = boundary_index[start:stop, None, :] + stencil[None, :, :]
        flat = _flat_index(index, grid_shape, n_voxels)
        within = stencil_dist_sq[None, :] <= r_shrink_sq[start:stop, None]
        flat = torch.where(within, flat, torch.full_like(flat, n_voxels))
        reset.index_fill_(0, flat.reshape(-1), True)
    return mask | reset[:-1].reshape(dist_map.shape)
