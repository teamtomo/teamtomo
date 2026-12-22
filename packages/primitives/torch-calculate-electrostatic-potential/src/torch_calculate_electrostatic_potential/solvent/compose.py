"""High-level solvent and solvated-potential helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from torch_calculate_electrostatic_potential.structure import (
    potential_from_structure_3d,
)

from .geometry import distance_to_surface
from .occupancy import _require_unbatched_structure, vdw_probe_occupancy
from .potential import (
    DEFAULT_ICE_POTENTIAL_V,
    constant_solvent_potential,
    shang_sigworth_solvent_potential,
)
from .shang_sigworth import (
    SHANG_SIGWORTH_PROBE_RADIUS_A,
    _default_boundary_width,
    shang_sigworth_mask,
)
from .vdw import SHANG_SIGWORTH_RADII_A

if TYPE_CHECKING:
    from torch import Tensor
    from torch_structure_manipulation import AtomicStructure

    from torch_calculate_electrostatic_potential.grid import GridConfig
    from torch_calculate_electrostatic_potential.utils.peng_model import (
        BondedFallback,
        ScatteringFactors,
    )

SolventModel = Literal["constant", "shang_sigworth"]

_DEFAULT_PROBE_RADIUS_A: dict[str, float] = {
    "constant": 1.4,
    "shang_sigworth": SHANG_SIGWORTH_PROBE_RADIUS_A,
}


def solvent_potential_from_structure_3d(
    structure: AtomicStructure,
    grid_config: GridConfig,
    *,
    model: SolventModel = "shang_sigworth",
    probe_radius: float | None = None,
    r_asymptote: float = 7.5,
    ice_potential_V: float = DEFAULT_ICE_POTENTIAL_V,
    batch_size: int = 256,
) -> Tensor:
    """Solvent-only electrostatic potential in volts.

    Parameters
    ----------
    structure : AtomicStructure
        Unbatched structure (``positions_zyx`` shape ``(n_atoms, 3)``).
    grid_config : GridConfig
        Three-dimensional grid (same as dry ESP).
    model : {"constant", "shang_sigworth"}
        ``shang_sigworth`` (default): the S3 model of Shang & Sigworth (2012),
        their hydration density (Eq. 1, Table 1) times the two-step mask of
        `shang_sigworth_mask`, with the paper's atomic radii
        (`SHANG_SIGWORTH_RADII_A`, hydrogens ignored), times bulk ice MIP.
        ``constant``: bulk ice MIP wherever the surface distance (with
        `VDW_RADII_A`) is at least ``probe_radius``.
    probe_radius : float | None
        Probe radius in Angstroms. Defaults to 1.7 for ``shang_sigworth`` (the
        paper's value) and 1.4 for ``constant``.
    r_asymptote : float
        Distance beyond the van der Waals surface (Angstroms) within which
        surface distances are computed. For ``shang_sigworth`` it is raised if
        needed to cover the mask's boundary band.
    ice_potential_V : float
        Bulk amorphous-ice mean inner potential in volts.
    batch_size : int
        Maximum number of atoms processed together in `distance_to_surface`.

    Returns
    -------
    Tensor
        Solvent potential volume in volts, ZYX order.
    """
    _require_unbatched_structure(structure)
    if model not in _DEFAULT_PROBE_RADIUS_A:
        raise ValueError(
            f"unknown solvent model {model!r}; expected 'constant' or 'shang_sigworth'"
        )
    if probe_radius is None:
        probe_radius = _DEFAULT_PROBE_RADIUS_A[model]

    if model == "constant":
        dist_map, _ = distance_to_surface(
            structure.positions_zyx,
            structure.atomic_numbers,
            grid_config,
            r_asymptote=r_asymptote,
            batch_size=batch_size,
        )
        occupancy = vdw_probe_occupancy(dist_map, probe_radius=probe_radius)
        return constant_solvent_potential(occupancy, ice_potential_V=ice_potential_V)

    boundary_width = _default_boundary_width(grid_config.voxel_size)
    dist_map, nearest_z = distance_to_surface(
        structure.positions_zyx,
        structure.atomic_numbers,
        grid_config,
        r_asymptote=max(r_asymptote, probe_radius + boundary_width),
        batch_size=batch_size,
        vdw_radii=SHANG_SIGWORTH_RADII_A,
    )
    mask = shang_sigworth_mask(
        dist_map,
        nearest_z,
        grid_config.voxel_size,
        probe_radius=probe_radius,
        boundary_width=boundary_width,
        vdw_radii=SHANG_SIGWORTH_RADII_A,
    )
    return shang_sigworth_solvent_potential(
        dist_map, nearest_z, ice_potential_V=ice_potential_V, mask=mask
    )


def solvated_potential_from_structure_3d(
    structure: AtomicStructure,
    grid_config: GridConfig,
    *,
    model_water_potential: bool = False,
    solvent_model: SolventModel = "shang_sigworth",
    ice_potential_V: float = DEFAULT_ICE_POTENTIAL_V,
    probe_radius: float | None = None,
    r_asymptote: float = 7.5,
    scattering_factors: ScatteringFactors = "peng_elemental",
    bonded_fallback: BondedFallback = "elemental",
    per_voxel_averaging: bool = True,
    batch_size: int = 4096,
    solvent_batch_size: int = 256,
) -> Tensor:
    """Dry atomic ESP plus optional continuum solvent, in volts.

    Parameters
    ----------
    structure : AtomicStructure
        Unbatched when ``model_water_potential`` is True.
    grid_config : GridConfig
        Three-dimensional grid.
    model_water_potential : bool
        If False (default), return dry ``potential_from_structure_3d``.
        If True, add continuum ice using ``solvent_model``.
    solvent_model : {"constant", "shang_sigworth"}
        Water model used when ``model_water_potential`` is True.
        Defaults to Shang & Sigworth (2012) continuum hydration.
    ice_potential_V : float
        Bulk ice MIP in volts.
    probe_radius : float | None
        Probe radius in Angstroms; ``None`` uses the solvent model's default
        (see `solvent_potential_from_structure_3d`).
    r_asymptote : float
        Distance beyond the van der Waals surface (Angstroms) within which
        surface distances are computed.
    scattering_factors, bonded_fallback, per_voxel_averaging, batch_size
        Passed to `potential_from_structure_3d`.
    solvent_batch_size : int
        Maximum number of atoms processed together in `distance_to_surface`.

    Returns
    -------
    Tensor
        Total potential in volts (atomic + solvent when applicable).
    """
    atomic = potential_from_structure_3d(
        structure,
        grid_config,
        scattering_factors=scattering_factors,
        bonded_fallback=bonded_fallback,
        per_voxel_averaging=per_voxel_averaging,
        batch_size=batch_size,
    )
    if not model_water_potential:
        return atomic
    solvent = solvent_potential_from_structure_3d(
        structure,
        grid_config,
        model=solvent_model,
        probe_radius=probe_radius,
        r_asymptote=r_asymptote,
        ice_potential_V=ice_potential_V,
        batch_size=solvent_batch_size,
    )
    return atomic + solvent
