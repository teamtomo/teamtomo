"""Van der Waals radii for solvent-exclusion geometry."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import gemmi
import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

# Mantina, Chamberlin, Valero, Cramer & Truhlar (2009), J. Phys. Chem. A 113,
# 5806-5812, Table 12: consistent radii for all main-group elements. These are
# Bondi's (1964) radii where he gave one, Rowland & Taylor's (1996) 1.10 A for H,
# and new values for the rest.
_MANTINA_2009: dict[str, float] = {
    "H": 1.10, "He": 1.40,
    "Li": 1.81, "Be": 1.53, "B": 1.92, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "Ne": 1.54,
    "Na": 2.27, "Mg": 1.73, "Al": 1.84, "Si": 2.10, "P": 1.80, "S": 1.80,
    "Cl": 1.75, "Ar": 1.88,
    "K": 2.75, "Ca": 2.31, "Ga": 1.87, "Ge": 2.11, "As": 1.85, "Se": 1.90,
    "Br": 1.83, "Kr": 2.02,
    "Rb": 3.03, "Sr": 2.49, "In": 1.93, "Sn": 2.17, "Sb": 2.06, "Te": 2.06,
    "I": 1.98, "Xe": 2.16,
    "Cs": 3.43, "Ba": 2.68, "Tl": 1.96, "Pb": 2.02, "Bi": 2.07, "Po": 1.97,
    "At": 2.02, "Rn": 2.20,
    "Fr": 3.48, "Ra": 2.83,
}  # fmt: skip

# Bondi (1964), J. Phys. Chem. 68, 441-451: the transition metals he tabulated.
# Mantina et al. (2009) combine these with their main-group set.
_BONDI_1964_TRANSITION_METALS: dict[str, float] = {
    "Ni": 1.63, "Cu": 1.40, "Zn": 1.39, "Pd": 1.63, "Ag": 1.72, "Cd": 1.58,
    "Au": 1.66, "Hg": 1.55,
}  # fmt: skip

VDW_RADII_A: dict[int, float] = {
    gemmi.Element(symbol).atomic_number: radius
    for symbol, radius in (_MANTINA_2009 | _BONDI_1964_TRANSITION_METALS).items()
}
"""Van der Waals radii in Angstroms, keyed by atomic number.

Mantina et al. (2009) for the main group, with Bondi (1964) for Ni, Cu, Zn,
Pd, Ag, Cd, Au and Hg. Elements with no radius in either source (for example
Fe, Mn, Co, Mo) are not listed; `distance_to_surface` gives them
`DEFAULT_VDW_RADIUS_A` and warns.
"""

SHANG_SIGWORTH_RADII_A: dict[int, float] = VDW_RADII_A | {
    1: 0.0,  # H: ignored in the distance calculation
    6: 1.55,  # C
    7: 1.7,  # N
    8: 2.0,  # O
    15: 1.8,  # P
    16: 1.8,  # S
}
"""Atomic radii in Angstroms used by the Shang & Sigworth (2012) solvent model.

Shang & Sigworth (2012), J. Struct. Biol. 180, 10-16, Methods: the radii
a_i of H, C, N, O, S and P that the Table 1 hydration profiles were fitted
against. Hydrogens are ignored in the distance calculation (radius 0). All
other elements use `VDW_RADII_A`.
"""

DEFAULT_VDW_RADIUS_A = 1.6
"""Radius (Angstroms) for elements without a tabulated value.

About the mean of Bondi's transition-metal radii (1.39-1.72 Angstroms): the
elements left without a radius are mostly d-block metals such as Fe, Mn and Co.
"""


def vdw_radii_for_atomic_numbers(
    atomic_numbers: torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    radii: Mapping[int, float] | None = None,
) -> torch.Tensor:
    """Look up van der Waals radii (Angstroms) for each atomic number.

    Elements missing from the table return ``-1``.

    Parameters
    ----------
    atomic_numbers : torch.Tensor
        Integer atomic numbers, any shape.
    device : torch.device | None
        Device for the output. Defaults to the device of ``atomic_numbers``.
    dtype : torch.dtype
        Floating dtype for radii.
    radii : Mapping[int, float] | None
        Radius table keyed by atomic number. Defaults to `VDW_RADII_A`.

    Returns
    -------
    torch.Tensor
        Radii in Angstroms, same shape as ``atomic_numbers``. ``-1`` marks
        elements with no entry in the table.
    """
    if device is None:
        device = atomic_numbers.device
    if radii is None:
        radii = VDW_RADII_A
    max_z = max(radii.keys(), default=0)
    table = torch.full((max_z + 1,), -1.0, dtype=dtype, device=device)
    for z, radius in radii.items():
        table[z] = radius
    numbers = atomic_numbers.to(device=device, dtype=torch.int64)
    out_of_range = (numbers < 0) | (numbers > max_z)
    radii_out = table[numbers.clamp(0, max_z)]
    return torch.where(out_of_range, torch.full_like(radii_out, -1.0), radii_out)


def _resolve_atom_radii(
    atomic_numbers: torch.Tensor,
    *,
    radii: Mapping[int, float] | None = None,
    default_radius: float | None = DEFAULT_VDW_RADIUS_A,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    warn: bool = True,
    stacklevel: int = 3,
) -> torch.Tensor:
    """Per-atom radii, with a fallback for elements missing from the table.

    Parameters
    ----------
    atomic_numbers : torch.Tensor
        Integer atomic numbers, shape ``(n_atoms,)``.
    radii : Mapping[int, float] | None
        Radius table keyed by atomic number. Defaults to `VDW_RADII_A`.
    default_radius : float | None
        Radius for elements missing from ``radii``. ``None`` marks them with
        ``-1`` so callers skip them.
    device : torch.device | None
        Device for the output. Defaults to the device of ``atomic_numbers``.
    dtype : torch.dtype
        Floating dtype for radii.
    warn : bool
        Warn, naming the elements, when any atom is missing from ``radii``.
    stacklevel : int
        Passed to `warnings.warn`.

    Returns
    -------
    torch.Tensor
        Radii in Angstroms, shape ``(n_atoms,)``. Values ``<= 0`` mean the atom
        takes no part in the solvent geometry.
    """
    atom_radii = vdw_radii_for_atomic_numbers(
        atomic_numbers, device=device, dtype=dtype, radii=radii
    )
    missing = atom_radii < 0
    if warn and bool(missing.any()):
        z_missing, counts = torch.unique(
            atomic_numbers.to(missing.device)[missing], return_counts=True
        )
        names = ", ".join(
            f"{gemmi.Element(int(z)).name} (Z={int(z)}, {int(c)} atoms)"
            for z, c in zip(z_missing.tolist(), counts.tolist(), strict=True)
        )
        action = (
            f"using the default radius {default_radius} Å"
            if default_radius is not None
            else "these atoms exclude no solvent"
        )
        warnings.warn(
            f"No van der Waals radius tabulated for {names}; {action}.",
            UserWarning,
            stacklevel=stacklevel,
        )
    fill = -1.0 if default_radius is None else float(default_radius)
    return torch.where(missing, torch.full_like(atom_radii, fill), atom_radii)
