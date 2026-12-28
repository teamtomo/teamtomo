"""Templates that know where their membrane is."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch_calculate_electrostatic_potential import (
    GridConfig,
    default_sublattice_radius,
    potential_from_structure_3d,
)
from torch_grid_utils import coordinate_grid
from torch_image_interpolation import sample_image_3d
from torch_structure_manipulation import AtomicStructure

if TYPE_CHECKING:
    import pandas as pd

# Kyte & Doolittle (1982)
HYDROPATHY = {
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5, "MET": 1.9, "ALA": 1.8,
    "GLY": -0.4, "THR": -0.7, "SER": -0.8, "TRP": -0.9, "TYR": -1.3, "PRO": -1.6,
    "HIS": -3.2, "GLU": -3.5, "GLN": -3.5, "ASP": -3.5, "ASN": -3.5, "LYS": -3.9,
    "ARG": -4.5,
}  # fmt: skip
# residues that span a bilayer as a helix, and the mean hydropathy that tells them apart
WINDOW = 19
TRANSMEMBRANE = 1.4
# a structure is simulated this much finer than the template, to not alias
FINER = 4


@dataclass(frozen=True)
class MembraneTemplate:
    """A template whose membrane is the plane z = 0, around its central voxel.

    Attributes
    ----------
    density : torch.Tensor
        `(b, b, b)` density, centred on voxel `b // 2`, positive where dense.
    pixel_spacing : float
        Angstroms per voxel.
    rotation : torch.Tensor
        `(3, 3)` zyx rotation from the frame of the structure or map to the template.
    centre : torch.Tensor
        `(3,)` point in the middle of the membrane, in zyx Angstroms in the frame of the
        structure or map.
    """

    density: torch.Tensor
    pixel_spacing: float
    rotation: torch.Tensor
    centre: torch.Tensor

    def source_poses(
        self, positions: torch.Tensor, rotations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Poses of the structure or map itself, from those of the template.

        Parameters
        ----------
        positions, rotations : torch.Tensor
            `(n, 3)` and `(n, 3, 3)` from `TemplateMatches.find_particles`.

        Returns
        -------
        positions, rotations : tuple[torch.Tensor, torch.Tensor]
            Where the origin of the structure or map is, and its rotations. A point `p`
            of the structure is at `rotations @ p + positions`.
        """
        rotations = rotations @ self.rotation.to(rotations)
        return positions - rotations @ self.centre.to(rotations), rotations


def find_membrane_in_structure(
    atoms: pd.DataFrame,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate the membrane's normal and middle from transmembrane helices.

    Stretches of 19 hydrophobic residues are taken for transmembrane helices. The normal
    is their mean direction, and the middle is their median position along it.

    Of seven proteins tried against the OPM database, four were within 4 degrees, two
    were 10 to 13 degrees off and one was 36 degrees off (PDB 1okc). It is not meant for
    beta barrels. Check the result, or give the normal and centre yourself.

    Parameters
    ----------
    atoms : pandas.DataFrame
        Atoms with columns `x`, `y`, `z`, `atom` and `residue`, as from `mmdf.read`.

    Returns
    -------
    normal, centre : tuple[torch.Tensor, torch.Tensor]
        `(3,)` zyx unit vector, towards the side with most of the protein, and `(3,)`
        zyx Angstroms.
    """
    alphas = atoms[(atoms["atom"] == "CA") & atoms["residue"].isin(list(HYDROPATHY))]
    ca = torch.tensor(alphas[["z", "y", "x"]].to_numpy(), dtype=torch.float32)
    if len(ca) < WINDOW:
        raise ValueError("the structure has too few residues to find a helix")
    hydropathy = torch.tensor([HYDROPATHY[r] for r in alphas["residue"]])
    # consecutive alpha carbons are 3.8 Angstroms apart
    breaks = (ca[1:] - ca[:-1]).norm(dim=1) > 4.5
    chain = F.pad(breaks.long().cumsum(dim=0), (1, 0))
    mean = hydropathy.unfold(0, WINDOW, 1).mean(dim=1)
    unbroken = chain[WINDOW - 1 :] == chain[: 1 - WINDOW]
    inside = torch.zeros(len(ca), dtype=torch.bool)
    for start in ((mean > TRANSMEMBRANE) & unbroken).nonzero()[:, 0].tolist():
        inside[start : start + WINDOW] = True

    # two turns of a helix rise 10.5 Angstroms
    turns = ca[7:] - ca[:-7]
    helical = inside[7:] & inside[:-7] & (turns.norm(dim=1) < 12.5)
    if not helical.any():
        raise ValueError(
            "no transmembrane helix found -> give the membrane's normal and centre"
        )
    directions = F.normalize(turns[helical])
    normal = torch.linalg.eigh(directions.T @ directions).eigenvectors[:, -1]
    middle = ca[inside].mean(dim=0)
    middle = middle + ((ca[inside] - middle) @ normal).median() * normal
    if (ca.mean(dim=0) - middle) @ normal < 0:
        normal = -normal
    return normal, middle


def template_from_structure(
    atoms: pd.DataFrame,
    pixel_spacing: float,
    normal: torch.Tensor | None = None,
    centre: torch.Tensor | None = None,
    box: int | None = None,
) -> MembraneTemplate:
    """Simulate a template from atoms, with the membrane at its centre.

    Parameters
    ----------
    atoms : pandas.DataFrame
        Atoms as from `mmdf.read`.
    pixel_spacing : float
        Angstroms per voxel of the template.
    normal, centre : torch.Tensor | None
        `(3,)` zyx membrane normal, and a point in the middle of the membrane in the
        frame of the atoms. From `find_membrane_in_structure` by default.
    box : int | None
        Even side of the template in voxels. By default it holds all atoms.

    Returns
    -------
    MembraneTemplate
        The electrostatic potential of the atoms.
    """
    if normal is None or centre is None:
        found = find_membrane_in_structure(atoms)
        normal = found[0] if normal is None else normal
        centre = found[1] if centre is None else centre
    rotation = _rotation_to_z(normal)
    structure = AtomicStructure.from_dataframe(atoms)
    positions = (structure.positions_zyx - centre.float()) @ rotation.T
    if box is None:
        box = 2 * math.ceil(positions.norm(dim=1).max().item() / pixel_spacing + 1)
    _check_even(box)
    fine, spacing = box * FINER, pixel_spacing / FINER
    grid = GridConfig(
        grid_shape=(fine,) * 3,
        voxel_size=(spacing,) * 3,
        left_bottom_point=(-(fine // 2) * spacing,) * 3,
        right_upper_point=((fine - fine // 2) * spacing,) * 3,
        sublattice_radius=default_sublattice_radius(spacing),
    )
    potential = potential_from_structure_3d(structure.with_positions(positions), grid)
    density = _fourier_crop(potential.float(), box) * _soft_mask(potential, box)
    return MembraneTemplate(density, pixel_spacing, rotation, centre.float())


def template_from_map(
    density: torch.Tensor,
    map_pixel_spacing: float,
    pixel_spacing: float,
    normal: torch.Tensor,
    centre: torch.Tensor,
    box: int,
) -> MembraneTemplate:
    """Turn a map into a template with the membrane at its centre.

    Parameters
    ----------
    density : torch.Tensor
        `(d, h, w)` map, softly masked to the particle, positive where dense.
    map_pixel_spacing, pixel_spacing : float
        Angstroms per voxel of the map, and of the template.
    normal, centre : torch.Tensor
        `(3,)` zyx membrane normal, towards the side with most of the protein, and a
        point in the middle of the membrane in zyx Angstroms from voxel 0 of the map.
    box : int
        Even side of the template in voxels.

    Returns
    -------
    MembraneTemplate
    """
    _check_even(box)
    rotation = _rotation_to_z(normal).to(density.device)
    centre = centre.to(density.device, torch.float32)
    fine, spacing = box * FINER, pixel_spacing / FINER
    grid = coordinate_grid((fine,) * 3, device=density.device).float() - fine // 2
    points = (grid * spacing) @ rotation + centre
    turned = sample_image_3d(density.float(), points / map_pixel_spacing)
    return MembraneTemplate(
        _fourier_crop(turned, box), pixel_spacing, rotation.cpu(), centre.cpu()
    )


def _soft_mask(potential: torch.Tensor, box: int) -> torch.Tensor:
    """One within two voxels of the atoms, and falling to zero over the next one.

    The template has no detail beyond its voxels, so its density ripples far outside the
    protein. That is little signal in many voxels, which cost time.
    """
    occupied = potential[None, None] > 0.1 * potential.std()
    occupied = F.max_pool3d(occupied.float(), 2 * FINER + 1, FINER, padding=FINER)
    grid = coordinate_grid((3,) * 3).float() - 1
    ball = (grid.norm(dim=-1) < 1.5).float()[None, None]
    near = (F.conv3d(occupied, ball, padding=1) > 0).float()
    return F.conv3d(near, ball / ball.sum(), padding=1)[0, 0]


def _check_even(box: int) -> None:
    if box % 2:
        raise ValueError(f"the box must be even, got {box}")


def _rotation_to_z(normal: torch.Tensor) -> torch.Tensor:
    """A zyx rotation that takes a direction to +z."""
    z = F.normalize(normal.float().cpu(), dim=0)
    other = torch.eye(3)[z.abs().argmin()]
    y = F.normalize(torch.linalg.cross(z, other), dim=0)
    x = torch.linalg.cross(z, y)
    return torch.stack([z, y, x])


def _fourier_crop(volume: torch.Tensor, size: int) -> torch.Tensor:
    """A cubic volume of even side with fewer, larger voxels and the same centre."""
    n = volume.shape[-1]
    keep = slice((n - size) // 2, (n + size) // 2)
    dft = torch.fft.fftshift(torch.fft.fftn(volume))[keep, keep, keep].clone()
    dft[0] = dft[:, 0] = dft[:, :, 0] = 0  # the Nyquist planes have no opposite
    return torch.fft.ifftn(torch.fft.ifftshift(dft)).real * (size / n) ** 3
