"""Picked positions with what is known of their orientations."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from torch_cryo_image_models import TiltSeries


@dataclass(frozen=True)
class Picks:
    """Positions in a tomogram, each with the direction of the particle's z axis.

    Positions and axes are in tomogram space. `stage2tomo` ties them to the specimen, so
    they can follow when the tomogram's frame changes, see `in_tomogram_of`.

    Attributes
    ----------
    positions : torch.Tensor
        `(n, 3)` zyx Angstroms from the tomogram's centre, voxel `size // 2`.
    axes : torch.Tensor | None
        `(n, 3)` zyx unit vectors: the normal of a surface or the direction of a
        filament. None where the segmentation says nothing about orientation.
    scores : torch.Tensor
        `(n,)` scores, higher is better.
    groups : torch.Tensor
        `(n,)` integers. Picks of one membrane or one filament share a number.
    stage2tomo : torch.Tensor
        `(4, 4)` homogeneous zyxw transform from stage space to this tomogram space,
        that of the tilt series the picks were made with.
    """

    positions: torch.Tensor
    axes: torch.Tensor | None
    scores: torch.Tensor
    groups: torch.Tensor
    stage2tomo: torch.Tensor = field(default_factory=lambda: torch.eye(4))

    def __len__(self) -> int:
        """The number of picks."""
        return len(self.positions)

    @property
    def stage_positions(self) -> torch.Tensor:
        """`(n, 3)` zyx Angstroms in stage space."""
        return self._moved_to(torch.eye(4)).positions

    @property
    def stage_axes(self) -> torch.Tensor | None:
        """`(n, 3)` zyx unit vectors in stage space, or None."""
        return self._moved_to(torch.eye(4)).axes

    def in_tomogram_of(self, tilt_series: TiltSeries) -> Picks:
        """The same places on the specimen, in the tomogram space of a tilt series.

        For a tilt series whose `stage2tomo` changed after picking, such as by
        `ttts_level_sample.level_sample`.

        Parameters
        ----------
        tilt_series : TiltSeries
            Of the same specimen and alignment, with another `stage2tomo`.
        """
        return self._moved_to(tilt_series.stage2tomo)

    def _moved_to(self, stage2tomo: torch.Tensor) -> Picks:
        new = stage2tomo.detach().cpu().double()
        change = new @ torch.linalg.inv(self.stage2tomo.detach().cpu().double())
        turn, shift = change[:3, :3], change[:3, 3]
        positions = self.positions.cpu().double() @ turn.T + shift
        axes = None if self.axes is None else self.axes.cpu().double() @ turn.T
        return replace(
            self,
            positions=positions.float(),
            axes=None if axes is None else F.normalize(axes, dim=-1).float(),
            stage2tomo=new.float(),
        )

    def rotations(self, seed: int = 0) -> torch.Tensor:
        """`(n, 3, 3)` zyx rotations that take z to each axis.

        The angle about the axis is unknown, so it is random: equal angles would give
        every particle of a flat membrane the same missing wedge. Without axes the
        rotations are uniformly random.

        Parameters
        ----------
        seed : int
            Of the random angles.
        """
        generator = torch.Generator().manual_seed(seed)
        n = len(self)
        z = self.axes
        if z is None:
            z = F.normalize(torch.randn(n, 3, generator=generator), dim=-1)
        z = z.cpu().float()
        y = torch.randn(n, 3, generator=generator)
        y = F.normalize(y - (y * z).sum(dim=-1, keepdim=True) * z, dim=-1)
        # columns are the images of z, y and x
        return torch.stack([z, y, torch.linalg.cross(z, y)], dim=-1)

    def to_star(self, name: str, seed: int = 0) -> pd.DataFrame:
        """The picks as a RELION 5 particle table, for `starfile.write`.

        Parameters
        ----------
        name : str
            The tomogram's name.
        seed : int
            Of the random angles, see `rotations`.
        """
        z, y, x = self.positions.cpu().T.numpy()
        xyz = self.rotations(seed).flip(1, 2).numpy()
        # RELION's matrix from particle to tomogram is the inverse of scipy's "ZYZ"
        inverse = Rotation.from_matrix(xyz).inv()
        rot, tilt, psi = inverse.as_euler("ZYZ", degrees=True).T
        table = pd.DataFrame(
            {
                "rlnTomoName": name,
                "rlnCenteredCoordinateXAngst": x,
                "rlnCenteredCoordinateYAngst": y,
                "rlnCenteredCoordinateZAngst": z,
                "rlnAngleRot": rot,
                "rlnAngleTilt": tilt,
                "rlnAnglePsi": psi,
                "rlnAutopickFigureOfMerit": self.scores.cpu().numpy(),
            }
        )
        if self.axes is not None:
            # rot is free; searches may stay close to the known tilt and psi
            table["rlnAngleTiltPrior"] = table["rlnAngleTilt"]
            table["rlnAnglePsiPrior"] = table["rlnAnglePsi"]
        table["rlnHelicalTubeID"] = self.groups.cpu().numpy() + 1
        return table

    def search_mask(
        self, shape: tuple[int, int, int], pixel_spacing: float, radius: float
    ) -> torch.Tensor:
        """`(d, h, w)` boolean, true within `radius` Angstroms of a pick.

        To search for a template only where the segmentation found something.

        Parameters
        ----------
        shape : tuple[int, int, int]
            Voxels of the volume that will be searched.
        pixel_spacing : float
            Its Angstroms per voxel.
        radius : float
            In Angstroms.
        """
        reach = int(radius / pixel_spacing) + 1
        steps = torch.arange(-reach, reach + 1)
        ball = torch.cartesian_prod(steps, steps, steps)
        centre = torch.tensor([s // 2 for s in shape])
        exact = self.positions.cpu() / pixel_spacing + centre
        voxels = exact.round().long()[:, None] + ball
        near = (voxels - exact[:, None]).norm(dim=-1) * pixel_spacing <= radius
        near &= ((voxels >= 0) & (voxels < torch.tensor(shape))).all(dim=-1)
        mask = torch.zeros(shape, dtype=torch.bool)
        mask[tuple(voxels[near].T)] = True
        return mask


def orient_to_surface(picks: Picks, surface: Picks, max_distance: float) -> Picks:
    """Give each pick the normal of the nearest surface, and drop picks far from it.

    For particles in or on a membrane that have their own network, such as ATP synthase.

    Parameters
    ----------
    picks : Picks
        Positions, such as of a blob.
    surface : Picks
        Closely spaced points of the surface, such as of the membrane. They may be from
        another tomogram space of the same specimen.
    max_distance : float
        Largest distance in Angstroms to a point of the surface.

    Returns
    -------
    Picks
        The axis points from the surface to the pick where the pick is clearly to one
        side of it (a quarter of `max_distance`), else along the surface's own normal.
    """
    surface = surface._moved_to(picks.stage2tomo)
    if surface.axes is None:
        raise ValueError("the surface has no normals")
    distance, index = KDTree(surface.positions.cpu()).query(picks.positions.cpu())
    keep = torch.from_numpy(distance) <= max_distance
    nearest = torch.from_numpy(index)[keep]
    position = picks.positions.cpu()[keep]
    axes = surface.axes.cpu()[nearest]
    height = ((position - surface.positions.cpu()[nearest]) * axes).sum(dim=-1)
    axes = torch.where(height[:, None] < -max_distance / 4, -axes, axes)
    return replace(
        picks,
        positions=position,
        axes=axes,
        scores=picks.scores.cpu()[keep],
        groups=surface.groups.cpu()[nearest],
    )
