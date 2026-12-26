"""Tests for shared simulation geometry helpers."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch_structure_manipulation import df_to_atomxyz

from torch_fit_in_map import crop_or_pad_to_shape
from torch_fit_in_map._geometry import (
    coords_xyz_from_simulation_voxels,
    coords_xyz_to_simulation_voxels,
    crop_start_zyx,
)


def _make_atoms() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    xyz = rng.uniform(-10, 10, size=(8, 3))
    return pd.DataFrame(
        {
            "x": xyz[:, 0],
            "y": xyz[:, 1],
            "z": xyz[:, 2],
            "element": ["C"] * len(xyz),
        }
    )


def test_coords_xyz_simulation_voxel_round_trip():
    """Forward and inverse voxel conversion recover the original coordinates."""
    atoms = _make_atoms()
    box = 48
    px = 1.75
    coords = df_to_atomxyz(atoms)
    centroid = coords.mean(dim=0)

    vox = coords_xyz_to_simulation_voxels(coords, centroid, box, px)
    recovered = coords_xyz_from_simulation_voxels(vox, centroid, box, px)
    torch.testing.assert_close(coords, recovered)


@pytest.mark.parametrize("sim_box_size", [41, 47, 48, 53])
def test_crop_start_matches_crop_or_pad_to_shape(sim_box_size):
    """Simulation voxel p sits at p - crop_start after crop_or_pad_to_shape.

    The non-cubic target crops some axes and pads others, with even and odd
    size differences.
    """
    box_shape = (48, 45, 50)
    start = crop_start_zyx(sim_box_size, box_shape)
    for axis in range(3):
        # voxels hold 1 + their index along `axis`; padding stays 0
        shape = [1, 1, 1]
        shape[axis] = sim_box_size
        index = torch.arange(1, sim_box_size + 1, dtype=torch.float32).view(shape)
        volume = index.expand(sim_box_size, sim_box_size, sim_box_size).contiguous()

        out = crop_or_pad_to_shape(volume, box_shape)
        assert out.shape == box_shape
        out = out.movedim(axis, 0)
        # through the middle of the other axes, which is never padding
        line = out[:, out.shape[1] // 2, out.shape[2] // 2]

        out_index = torch.nonzero(line).squeeze(-1)
        assert len(out_index) > 0
        torch.testing.assert_close(line[out_index] - 1, out_index.float() + start[axis])
