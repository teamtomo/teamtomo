import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from torch_so3 import point_group_operators
from torch_so3.h3 import (
    cells_to_directions,
    count_directions,
    density_relative_to_uniform,
    directions_to_cells,
    hemisphere_density,
    hemisphere_grid,
    lookup_cell_values,
    viewing_direction_density,
    viewing_directions,
)


def poses_from_angles(rot, tilt, psi=0.0):
    """Zyx pose matrices of RELION (rot, tilt, psi) in degrees.

    RELION's matrix is A = Rzyz(rot, tilt, psi).T (xyz, volume -> image
    coordinates); the pose is A reordered to act on zyx vectors.
    """
    rot, tilt, psi = np.broadcast_arrays(
        np.asarray(rot, float), np.asarray(tilt, float), np.asarray(psi, float)
    )
    angles = np.stack([rot.ravel(), tilt.ravel(), psi.ravel()], axis=-1)
    rzyz = Rotation.from_euler("ZYZ", angles, degrees=True).as_matrix()
    a_xyz = np.swapaxes(rzyz, -1, -2).reshape(*rot.shape, 3, 3)
    return torch.from_numpy(np.ascontiguousarray(a_xyz[..., ::-1, ::-1]))


def direction_from_angles(rot, tilt):
    """Zyx direction at polar angle tilt from z, azimuth rot from x (degrees)."""
    rot, tilt = np.broadcast_arrays(np.deg2rad(rot), np.deg2rad(tilt))
    return torch.from_numpy(
        np.stack(
            [np.cos(tilt), np.sin(tilt) * np.sin(rot), np.sin(tilt) * np.cos(rot)], -1
        )
    )


def angles_from_direction(directions):
    """(rot in [0, 360), tilt) in degrees of zyx directions."""
    z, y, x = directions[..., 0], directions[..., 1], directions[..., 2]
    tilt = torch.rad2deg(torch.acos(z.clamp(-1, 1)))
    rot = torch.remainder(torch.rad2deg(torch.atan2(y, x)), 360.0)
    return rot, tilt


def _relion_euler_angles2matrix(rot, tilt, psi):
    """RELION's Euler_angles2matrix (src/euler.cpp), xyz."""
    a, b, g = np.deg2rad([rot, tilt, psi])
    ca, sa, cb, sb, cg, sg = (
        np.cos(a),
        np.sin(a),
        np.cos(b),
        np.sin(b),
        np.cos(g),
        np.sin(g),
    )
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array(
        [
            [cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb],
            [-sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb],
            [sc, ss, cb],
        ]
    )


def _uniform_poses(n, seed=0):
    matrices = Rotation.random(n, random_state=seed).as_matrix()[..., ::-1, ::-1]
    return torch.from_numpy(np.ascontiguousarray(matrices))


def _centres(edges):
    return 0.5 * (edges[1:] + edges[:-1])


@pytest.fixture
def relion_angles():
    rng = np.random.default_rng(0)
    return (
        rng.uniform(-180, 180, 50),
        rng.uniform(1, 179, 50),
        rng.uniform(-180, 180, 50),
    )


# viewing directions


def test_pose_helper_matches_relion(relion_angles):
    matrices = poses_from_angles(*relion_angles)
    for matrix, angles in zip(matrices, zip(*relion_angles, strict=True), strict=True):
        expected_xyz = _relion_euler_angles2matrix(*angles)
        np.testing.assert_allclose(matrix, expected_xyz[::-1, ::-1], atol=1e-12)


def test_viewing_direction_is_relion_projection_direction(relion_angles):
    """RELION projects along the third row of A, (sin t cos r, sin t sin r, cos t)."""
    rot, tilt, psi = relion_angles
    directions = viewing_directions(poses_from_angles(rot, tilt, psi))
    assert directions.shape == (50, 3)
    torch.testing.assert_close(directions, direction_from_angles(rot, tilt))
    rot2, tilt2 = angles_from_direction(directions)
    np.testing.assert_allclose(tilt2, tilt, atol=1e-9)
    np.testing.assert_allclose(rot2, np.mod(rot, 360), atol=1e-9)


def test_psi_does_not_change_viewing_direction():
    a = viewing_directions(poses_from_angles(30, 40, 0))
    b = viewing_directions(poses_from_angles(30, 40, 123))
    torch.testing.assert_close(a, b)


def test_viewing_directions_bad_shape():
    with pytest.raises(ValueError):
        viewing_directions(torch.eye(4))


# cells


@pytest.mark.parametrize("resolution", [0, 1, 2, 3])
def test_direction_cell_round_trip(resolution):
    directions = torch.randn(200, 3, generator=torch.Generator().manual_seed(0))
    directions = directions / directions.norm(dim=-1, keepdim=True)
    cells = directions_to_cells(directions, resolution)
    assert cells.shape == (200,)
    assert cells.dtype == torch.int64
    centres = cells_to_directions(cells)
    cos = (centres * directions.double()).sum(-1).clamp(-1, 1)
    max_angle = {0: 20, 1: 8, 2: 3, 3: 1.2}[resolution]
    assert torch.rad2deg(torch.acos(cos)).max() < max_angle
    # a cell centre is in its own cell
    torch.testing.assert_close(directions_to_cells(centres, resolution), cells)


def test_matrix_direction_cell_round_trip():
    rot, tilt = np.array([10.0, 200.0, 300.0]), np.array([20.0, 80.0, 150.0])
    cells = directions_to_cells(viewing_directions(poses_from_angles(rot, tilt)), 4)
    rot2, tilt2 = angles_from_direction(cells_to_directions(cells))
    np.testing.assert_allclose(tilt2, tilt, atol=0.5)
    np.testing.assert_allclose(rot2, rot, atol=1.0)


def test_bad_resolution_raises():
    with pytest.raises(ValueError):
        directions_to_cells(torch.tensor([1.0, 0, 0]), 6)


# counting and density


def test_count_directions_counts_everything():
    directions = direction_from_angles(
        np.random.default_rng(0).uniform(0, 360, (30, 4)), 45.0
    )
    cells, counts = count_directions(directions, 1)
    assert counts.sum() == 120
    assert torch.all(torch.diff(cells) > 0)


def test_uniform_density_is_flat():
    directions = torch.from_numpy(
        Rotation.random(400_000, random_state=1).apply([0, 0, 1])
    )
    cells, counts = count_directions(directions, 1)
    assert len(cells) == 842  # every cell at resolution 1 is occupied
    density = density_relative_to_uniform(cells, counts)
    assert abs(density.mean() - 1) < 0.02
    assert density.std() < 0.1  # Poisson noise is ~0.05 at ~475 per cell


def test_density_empty():
    empty = torch.zeros(0, dtype=torch.int64)
    assert density_relative_to_uniform(empty, empty).shape == (0,)


def test_viewing_direction_density_float32_in():
    cells, density = viewing_direction_density(_uniform_poses(1000).float(), 0)
    assert cells.dtype == torch.int64
    assert density.dtype == torch.float64


def test_symmetry_expansion_matches_explicit_expansion():
    poses = _uniform_poses(500)
    operators = point_group_operators("D7", dtype=torch.float64)
    cells, density = viewing_direction_density(poses, 2, symmetry_operators=operators)
    expanded = poses[:, None] @ operators
    cells2, density2 = viewing_direction_density(expanded, 2)
    torch.testing.assert_close(cells, cells2)
    torch.testing.assert_close(density, density2)


def test_d7_expansion_of_one_asymmetric_unit_is_uniform():
    poses = _uniform_poses(300_000, seed=2)
    rot, tilt = angles_from_direction(viewing_directions(poses))
    in_unit = (rot < 360 / 7) & (tilt < 90)
    operators = point_group_operators("D7", dtype=torch.float64)
    cells, density = viewing_direction_density(
        poses[in_unit], 1, symmetry_operators=operators
    )
    assert len(cells) == 842
    assert abs(density.mean() - 1) < 0.02
    assert density.std() < 0.15


# hemisphere grid


def _hemisphere(poses, resolution, operators=None, fold_antipodal=True):
    cells, density = viewing_direction_density(poses, resolution, operators)
    return hemisphere_density(cells, density, resolution, fold_antipodal)


def test_uniform_poses_give_flat_hemisphere():
    _, _, density = _hemisphere(_uniform_poses(400_000), 1)
    assert abs(density.mean() - 1) < 0.02
    assert density.std() < 0.1


def test_top_views_fill_the_centre():
    poses = poses_from_angles(np.random.default_rng(0).uniform(0, 360, 1000), 0.0)
    _, polar_edges, density = _hemisphere(poses, 2)
    polar = _centres(polar_edges)
    assert density[polar < 1].min() > 100
    assert torch.all(density[polar > 10] == 0)


def test_side_views_fill_the_rim():
    rng = np.random.default_rng(0)
    poses = poses_from_angles(
        rng.uniform(0, 360, 20_000), 90.0, rng.uniform(0, 360, 20_000)
    )
    _, polar_edges, density = _hemisphere(poses, 1)
    polar = _centres(polar_edges)
    assert torch.all(density[polar < 75] == 0)
    # H3 cells straddle the equator unevenly, so not every rim bin is lit
    rim = density[polar > 88]
    assert rim.mean() > 5
    assert (rim > 0).double().mean() > 0.5


def test_lower_hemisphere_is_folded():
    """tilt 135 folds onto tilt 45, rot + 180."""
    _, _, lower = _hemisphere(poses_from_angles(np.full(100, 30.0), 135.0), 2)
    _, _, upper = _hemisphere(poses_from_angles(np.full(100, 210.0), 45.0), 2)
    assert lower.max() > 0
    torch.testing.assert_close(lower, upper)


def test_unfolded_density_hides_lower_hemisphere():
    poses = poses_from_angles(np.full(100, 30.0), 135.0)
    _, _, density = _hemisphere(poses, 2, fold_antipodal=False)
    assert density.max() == 0


def test_c4_expansion_lights_symmetric_views():
    """C4 expansion of one view lights it at azimuth 0, 90, 180 and 270."""
    pose = poses_from_angles(np.zeros(10), 45.0)
    c4 = point_group_operators("C4", dtype=torch.float64)
    azimuth_edges, polar_edges, single = _hemisphere(pose, 1)
    _, _, expanded = _hemisphere(pose, 1, c4)
    i = (
        int(torch.searchsorted(polar_edges, torch.tensor(45.0, dtype=torch.float64)))
        - 1
    )
    azimuth = torch.rad2deg(_centres(azimuth_edges))

    def lit(density, deg):  # within 2° of the spot: it may sit on a cell edge
        near = torch.abs((azimuth - deg + 180) % 360 - 180) < 2
        return bool(density[i - 1 : i + 2][:, near].max() > 0)

    assert [lit(single, d) for d in (0, 90, 180, 270)] == [True, False, False, False]
    assert all(lit(expanded, d) for d in (0, 90, 180, 270))


def test_hemisphere_grid():
    azimuth_edges, polar_edges, directions = hemisphere_grid(3.0)
    assert polar_edges[0] == 0 and polar_edges[-1] == 90
    torch.testing.assert_close(
        azimuth_edges[[0, -1]], torch.tensor([0, 2 * math.pi], dtype=torch.float64)
    )
    assert directions.shape == (30, 120, 3)
    torch.testing.assert_close(
        directions.norm(dim=-1), torch.ones(30, 120, dtype=torch.float64)
    )
    # first ring looks down +z (zyx index 0); last ring at azimuth ~0 is +x
    assert directions[0, :, 0].min() > 0.99
    assert torch.allclose(
        directions[-1, 0], torch.tensor([0.0, 0, 1], dtype=torch.float64), atol=0.05
    )


def test_hemisphere_density_empty():
    empty = torch.zeros(0, dtype=torch.int64)
    azimuth_edges, polar_edges, density = hemisphere_density(
        empty, torch.zeros(0), resolution=0
    )
    assert density.shape == (len(polar_edges) - 1, len(azimuth_edges) - 1)
    assert density.max() == 0


def test_lookup_fills_missing():
    out = lookup_cell_values(
        torch.tensor([5, 1, 3]),
        torch.tensor([50.0, 10.0, 30.0]),
        torch.tensor([[1, 2], [3, 9]]),
        fill_value=-1,
    )
    torch.testing.assert_close(out, torch.tensor([[10.0, -1.0], [30.0, -1.0]]))
    empty = lookup_cell_values(torch.zeros(0), torch.zeros(0), torch.tensor([1, 2]))
    torch.testing.assert_close(empty, torch.zeros(2))
