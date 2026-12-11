import numpy as np
import pytest
from _orientation_distribution_angles import (
    angles_from_direction,
    direction_from_angles,
    poses_from_angles,
)
from scipy.spatial.transform import Rotation

from teamtomo_orientation_distribution._h3_grid import (
    bin_directions,
    cell_to_direction,
    counts_to_density,
    direction_to_cell,
    lookup,
)
from teamtomo_orientation_distribution._hemisphere import (
    hemisphere_density,
    hemisphere_grid,
    orientation_density,
)
from teamtomo_orientation_distribution._poses import viewing_directions


def _uniform_poses(n, seed=0):
    return Rotation.random(n, random_state=seed).as_matrix()[..., ::-1, ::-1]


def _centres(edges):
    return 0.5 * (edges[1:] + edges[:-1])


@pytest.mark.parametrize("resolution", [0, 1, 2, 3])
def test_direction_cell_round_trip(resolution):
    rng = np.random.default_rng(resolution)
    directions = rng.normal(size=(200, 3))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    cells = direction_to_cell(directions, resolution)
    assert cells.shape == (200,)
    assert cells.dtype == np.int64
    centres = cell_to_direction(cells)
    angle = np.rad2deg(np.arccos(np.clip(np.sum(centres * directions, -1), -1, 1)))
    max_angle = {0: 20, 1: 8, 2: 3, 3: 1.2}[resolution]
    assert angle.max() < max_angle
    # a cell centre is in its own cell
    np.testing.assert_array_equal(direction_to_cell(centres, resolution), cells)


def test_matrix_direction_cell_round_trip():
    rot, tilt = np.array([10.0, 200.0, 300.0]), np.array([20.0, 80.0, 150.0])
    poses = poses_from_angles(rot, tilt)
    cells = direction_to_cell(viewing_directions(poses), 4)
    rot2, tilt2 = angles_from_direction(cell_to_direction(cells))
    np.testing.assert_allclose(tilt2, tilt, atol=0.5)
    np.testing.assert_allclose(rot2, rot, atol=1.0)


def test_bad_resolution_raises():
    with pytest.raises(ValueError):
        direction_to_cell([1.0, 0, 0], 6)


def test_bin_directions_counts_everything():
    directions = direction_from_angles(
        np.random.default_rng(0).uniform(0, 360, (30, 4)), 45.0
    )
    cells, counts = bin_directions(directions, 1)
    assert counts.sum() == 120
    assert np.all(np.diff(cells) > 0)


def test_uniform_density_is_flat():
    directions = Rotation.random(400_000, random_state=1).apply([0, 0, 1])
    cells, counts = bin_directions(directions, 1)
    assert len(cells) == 842  # every cell at resolution 1 is occupied
    density = counts_to_density(cells, counts)
    assert abs(np.mean(density) - 1) < 0.02
    assert np.std(density) < 0.1  # Poisson noise is ~0.05 at ~475 per cell


def test_counts_to_density_empty():
    assert counts_to_density([], []).shape == (0,)


def test_uniform_poses_give_flat_density():
    _, _, density = orientation_density(_uniform_poses(400_000), 1)
    assert abs(density.mean() - 1) < 0.02
    assert density.std() < 0.1


def test_top_views_fill_the_centre():
    poses = poses_from_angles(np.random.default_rng(0).uniform(0, 360, 1000), 0.0)
    _, polar_edges, density = orientation_density(poses, 2)
    polar = _centres(polar_edges)
    assert density[polar < 1].min() > 100
    assert np.all(density[polar > 10] == 0)


def test_side_views_fill_the_rim():
    rng = np.random.default_rng(0)
    poses = poses_from_angles(
        rng.uniform(0, 360, 20_000), 90.0, rng.uniform(0, 360, 20_000)
    )
    _, polar_edges, density = orientation_density(poses, 1)
    polar = _centres(polar_edges)
    assert np.all(density[polar < 75] == 0)
    # H3 cells straddle the equator unevenly, so not every rim bin is lit
    rim = density[polar > 88]
    assert rim.mean() > 5
    assert np.mean(rim > 0) > 0.5


def test_lower_hemisphere_is_folded():
    """tilt 135 folds onto tilt 45, rot + 180."""
    _, _, lower = orientation_density(poses_from_angles(np.full(100, 30.0), 135.0), 2)
    _, _, upper = orientation_density(poses_from_angles(np.full(100, 210.0), 45.0), 2)
    assert lower.max() > 0
    np.testing.assert_allclose(lower, upper)


def test_unfolded_density_hides_lower_hemisphere():
    poses = poses_from_angles(np.full(100, 30.0), 135.0)
    _, _, density = orientation_density(poses, 2, fold_antipodal=False)
    assert density.max() == 0


def test_symmetry_expansion_lights_symmetric_views():
    """C4 expansion of one view lights it at azimuth 0, 90, 180 and 270."""
    pose = poses_from_angles(np.zeros(10), 45.0)
    azimuth_edges, polar_edges, single = orientation_density(pose, 1)
    _, _, c4 = orientation_density(pose, 1, symmetry="C4")
    i = np.searchsorted(polar_edges, 45.0) - 1
    azimuth = np.rad2deg(_centres(azimuth_edges))

    def lit(density, deg):  # within 2° of the spot: it may sit on a cell edge
        near = np.abs((azimuth - deg + 180) % 360 - 180) < 2
        return bool(density[i - 1 : i + 2][:, near].max() > 0)

    assert [lit(single, d) for d in (0, 90, 180, 270)] == [True, False, False, False]
    assert all(lit(c4, d) for d in (0, 90, 180, 270))


def test_hemisphere_grid():
    azimuth_edges, polar_edges, directions = hemisphere_grid(3.0)
    assert polar_edges[0] == 0 and polar_edges[-1] == 90
    np.testing.assert_allclose(azimuth_edges[[0, -1]], [0, 2 * np.pi])
    assert directions.shape == (30, 120, 3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1.0)
    # first ring looks down +z (zyx index 0); last ring at azimuth ~0 is +x
    assert directions[0, :, 0].min() > 0.99
    np.testing.assert_allclose(directions[-1, 0], [0, 0, 1], atol=0.05)


def test_hemisphere_density_empty():
    azimuth_edges, polar_edges, density = hemisphere_density([], [], resolution=0)
    assert density.shape == (len(polar_edges) - 1, len(azimuth_edges) - 1)
    assert density.max() == 0


def test_lookup_fills_missing():
    np.testing.assert_array_equal(
        lookup([5, 1, 3], [50.0, 10.0, 30.0], [[1, 2], [3, 9]], fill_value=-1),
        [[10.0, -1.0], [30.0, -1.0]],
    )
    np.testing.assert_array_equal(lookup([], [], [1, 2]), [0.0, 0.0])
