import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from teamtomo_orientation_distribution import (
    bin_directions,
    cell_to_direction,
    counts_to_density,
    direction_to_cell,
    hemisphere_directions,
    hemisphere_image,
    orientation_distribution_image,
    relion_euler_to_rotation_matrix,
    relion_rot_tilt_to_viewing_direction,
)
from teamtomo_orientation_distribution._h3_grid import lookup

SIDE = 128


def _uniform_poses(n, seed=0):
    return Rotation.random(n, random_state=seed).as_matrix()[..., ::-1, ::-1]


def _radius(sidelength=SIDE):
    coords = (np.arange(sidelength) + 0.5 - sidelength / 2) / (sidelength / 2)
    y, x = np.meshgrid(coords, coords, indexing="ij")
    return np.hypot(x, y)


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


def test_rot_tilt_matrix_cell_round_trip():
    rot, tilt = np.array([10.0, 200.0, 300.0]), np.array([20.0, 80.0, 150.0])
    poses = relion_euler_to_rotation_matrix(rot, tilt)
    from teamtomo_orientation_distribution import (
        viewing_direction_to_relion_rot_tilt,
        viewing_directions,
    )

    cells = direction_to_cell(viewing_directions(poses), 4)
    rot2, tilt2 = viewing_direction_to_relion_rot_tilt(cell_to_direction(cells))
    np.testing.assert_allclose(tilt2, tilt, atol=0.5)
    np.testing.assert_allclose(rot2, rot, atol=1.0)


def test_bad_resolution_raises():
    with pytest.raises(ValueError):
        direction_to_cell([1.0, 0, 0], 6)


def test_bin_directions_counts_everything():
    directions = relion_rot_tilt_to_viewing_direction(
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


def test_uniform_poses_give_flat_image():
    image = orientation_distribution_image(_uniform_poses(400_000), 1, sidelength=SIDE)
    values = image.compressed()
    assert abs(values.mean() - 1) < 0.02
    assert values.std() < 0.1


def test_top_views_fill_the_centre():
    poses = relion_euler_to_rotation_matrix(
        np.random.default_rng(0).uniform(0, 360, 1000), 0.0
    )
    image = orientation_distribution_image(poses, 2, sidelength=SIDE)
    r = _radius()
    peak = np.unravel_index(np.argmax(image), image.shape)
    assert r[peak] < 0.05
    assert image.max() > 100
    assert np.all(image[(r > 0.2) & (r <= 1)] == 0)


def test_side_views_fill_the_rim():
    rng = np.random.default_rng(0)
    poses = relion_euler_to_rotation_matrix(
        rng.uniform(0, 360, 20_000), 90.0, rng.uniform(0, 360, 20_000)
    )
    image = orientation_distribution_image(poses, 1, sidelength=SIDE)
    r = _radius()
    assert np.all(image[r < 0.8] == 0)
    # H3 cells straddle the equator unevenly, so not every rim pixel is lit
    rim = image[(r > 0.97) & (r <= 1)]
    assert rim.mean() > 5
    assert np.mean(rim > 0) > 0.5


def test_lower_hemisphere_is_folded():
    """tilt 135 folds onto tilt 45, rot + 180."""
    lower = orientation_distribution_image(
        relion_euler_to_rotation_matrix(np.full(100, 30.0), 135.0), 2, sidelength=SIDE
    )
    upper = orientation_distribution_image(
        relion_euler_to_rotation_matrix(np.full(100, 210.0), 45.0), 2, sidelength=SIDE
    )
    assert lower.max() > 0
    np.testing.assert_allclose(lower, upper)


def test_unfolded_image_hides_lower_hemisphere():
    poses = relion_euler_to_rotation_matrix(np.full(100, 30.0), 135.0)
    image = orientation_distribution_image(
        poses, 2, sidelength=SIDE, fold_antipodal=False
    )
    assert image.max() == 0


def test_symmetry_expansion_in_image():
    """C4 expansion of one view lights up four symmetric spots."""
    pose = relion_euler_to_rotation_matrix(np.zeros(10), 45.0)
    single = orientation_distribution_image(pose, 1, sidelength=SIDE)
    c4 = orientation_distribution_image(pose, 1, symmetry="C4", sidelength=SIDE)
    # pixel of tilt 45, rot 0/90/180/270 (r = 0.5 of the disc)
    spots = [(64, 96), (96, 64), (64, 32), (32, 64)]

    def lit(image, spot):  # any lit pixel within 3 px: the spot may sit on an edge
        y, x = spot
        return bool(image[y - 3 : y + 4, x - 3 : x + 4].max() > 0)

    assert [lit(single, s) for s in spots] == [True, False, False, False]
    assert all(lit(c4, s) for s in spots)
    np.testing.assert_allclose(c4.sum(), single.sum(), rtol=0.2)


def test_hemisphere_directions():
    directions, inside = hemisphere_directions(64)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1.0)
    # centre pixels look down +z (zyx index 0)
    assert directions[32, 32, 0] > 0.99
    # right-hand edge of the disc is the +x side view
    np.testing.assert_allclose(directions[32, 63], [0, 0, 1], atol=0.05)
    assert inside[32, 63] and not inside[0, 0]


def test_hemisphere_image_masks_outside_disc():
    image = hemisphere_image([], [], resolution=0, sidelength=32)
    assert image.mask[0, 0]
    assert not image.mask[16, 16]


def test_lookup_fills_missing():
    np.testing.assert_array_equal(
        lookup([5, 1, 3], [50.0, 10.0, 30.0], [[1, 2], [3, 9]], fill_value=-1),
        [[10.0, -1.0], [30.0, -1.0]],
    )
    np.testing.assert_array_equal(lookup([], [], [1, 2]), [0.0, 0.0])
