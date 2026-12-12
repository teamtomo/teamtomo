import numpy as np
import pytest
from _orientation_distribution_angles import (
    angles_from_direction,
    poses_from_angles,
)

from teamtomo_orientation_distribution._poses import viewing_directions
from teamtomo_orientation_distribution._symmetry import (
    expand_symmetry,
    symmetry_operators,
)


@pytest.mark.parametrize(
    ("symmetry", "n"),
    [
        ("C1", 1),
        ("c4", 4),
        ("C7", 7),
        ("D2", 4),
        ("D7", 14),
        ("T", 12),
        ("O", 24),
        ("I", 60),
    ],
)
def test_operator_counts(symmetry, n):
    operators = symmetry_operators(symmetry)
    assert operators.shape == (n, 3, 3)
    np.testing.assert_allclose(operators[0], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(
        operators @ np.swapaxes(operators, -1, -2),
        np.broadcast_to(np.eye(3), (n, 3, 3)),
        atol=1e-12,
    )
    np.testing.assert_allclose(np.linalg.det(operators), 1.0)


@pytest.mark.parametrize("symmetry", ["C0", "D0", "X", "C", "I2", ""])
def test_bad_symmetry_raises(symmetry):
    with pytest.raises(ValueError):
        symmetry_operators(symmetry)


def test_cn_axis_is_z():
    """Cn operators fix the z axis (index 0 in zyx)."""
    for operator in symmetry_operators("C5"):
        np.testing.assert_allclose(operator @ [1.0, 0, 0], [1.0, 0, 0], atol=1e-12)


def test_dn_has_twofold_along_x():
    operators = symmetry_operators("D3")
    x = np.array([0.0, 0.0, 1.0])  # zyx
    fixes_x = [np.allclose(op @ x, x) for op in operators[1:]]
    assert any(fixes_x)


def test_expand_symmetry_shape_and_first_pose():
    poses = poses_from_angles(np.arange(10.0), 30.0, 5.0)
    expanded = expand_symmetry(poses, "D7")
    assert expanded.shape == (10, 14, 3, 3)
    np.testing.assert_allclose(expanded[:, 0], poses, atol=1e-12)


def test_c4_expansion_steps_rot_by_90():
    pose = poses_from_angles(10.0, 50.0, 20.0)
    directions = viewing_directions(expand_symmetry(pose, "C4"))
    rot, tilt = angles_from_direction(directions)
    np.testing.assert_allclose(tilt, 50.0, atol=1e-9)
    np.testing.assert_allclose(np.sort(rot), [10.0, 100.0, 190.0, 280.0], atol=1e-9)
