import numpy as np
import pytest
from _orientation_distribution_angles import (
    angles_from_direction,
    direction_from_angles,
    poses_from_angles,
)
from scipy.spatial.transform import Rotation

from teamtomo_orientation_distribution import (
    viewing_directions,
)
from teamtomo_orientation_distribution._io import _cryosparc_pose_to_rotation_matrix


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


def _pyem_expmap(e):
    """pyem.geom.expmap: the RELION matrix of a cryoSPARC rotation vector."""
    theta = np.linalg.norm(e)
    w = e / theta
    k = np.array([[0, w[2], -w[1]], [-w[2], 0, w[0]], [w[1], -w[0], 0]])
    return np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * k @ k


@pytest.fixture
def relion_angles():
    rng = np.random.default_rng(0)
    rot = rng.uniform(-180, 180, 50)
    tilt = rng.uniform(1, 179, 50)
    psi = rng.uniform(-180, 180, 50)
    return rot, tilt, psi


def test_relion_matrix_matches_relion(relion_angles):
    rot, tilt, psi = relion_angles
    matrices = poses_from_angles(rot, tilt, psi)
    assert matrices.shape == (50, 3, 3)
    for matrix, angles in zip(matrices, zip(*relion_angles, strict=True), strict=True):
        expected_xyz = _relion_euler_angles2matrix(*angles)
        np.testing.assert_allclose(matrix, expected_xyz[::-1, ::-1], atol=1e-12)


def test_relion_matrix_broadcasts():
    matrices = poses_from_angles(np.zeros((2, 3)), 90.0)
    assert matrices.shape == (2, 3, 3, 3)


def test_viewing_direction_is_relion_projection_direction(relion_angles):
    """RELION projects along the third row of A, (sin t cos r, sin t sin r, cos t)."""
    rot, tilt, psi = relion_angles
    directions = viewing_directions(poses_from_angles(rot, tilt, psi))
    t, r = np.deg2rad(tilt), np.deg2rad(rot)
    expected_zyx = np.stack(
        [np.cos(t), np.sin(t) * np.sin(r), np.sin(t) * np.cos(r)], axis=-1
    )
    np.testing.assert_allclose(directions, expected_zyx, atol=1e-12)
    np.testing.assert_allclose(directions, direction_from_angles(rot, tilt), atol=1e-12)


def test_psi_does_not_change_viewing_direction():
    a = viewing_directions(poses_from_angles(30, 40, 0))
    b = viewing_directions(poses_from_angles(30, 40, 123))
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_rot_tilt_matrix_round_trip(relion_angles):
    rot, tilt, psi = relion_angles
    directions = viewing_directions(poses_from_angles(rot, tilt, psi))
    rot2, tilt2 = angles_from_direction(directions)
    np.testing.assert_allclose(tilt2, tilt, atol=1e-9)
    np.testing.assert_allclose(rot2, np.mod(rot, 360), atol=1e-9)
    assert np.all((rot2 >= 0) & (rot2 < 360))


def test_cryosparc_pose_matches_pyem():
    poses = Rotation.random(20, random_state=3).as_rotvec()
    matrices = _cryosparc_pose_to_rotation_matrix(poses)
    for matrix, pose in zip(matrices, poses, strict=True):
        np.testing.assert_allclose(matrix, _pyem_expmap(pose)[::-1, ::-1], atol=1e-12)


def test_cryosparc_pose_same_as_equivalent_relion_pose():
    """A cryoSPARC pose and its pyem-converted RELION angles give the same matrix."""
    pose = np.array([0.3, -1.1, 0.7])
    a = _pyem_expmap(pose)
    # RELION angles of A: A = Rzyz(rot, tilt, psi).T
    rot, tilt, psi = Rotation.from_matrix(a.T).as_euler("ZYZ", degrees=True)
    np.testing.assert_allclose(
        _cryosparc_pose_to_rotation_matrix(pose),
        poses_from_angles(rot, tilt, psi),
        atol=1e-12,
    )


def test_cryosparc_pose_is_not_reversed():
    """The gist reversed the rotation vector; that gives the wrong direction."""
    pose = np.array([0.3, -1.1, 0.7])
    right = viewing_directions(_cryosparc_pose_to_rotation_matrix(pose))
    wrong = viewing_directions(_cryosparc_pose_to_rotation_matrix(pose[::-1]))
    assert np.linalg.norm(right - wrong) > 0.1


def test_bad_shapes_raise():
    with pytest.raises(ValueError):
        viewing_directions(np.eye(4))
    with pytest.raises(ValueError):
        _cryosparc_pose_to_rotation_matrix(np.zeros(4))


def test_public_api_takes_rotation_matrices_only():
    """No Euler-angle or rotation-vector helpers are public."""
    import teamtomo_orientation_distribution as tod

    for name in tod.__all__:
        assert not any(
            word in name for word in ("euler", "relion_rot", "rot_tilt", "rotvec")
        ), name
    assert not hasattr(tod, "relion_euler_to_rotation_matrix")
    assert not hasattr(tod, "cryosparc_pose_to_rotation_matrix")
