"""Test helpers: build poses and directions from RELION angles (degrees).

The library takes rotation matrices only; these make known poses easy to write.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def poses_from_angles(rot, tilt, psi=0.0):
    """Zyx pose matrices of RELION (rot, tilt, psi).

    RELION's matrix is A = Rzyz(rot, tilt, psi).T (xyz, volume -> image
    coordinates); the pose is A reordered to act on zyx vectors.
    """
    rot, tilt, psi = np.broadcast_arrays(
        np.asarray(rot, float), np.asarray(tilt, float), np.asarray(psi, float)
    )
    angles = np.stack([rot.ravel(), tilt.ravel(), psi.ravel()], axis=-1)
    rzyz = Rotation.from_euler("ZYZ", angles, degrees=True).as_matrix()
    a_xyz = np.swapaxes(rzyz, -1, -2).reshape(*rot.shape, 3, 3)
    return np.ascontiguousarray(a_xyz[..., ::-1, ::-1])


def direction_from_angles(rot, tilt):
    """Zyx viewing direction at polar angle tilt from z, azimuth rot from x."""
    rot, tilt = np.broadcast_arrays(np.deg2rad(rot), np.deg2rad(tilt))
    return np.stack(
        [np.cos(tilt), np.sin(tilt) * np.sin(rot), np.sin(tilt) * np.cos(rot)], -1
    )


def angles_from_direction(directions):
    """(rot in [0, 360), tilt) in degrees of zyx directions."""
    directions = np.asarray(directions, dtype=np.float64)
    z, y, x = directions[..., 0], directions[..., 1], directions[..., 2]
    tilt = np.rad2deg(np.arccos(np.clip(z, -1, 1)))
    rot = np.mod(np.rad2deg(np.arctan2(y, x)), 360.0)
    return rot, tilt
