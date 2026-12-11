"""Test helpers: build poses and directions from RELION angles (degrees).

The library takes rotation matrices only; these make known poses easy to write.
"""

import numpy as np

from teamtomo_orientation_distribution._io import _relion_euler_to_rotation_matrix


def poses_from_angles(rot, tilt, psi=0.0):
    """Zyx pose matrices of RELION (rot, tilt, psi)."""
    return _relion_euler_to_rotation_matrix(rot, tilt, psi)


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
