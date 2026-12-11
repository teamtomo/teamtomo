"""Poses, viewing directions and the RELION / cryoSPARC conventions.

A pose is a zyx rotation matrix ``R`` (acting on zyx column vectors), the
convention of ``torch_fourier_slice.project_3d_to_2d``: the particle image is a
projection along z of the volume actively rotated by ``R``. The direction in the
volume's own frame that is projected along is therefore
``R.T @ (1, 0, 0) == R[0, :]`` (zyx), the *viewing direction*.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "cryosparc_pose_to_rotation_matrix",
    "relion_euler_to_rotation_matrix",
    "relion_rot_tilt_to_viewing_direction",
    "viewing_direction_to_relion_rot_tilt",
    "viewing_directions",
]


def _xyz_to_zyx(matrices: NDArray[np.float64]) -> NDArray[np.float64]:
    """Reorder xyz rotation matrices to act on zyx vectors."""
    return np.ascontiguousarray(matrices[..., ::-1, ::-1])


def relion_euler_to_rotation_matrix(
    rot: ArrayLike, tilt: ArrayLike, psi: ArrayLike = 0.0
) -> NDArray[np.float64]:
    """Zyx pose matrices from RELION Euler angles.

    RELION's ``(rot, tilt, psi)`` are ZYZ Euler angles in degrees. Its matrix
    ``A`` (``Euler_angles2matrix``, xyz) maps volume coordinates to image
    coordinates, ``A = Rzyz(rot, tilt, psi).T`` where ``Rzyz`` is the intrinsic
    ZYZ rotation, so the particle image is the volume rotated by ``A`` and
    projected along z. The returned matrix is ``A`` reordered to act on zyx
    vectors.

    Parameters
    ----------
    rot, tilt, psi : ArrayLike
        RELION Euler angles in degrees (``rlnAngleRot``, ``rlnAngleTilt``,
        ``rlnAnglePsi``), broadcastable against each other. ``psi`` (in-plane
        rotation) does not change the viewing direction.

    Returns
    -------
    NDArray[np.float64]
        ``(..., 3, 3)`` zyx rotation matrices.
    """
    rot, tilt, psi = np.broadcast_arrays(
        np.asarray(rot, dtype=np.float64),
        np.asarray(tilt, dtype=np.float64),
        np.asarray(psi, dtype=np.float64),
    )
    shape = rot.shape
    angles = np.stack([rot.ravel(), tilt.ravel(), psi.ravel()], axis=-1)
    rzyz = Rotation.from_euler("ZYZ", angles, degrees=True).as_matrix()
    a_xyz = np.swapaxes(rzyz, -1, -2).reshape(*shape, 3, 3)
    return _xyz_to_zyx(a_xyz)


def cryosparc_pose_to_rotation_matrix(pose: ArrayLike) -> NDArray[np.float64]:
    """Zyx pose matrices from cryoSPARC ``alignments3D/pose`` rotation vectors.

    cryoSPARC stores a pose as an axis-angle rotation vector (xyz components,
    radians). The RELION matrix of the same pose is the transpose of the rotation
    it describes, ``A = Rotation.from_rotvec(pose).as_matrix().T``, as in pyem's
    ``csparc2star.py`` (whose ``expmap`` builds that transpose directly). The
    returned matrix is ``A`` reordered to act on zyx vectors, so
    :func:`viewing_directions` gives RELION's viewing direction for the particle.

    The rotation vector is *not* reversed: its components are xyz, and the
    reversal into zyx happens on the matrix.

    Parameters
    ----------
    pose : ArrayLike
        ``(..., 3)`` rotation vectors (x, y, z components, radians).

    Returns
    -------
    NDArray[np.float64]
        ``(..., 3, 3)`` zyx rotation matrices.
    """
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape[-1] != 3:
        raise ValueError(f"pose must have shape (..., 3), got {pose.shape}")
    shape = pose.shape[:-1]
    rotation = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix()
    a_xyz = np.swapaxes(rotation, -1, -2).reshape(*shape, 3, 3)
    return _xyz_to_zyx(a_xyz)


def viewing_directions(rotation_matrices: ArrayLike) -> NDArray[np.float64]:
    """Viewing directions of poses, as zyx unit vectors in the volume's frame.

    For a pose ``R`` the image is a projection along z of the volume rotated by
    ``R``, so the direction projected along, in the frame of the unrotated volume,
    is ``R.T @ (1, 0, 0)``: the first row of ``R``. For a RELION pose this is
    ``(cos(tilt), sin(tilt) sin(rot), sin(tilt) cos(rot))`` (zyx).

    Parameters
    ----------
    rotation_matrices : ArrayLike
        ``(..., 3, 3)`` zyx rotation matrices.

    Returns
    -------
    NDArray[np.float64]
        ``(..., 3)`` zyx unit vectors.
    """
    rotation_matrices = np.asarray(rotation_matrices, dtype=np.float64)
    if rotation_matrices.shape[-2:] != (3, 3):
        raise ValueError(
            f"rotation_matrices must have shape (..., 3, 3), "
            f"got {rotation_matrices.shape}"
        )
    return np.ascontiguousarray(rotation_matrices[..., 0, :])


def relion_rot_tilt_to_viewing_direction(
    rot: ArrayLike, tilt: ArrayLike
) -> NDArray[np.float64]:
    """Zyx viewing directions for RELION ``rot`` and ``tilt`` (degrees).

    ``tilt`` is the angle from the volume's z axis and ``rot`` the azimuth from
    its x axis towards y, so the direction is
    ``(cos(tilt), sin(tilt) sin(rot), sin(tilt) cos(rot))`` (zyx).

    Parameters
    ----------
    rot, tilt : ArrayLike
        RELION Euler angles in degrees, broadcastable against each other.

    Returns
    -------
    NDArray[np.float64]
        ``(..., 3)`` zyx unit vectors.
    """
    rot = np.deg2rad(np.asarray(rot, dtype=np.float64))
    tilt = np.deg2rad(np.asarray(tilt, dtype=np.float64))
    rot, tilt = np.broadcast_arrays(rot, tilt)
    z = np.cos(tilt)
    y = np.sin(tilt) * np.sin(rot)
    x = np.sin(tilt) * np.cos(rot)
    return np.stack([z, y, x], axis=-1)


def viewing_direction_to_relion_rot_tilt(
    directions: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """RELION ``rot`` and ``tilt`` (degrees) of zyx viewing directions.

    Inverse of :func:`relion_rot_tilt_to_viewing_direction`. ``rot`` is in
    ``[0, 360)`` and ``tilt`` in ``[0, 180]``; ``rot`` is arbitrary (0) where the
    direction is along +z or -z.

    Parameters
    ----------
    directions : ArrayLike
        ``(..., 3)`` zyx vectors; they are normalised first.

    Returns
    -------
    rot, tilt : tuple[NDArray[np.float64], NDArray[np.float64]]
        Arrays of shape ``(...)``.
    """
    directions = np.asarray(directions, dtype=np.float64)
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    z, y, x = directions[..., 0], directions[..., 1], directions[..., 2]
    tilt = np.rad2deg(np.arccos(np.clip(z, -1.0, 1.0)))
    rot = np.mod(np.rad2deg(np.arctan2(y, x)), 360.0)
    rot = np.where(rot >= 360.0, rot - 360.0, rot)  # np.mod(-tiny, 360) == 360.0
    return rot, tilt
