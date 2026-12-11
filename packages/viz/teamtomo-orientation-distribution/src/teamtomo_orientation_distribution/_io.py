"""Read particle poses from RELION STAR and cryoSPARC .cs files."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import starfile
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from os import PathLike

    from numpy.typing import ArrayLike, NDArray

__all__ = ["read_cryosparc_poses", "read_poses", "read_relion_poses"]


def _relion_euler_to_rotation_matrix(
    rot: ArrayLike, tilt: ArrayLike, psi: ArrayLike
) -> NDArray[np.float64]:
    """Zyx pose matrices from RELION Euler angles (degrees).

    RELION's ``(rot, tilt, psi)`` are ZYZ Euler angles. Its matrix ``A``
    (``Euler_angles2matrix``, xyz) maps volume coordinates to image coordinates,
    ``A = Rzyz(rot, tilt, psi).T`` with ``Rzyz`` the intrinsic ZYZ rotation, so the
    image is the volume rotated by ``A`` and projected along z. The pose is ``A``
    reordered to act on zyx vectors; its viewing direction is RELION's projection
    direction, ``(sin(tilt) cos(rot), sin(tilt) sin(rot), cos(tilt))`` in xyz.
    """
    rot, tilt, psi = np.broadcast_arrays(
        np.asarray(rot, dtype=np.float64),
        np.asarray(tilt, dtype=np.float64),
        np.asarray(psi, dtype=np.float64),
    )
    angles = np.stack([rot.ravel(), tilt.ravel(), psi.ravel()], axis=-1)
    rzyz = Rotation.from_euler("ZYZ", angles, degrees=True).as_matrix()
    a_xyz = np.swapaxes(rzyz, -1, -2).reshape(*rot.shape, 3, 3)
    return np.ascontiguousarray(a_xyz[..., ::-1, ::-1])


def _cryosparc_pose_to_rotation_matrix(pose: ArrayLike) -> NDArray[np.float64]:
    """Zyx pose matrices from cryoSPARC ``alignments3D/pose`` rotation vectors.

    cryoSPARC stores a pose as an axis-angle rotation vector (xyz components,
    radians). RELION's matrix of the same pose is the transpose of the rotation it
    describes, ``A = Rotation.from_rotvec(pose).as_matrix().T``, as in pyem's
    ``csparc2star.py`` (whose ``expmap`` builds that transpose directly). The pose
    is ``A`` reordered to act on zyx vectors. The rotation vector itself is *not*
    reversed: its components are xyz.
    """
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape[-1] != 3:
        raise ValueError(f"pose must have shape (..., 3), got {pose.shape}")
    rotation = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix()
    a_xyz = np.swapaxes(rotation, -1, -2).reshape(*pose.shape[:-1], 3, 3)
    return np.ascontiguousarray(a_xyz[..., ::-1, ::-1])


def read_relion_poses(
    star_file: str | PathLike[str], block: str = "particles"
) -> NDArray[np.float64]:
    """Zyx pose matrices of the particles in a RELION STAR file.

    Parameters
    ----------
    star_file : str | PathLike[str]
        STAR file with ``rlnAngleRot`` and ``rlnAngleTilt`` columns
        (``rlnAnglePsi`` is used if present, else 0). RELION's Euler angles are
        converted to the matrix of the same pose, so the viewing direction is
        RELION's projection direction.
    block : str
        Data block holding the particles. If the file has no block of that name
        but has exactly one block (e.g. a RELION 3.0 file), that block is used.

    Returns
    -------
    NDArray[np.float64]
        ``(n_particles, 3, 3)`` zyx rotation matrices.
    """
    star = starfile.read(star_file, always_dict=True)
    if block in star:
        df = star[block]
    elif len(star) == 1:
        df = next(iter(star.values()))
    else:
        raise ValueError(f"{star_file} has no {block!r} block; blocks: {list(star)}")
    missing = {"rlnAngleRot", "rlnAngleTilt"} - set(getattr(df, "columns", []))
    if missing:
        raise ValueError(f"{star_file} is missing columns {sorted(missing)}")
    rot = df["rlnAngleRot"].to_numpy(dtype=np.float64)
    tilt = df["rlnAngleTilt"].to_numpy(dtype=np.float64)
    psi = (
        df["rlnAnglePsi"].to_numpy(dtype=np.float64)
        if "rlnAnglePsi" in df.columns
        else np.zeros_like(rot)
    )
    return _relion_euler_to_rotation_matrix(rot, tilt, psi)


def read_cryosparc_poses(cs_file: str | PathLike[str]) -> NDArray[np.float64]:
    """Zyx pose matrices of the particles in a cryoSPARC ``.cs`` file.

    Parameters
    ----------
    cs_file : str | PathLike[str]
        cryoSPARC particle file (a numpy structured array) with an
        ``alignments3D/pose`` field: xyz rotation vectors, converted to the
        matrix of the same pose as pyem's ``csparc2star.py`` does.

    Returns
    -------
    NDArray[np.float64]
        ``(n_particles, 3, 3)`` zyx rotation matrices.
    """
    with open(cs_file, "rb") as f:
        cs = np.load(f)
    field = "alignments3D/pose"
    if cs.dtype.names is None or field not in cs.dtype.names:
        raise ValueError(f"{cs_file} has no {field!r} field")
    return _cryosparc_pose_to_rotation_matrix(cs[field])


def read_poses(file: str | PathLike[str]) -> NDArray[np.float64]:
    """Zyx pose matrices from a RELION ``.star`` or cryoSPARC ``.cs`` file.

    Parameters
    ----------
    file : str | PathLike[str]
        File to read; the reader is chosen by the suffix.

    Returns
    -------
    NDArray[np.float64]
        ``(n_particles, 3, 3)`` zyx rotation matrices.
    """
    suffix = Path(file).suffix.lower()
    if suffix == ".star":
        return read_relion_poses(file)
    if suffix == ".cs":
        return read_cryosparc_poses(file)
    raise ValueError(f"expected a .star or .cs file, got {file}")
