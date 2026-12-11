"""Read particle poses from RELION STAR and cryoSPARC .cs files."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import starfile

from teamtomo_orientation_distribution._poses import (
    cryosparc_pose_to_rotation_matrix,
    relion_euler_to_rotation_matrix,
)

if TYPE_CHECKING:
    from os import PathLike

    from numpy.typing import NDArray

__all__ = ["read_cryosparc_poses", "read_poses", "read_relion_poses"]


def read_relion_poses(
    star_file: str | PathLike[str], block: str = "particles"
) -> NDArray[np.float64]:
    """Zyx pose matrices of the particles in a RELION STAR file.

    Parameters
    ----------
    star_file : str | PathLike[str]
        STAR file with ``rlnAngleRot`` and ``rlnAngleTilt`` columns
        (``rlnAnglePsi`` is used if present, else 0).
    block : str
        Data block holding the particles. If the file has no block of that name
        but has exactly one block (e.g. a RELION 3.0 file), that block is used.

    Returns
    -------
    NDArray[np.float64]
        ``(n_particles, 3, 3)`` zyx rotation matrices, see
        :func:`relion_euler_to_rotation_matrix`.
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
    return relion_euler_to_rotation_matrix(rot, tilt, psi)


def read_cryosparc_poses(cs_file: str | PathLike[str]) -> NDArray[np.float64]:
    """Zyx pose matrices of the particles in a cryoSPARC ``.cs`` file.

    Parameters
    ----------
    cs_file : str | PathLike[str]
        cryoSPARC particle file (a numpy structured array) with an
        ``alignments3D/pose`` field.

    Returns
    -------
    NDArray[np.float64]
        ``(n_particles, 3, 3)`` zyx rotation matrices, see
        :func:`cryosparc_pose_to_rotation_matrix`.
    """
    with open(cs_file, "rb") as f:
        cs = np.load(f)
    field = "alignments3D/pose"
    if cs.dtype.names is None or field not in cs.dtype.names:
        raise ValueError(f"{cs_file} has no {field!r} field")
    return cryosparc_pose_to_rotation_matrix(cs[field])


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
