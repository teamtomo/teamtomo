"""Point-group symmetry expansion of poses."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = ["expand_symmetry", "symmetry_operators"]

_SYMMETRY_PATTERN = re.compile(r"^(C[1-9]\d*|D[1-9]\d*|T|O|I)$")


def symmetry_operators(symmetry: str) -> NDArray[np.float64]:
    """Rotation matrices of a point group, acting on zyx vectors.

    Parameters
    ----------
    symmetry : str
        Schoenflies symbol, case-insensitive: ``Cn`` or ``Dn`` (``n >= 1``),
        ``T``, ``O`` or ``I``. ``Cn`` and ``Dn`` have their n-fold axis along z,
        and ``Dn`` a 2-fold axis along x, as in RELION. ``T``, ``O`` and ``I``
        are in scipy's orientation (``Rotation.create_group``), which need not
        match a RELION ``T``/``O``/``I1``-``I4`` setting.

    Returns
    -------
    NDArray[np.float64]
        ``(n_operators, 3, 3)`` zyx rotation matrices; the first is the identity.
    """
    # TODO: switch to torch_so3.point_group_operators once teamtomo/teamtomo#280
    #  is released, and take its RELION-compatible T/O/I settings.
    symbol = symmetry.strip().upper()
    if not _SYMMETRY_PATTERN.match(symbol):
        raise ValueError(
            f"unknown symmetry {symmetry!r}: expected Cn, Dn (n >= 1), T, O or I"
        )
    operators = Rotation.create_group(symbol).as_matrix()
    # put the identity first so expanded poses start with the input pose
    identity = np.argmin(np.linalg.norm(operators - np.eye(3), axis=(-2, -1)))
    operators = np.roll(operators, -identity, axis=0)
    return np.ascontiguousarray(operators[..., ::-1, ::-1])


def expand_symmetry(rotation_matrices: ArrayLike, symmetry: str) -> NDArray[np.float64]:
    """All poses that a symmetric volume cannot tell apart from each pose.

    A volume with point-group symmetry is unchanged by each operator ``S``, so
    pose ``R`` and pose ``R @ S`` give the same image. Their viewing directions
    are ``d`` and ``S.T @ d``.

    Parameters
    ----------
    rotation_matrices : ArrayLike
        ``(..., 3, 3)`` zyx rotation matrices.
    symmetry : str
        Point group, see :func:`symmetry_operators`.

    Returns
    -------
    NDArray[np.float64]
        ``(..., n_operators, 3, 3)`` zyx rotation matrices; index 0 along the
        operator axis is the input pose.
    """
    rotation_matrices = np.asarray(rotation_matrices, dtype=np.float64)
    operators = symmetry_operators(symmetry)
    return rotation_matrices[..., None, :, :] @ operators
