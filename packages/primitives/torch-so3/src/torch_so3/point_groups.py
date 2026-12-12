"""Point group symmetry operators and symmetry-aware rotation distance.

Conventions
-----------
Rotations are 3x3 matrices acting on zyx column vectors (``v' = R @ v``).

Symmetry operators ``S`` act on the frame of a symmetric object and leave its
density invariant, ``V(S y) = V(y)``. They right-multiply poses: a pose ``R``
(object frame -> lab frame) and the pose ``R @ S`` place the same density, so
the poses equivalent to ``R`` are ``{R @ S}``.
"""

import math
import re

import torch

__all__ = ["point_group_operators", "symmetric_geodesic_distance"]

# Generator axes (xyz, physical) and orders of the icosahedral settings 1-4 of
# RELION (src/symmetries.cpp). I1 generates the same group as SciPy's
# ``Rotation.create_group("I")``; I2 is RELION's default ``I``.
_ICOSAHEDRAL_GENERATORS_XYZ: dict[int, list[tuple[tuple[float, float, float], int]]] = {
    1: [
        ((1.0, 0.0, 0.0), 2),
        ((0.85065080702670, 0.0, -0.5257311142635), 5),
        ((0.9341723640, 0.3568220765, 0.0), 3),
    ],
    2: [
        ((0.0, 0.0, 1.0), 2),
        ((0.525731114, 0.0, 0.850650807), 5),
        ((0.0, 0.356822076, 0.934172364), 3),
    ],
    3: [
        ((-0.5257311143, 0.0, 0.8506508070), 2),
        ((0.0, 0.0, 1.0), 5),
        ((-0.4911234778630044, 0.3568220764705179, 0.7946544753759428), 3),
    ],
    4: [
        ((0.5257311143, 0.0, 0.8506508070), 2),
        ((0.8944271932547096, 0.0, 0.4472135909903704), 5),
        ((0.4911234778630044, 0.3568220764705179, 0.7946544753759428), 3),
    ],
}

_X = (1.0, 0.0, 0.0)
_Z = (0.0, 0.0, 1.0)
_D111 = (1.0, 1.0, 1.0)


def point_group_operators(
    symmetry: str,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Rotation matrices of a point group, acting on zyx column vectors.

    Frames (axes given in physical xyz):

    - ``Cn``: n-fold axis on z.
    - ``Dn``: n-fold axis on z, 2-fold axis on x.
    - ``T``: 2-fold axes on x, y and z, 3-fold axis on (1, 1, 1). This is the
      SciPy frame; RELION's ``T`` differs (3-fold axis on z).
    - ``O``: 4-fold axes on x, y and z, 3-fold axis on (1, 1, 1).
    - ``I1``-``I4``: RELION's icosahedral settings. ``I1`` is the same group as
      SciPy's ``Rotation.create_group("I")``; ``I2`` is RELION's default ``I``.

    ``Cn``, ``Dn`` and ``O`` match both SciPy (``axis="Z"``) and RELION.

    Parameters
    ----------
    symmetry : str
        Point group symbol (case-insensitive): ``C1``, ``Cn``, ``Dn``, ``T``,
        ``O``, ``I1``, ``I2``, ``I3`` or ``I4``. Bare ``I`` is rejected because
        the icosahedral setting is ambiguous.
    dtype : torch.dtype
        Floating point dtype of the output.
    device : torch.device | str | None
        Device of the output.

    Returns
    -------
    torch.Tensor
        `(N, 3, 3)` rotation matrices acting on zyx column vectors, identity
        first.
    """
    group, order = _parse_symmetry(symmetry)
    if group == "I":
        if order == 0:
            raise ValueError(
                "Icosahedral symmetry 'I' is ambiguous: specify the setting as one "
                "of 'I1' (SciPy's create_group('I')), 'I2' (RELION's default 'I'), "
                "'I3' or 'I4'."
            )
        generators = [
            _axis_angle_matrix(axis, 2 * math.pi / n)
            for axis, n in _ICOSAHEDRAL_GENERATORS_XYZ[order]
        ]
    elif group == "T":
        generators = [
            _axis_angle_matrix(_Z, math.pi),
            _axis_angle_matrix(_X, math.pi),
            _axis_angle_matrix(_D111, 2 * math.pi / 3),
        ]
    elif group == "O":
        generators = [
            _axis_angle_matrix(_Z, math.pi / 2),
            _axis_angle_matrix(_D111, 2 * math.pi / 3),
        ]
    else:
        generators = [_axis_angle_matrix(_Z, 2 * math.pi / order)]
        if group == "D":
            generators.append(_axis_angle_matrix(_X, math.pi))
    operators_xyz = _group_closure(generators)
    operators_zyx = operators_xyz.flip(-2, -1)  # P @ M @ P, P anti-diagonal
    return operators_zyx.to(dtype=dtype, device=device)


def symmetric_geodesic_distance(
    R1: torch.Tensor, R2: torch.Tensor, operators: torch.Tensor
) -> torch.Tensor:
    """Geodesic distance between rotations modulo a point group.

    Computes ``min_S angle(R1^T @ R2 @ S)`` over the symmetry operators ``S``.
    Operators right-multiply poses: ``R @ S`` places the same density as ``R``,
    so this is the smallest rotation angle between ``R1`` and any pose
    equivalent to ``R2``.

    Parameters
    ----------
    R1 : torch.Tensor
        `(..., 3, 3)` rotation matrices.
    R2 : torch.Tensor
        `(..., 3, 3)` rotation matrices, broadcastable with ``R1``.
    operators : torch.Tensor
        `(N, 3, 3)` symmetry operators, e.g. from
        :func:`point_group_operators`, in the same coordinate convention as
        ``R1`` and ``R2``.

    Returns
    -------
    torch.Tensor
        `(...)` distances in radians, in ``[0, pi]``.
    """
    relative = R1.transpose(-1, -2) @ R2  # (..., 3, 3)
    relative = relative[..., None, :, :] @ operators  # (..., N, 3, 3)
    return _rotation_angle(relative).amin(dim=-1)


def _parse_symmetry(symmetry: str) -> tuple[str, int]:
    """Split a point group symbol into its letter and number.

    The number is the order ``n`` of ``Cn`` and ``Dn``, the setting (1-4) of
    ``I1``-``I4``, and 0 where the symbol has none (``T``, ``O``, bare ``I``).
    """
    match = re.fullmatch(
        r"([CD])([1-9][0-9]*)|([TO])|(I)([1-4])?", symmetry.strip().upper()
    )
    if match is None:
        raise ValueError(
            f"Symmetry group not recognized: {symmetry!r}. Expected Cn, Dn, T, O, "
            "or I1-I4."
        )
    cyclic_or_dihedral, n, cubic, icosahedral, setting = match.groups()
    return cyclic_or_dihedral or cubic or icosahedral, int(n or setting or 0)


def _rotation_angle(R: torch.Tensor) -> torch.Tensor:
    """Rotation angle (radians) of `(..., 3, 3)` rotations, stable near 0, pi."""
    trace = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    skew = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    return torch.atan2(torch.linalg.vector_norm(skew, dim=-1), trace - 1)


def _axis_angle_matrix(axis: tuple[float, float, float], angle: float) -> torch.Tensor:
    """Right-handed rotation by ``angle`` (radians) about ``axis``, float64."""
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / torch.linalg.vector_norm(a)
    K = torch.zeros(3, 3, dtype=torch.float64)
    K[0, 1], K[0, 2], K[1, 2] = -a[2], a[1], -a[0]
    K = K - K.T
    eye = torch.eye(3, dtype=torch.float64)
    return eye + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def _group_closure(
    generators: list[torch.Tensor], tol: float = 1e-6, max_order: int = 200
) -> torch.Tensor:
    """All products of ``generators``: the finite group they generate.

    Returns `(N, 3, 3)` float64 matrices with the identity first.
    """
    elements = [torch.eye(3, dtype=torch.float64)]
    frontier = list(elements)
    while frontier:
        new = []
        for A in frontier:
            for g in generators:
                M = g @ A
                if any(float((M - E).abs().max()) < tol for E in elements):
                    continue
                elements.append(M)
                new.append(M)
                if len(elements) > max_order:
                    raise ValueError(
                        f"Generators do not close within {max_order} elements."
                    )
        frontier = new
    return torch.stack(elements)
