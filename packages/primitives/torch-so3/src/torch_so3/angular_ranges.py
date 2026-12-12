"""Generate Euler angles ranges applying symmetry operations."""

from typing import NamedTuple

from .point_groups import _parse_symmetry


class SymmetryRanges(NamedTuple):
    """NamedTuple child class for 'get_symmetry_ranges' return type."""

    phi_min: float
    phi_max: float
    theta_min: float
    theta_max: float
    psi_min: float
    psi_max: float


def get_symmetry_ranges(
    symmetry_group: str = "C",
    symmetry_order: int = 1,
) -> SymmetryRanges:
    """
    Generate Euler angle ranges based on symmetry group.

    The (phi, theta) ranges contain at least one symmetry-equivalent copy of
    every direction, for the frames of :func:`~torch_so3.point_group_operators`.

    Parameters
    ----------
    symmetry_group : str, optional
        Point group symbol, e.g. "C4", "D2", "T", "O", "I1"-"I4", or the group
        letter alone with ``symmetry_order``. Bare "I" uses the ranges shared by
        "I1" and "I2". Default is "C".
    symmetry_order : int, optional
        Order of the symmetry group, used only when ``symmetry_group`` is "C" or
        "D". Default is 1.

    Returns
    -------
    SymmetryRanges
        NamedTuple containing the min/max for phi, theta, and psi.
    """
    symmetry_group = symmetry_group.strip().upper()
    if symmetry_group not in {"C", "D"}:
        symmetry_group, symmetry_order = _parse_symmetry(symmetry_group)
    phi_max = 360.0
    theta_max = 180.0
    psi_max = 360.0
    if symmetry_group == "C":
        phi_max = 360 / float(symmetry_order)
    elif symmetry_group == "D":
        phi_max = 360 / float(symmetry_order)
        theta_max = 90.0
    elif symmetry_group == "T":
        phi_max = 180.0
        theta_max = 54.7356
    elif symmetry_group == "O":
        phi_max = 90.0
        theta_max = 54.7356
    elif symmetry_order in {3, 4}:  # I3 and I4 have a 5-fold axis on z
        phi_max = 72.0
        theta_max = 37.3774  # angle between neighbouring 5-fold and 3-fold axes
    else:  # I, I1 and I2 have a 2-fold axis on z
        phi_max = 180.0
        theta_max = 31.7  # angle between neighbouring 2-fold and 5-fold axes

    return SymmetryRanges(
        phi_min=0.0,
        phi_max=phi_max,
        theta_min=0.0,
        theta_max=theta_max,
        psi_min=0.0,
        psi_max=psi_max,
    )
