"""Generate Euler angles ranges applying symmetry operations."""

from typing import NamedTuple

from .point_groups import _parse_symmetry


class SymmetryRanges(NamedTuple):
    """NamedTuple child class for `get_symmetry_ranges` return type.

    All angles are in degrees.

    Attributes
    ----------
    phi_min : float
        Minimum phi angle.
    phi_max : float
        Maximum phi angle.
    theta_min : float
        Minimum theta angle.
    theta_max : float
        Maximum theta angle.
    psi_min : float
        Minimum psi angle.
    psi_max : float
        Maximum psi angle.
    """

    phi_min: float
    phi_max: float
    theta_min: float
    theta_max: float
    psi_min: float
    psi_max: float


def get_symmetry_ranges(
    symmetry_group: str = "C",
    symmetry_order: int | None = None,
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
    symmetry_order : int or None, optional
        Order of a "C" or "D" group given by its letter alone; None (default)
        means 1. When ``symmetry_group`` already includes a number ("C4", "I2"),
        leave this out or give the same number. Ignored for "T", "O" and "I".

    Returns
    -------
    SymmetryRanges
        NamedTuple containing the min/max for phi, theta, and psi.
    """
    symbol = symmetry_group.strip().upper()
    if symbol in {"C", "D"}:
        symmetry_group = symbol
        symmetry_order = 1 if symmetry_order is None else symmetry_order
    else:
        symmetry_group, number = _parse_symmetry(symbol)
        if symmetry_order is not None and number != 0 and symmetry_order != number:
            raise ValueError(
                f"symmetry_order={symmetry_order} does not match the number in "
                f"{symbol!r}."
            )
        symmetry_order = number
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
