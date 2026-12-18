import pytest
import torch

from torch_so3 import point_group_operators
from torch_so3.angular_ranges import SymmetryRanges, get_symmetry_ranges


def test_default_symmetry():
    result = get_symmetry_ranges()
    expected = SymmetryRanges(
        phi_min=0.0,
        phi_max=360.0,
        theta_min=0.0,
        theta_max=180.0,
        psi_min=0.0,
        psi_max=360.0,
    )
    assert result == expected


def test_symmetry_group_C():
    result = get_symmetry_ranges(symmetry_group="C", symmetry_order=2)
    expected = SymmetryRanges(
        phi_min=0.0,
        phi_max=180.0,
        theta_min=0.0,
        theta_max=180.0,
        psi_min=0.0,
        psi_max=360.0,
    )
    assert result == expected


def test_symmetry_group_D():
    result = get_symmetry_ranges(symmetry_group="D", symmetry_order=2)
    expected = SymmetryRanges(
        phi_min=0.0,
        phi_max=180.0,
        theta_min=0.0,
        theta_max=90.0,
        psi_min=0.0,
        psi_max=360.0,
    )
    assert result == expected


def test_symmetry_group_T():
    result = get_symmetry_ranges(symmetry_group="T")
    expected = SymmetryRanges(
        phi_min=0.0,
        phi_max=180.0,
        theta_min=0,
        theta_max=54.7356,
        psi_min=0.0,
        psi_max=360.0,
    )
    assert result == expected


def test_symmetry_group_O():
    result = get_symmetry_ranges(symmetry_group="O")
    expected = SymmetryRanges(
        phi_min=0.0,
        phi_max=90.0,
        theta_min=0.0,
        theta_max=54.7356,
        psi_min=0.0,
        psi_max=360.0,
    )
    assert result == expected


def test_symmetry_group_I():
    result = get_symmetry_ranges(symmetry_group="I")
    expected = SymmetryRanges(
        phi_min=0.0,
        phi_max=180.0,
        theta_min=0.0,
        theta_max=31.7,
        psi_min=0.0,
        psi_max=360.0,
    )
    assert result == expected


def test_invalid_symmetry_group():
    with pytest.raises(ValueError, match="Symmetry group not recognized"):
        get_symmetry_ranges(symmetry_group="invalid")


@pytest.mark.parametrize("symmetry", ["C1", "C4", "D1", "D3", "T", "O"])
def test_full_symbol_matches_group_and_order(symmetry):
    order = int(symmetry[1:] or 1)
    expected = get_symmetry_ranges(symmetry[0], order)
    assert get_symmetry_ranges(symmetry) == expected
    assert get_symmetry_ranges(f" {symmetry.lower()} ") == expected


@pytest.mark.parametrize("symmetry", ["C4", "D2", "I3"])
def test_matching_order_in_symbol_and_argument(symmetry):
    number = int(symmetry[1:])
    assert get_symmetry_ranges(symmetry, number) == get_symmetry_ranges(symmetry)


@pytest.mark.parametrize(("symmetry", "order"), [("C4", 2), ("C4", 1), ("D2", 3)])
def test_conflicting_order_raises(symmetry, order):
    with pytest.raises(ValueError, match="does not match"):
        get_symmetry_ranges(symmetry, order)


@pytest.mark.parametrize("symmetry", ["", "X3", "C0", "D-1", "Cx", "I5"])
def test_invalid_symbol(symmetry):
    with pytest.raises(ValueError, match="Symmetry group not recognized"):
        get_symmetry_ranges(symmetry)


@pytest.mark.parametrize(
    "symmetry",
    ["C1", "C3", "D1", "D2", "D7", "T", "O", "I1", "I2", "I3", "I4"],
)
def test_ranges_cover_every_direction(symmetry):
    """Every direction has a copy in the ranges, in the frame of the operators."""
    generator = torch.Generator().manual_seed(0)
    directions = torch.randn(20_000, 3, dtype=torch.float64, generator=generator)
    directions /= directions.norm(dim=-1, keepdim=True)
    operators = point_group_operators(symmetry, dtype=torch.float64)
    z, y, x = torch.einsum("nij,kj->ikn", operators, directions)
    theta = torch.rad2deg(torch.acos(z.clamp(-1, 1)))
    phi = torch.rad2deg(torch.atan2(y, x)) % 360

    ranges = get_symmetry_ranges(symmetry)
    tol = 0.02  # degrees, the table rounds its angles
    inside = (theta <= ranges.theta_max + tol) & (phi <= ranges.phi_max + tol)
    assert bool(inside.any(dim=-1).all())
