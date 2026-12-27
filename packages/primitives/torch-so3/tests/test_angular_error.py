"""Tests for the worst-case angular error of SO(3) grids."""

import math

import pytest
import torch
from scipy.spatial.transform import Rotation

from torch_so3 import (
    get_uniform_euler_angles,
    uniform_grid_with_max_error,
    worst_case_angular_error,
)
from torch_so3.angular_error import (
    _euler_zyz_to_matrices_zyx,
    _load_table,
    _uniform_grid_angles,
)


def _random_rotations(n: int, seed: int) -> torch.Tensor:
    return torch.tensor(Rotation.random(n, random_state=seed).as_matrix())


def _rotations_about_z(n: int) -> torch.Tensor:
    angles = torch.zeros(n, 3, dtype=torch.float64)
    angles[:, 2] = torch.arange(n) * 360 / n
    return _euler_zyz_to_matrices_zyx(angles)


def _distance_to_nearest(probes: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Brute-force angle in degrees from each probe to its nearest grid rotation."""
    trace = probes.reshape(-1, 9) @ grid.reshape(-1, 9).T
    return torch.rad2deg(torch.acos(((trace.amax(-1) - 1) / 2).clamp(-1, 1)))


def test_euler_conversion_matches_scipy_in_zyx():
    angles = get_uniform_euler_angles(theta_step=30, psi_step=30)
    xyz = Rotation.from_euler("ZYZ", angles.numpy(), degrees=True).as_matrix()
    matrices = _euler_zyz_to_matrices_zyx(angles)
    assert torch.allclose(matrices, torch.tensor(xyz).flip(-1, -2))
    # A rotation about z leaves the first (z) component of a zyx vector unchanged
    z = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    assert torch.allclose(_rotations_about_z(5) @ z, z.expand(5, 3))


@pytest.mark.parametrize(
    ("grid", "expected"),
    [
        # Half turns are the farthest rotations from the identity
        (torch.eye(3)[None], 180.0),
        # Half turns about axes perpendicular to z are as far from every z rotation
        (_rotations_about_z(12), 180.0),
        # Point groups: the maximum misorientation of each symmetry
        (torch.tensor(Rotation.create_group("D2").as_matrix()), 120.0),
        (torch.tensor(Rotation.create_group("T").as_matrix()), 90.0),
        (
            torch.tensor(Rotation.create_group("O").as_matrix()),
            math.degrees(2 * math.acos((2 + math.sqrt(2)) / 4)),  # 62.8 degrees
        ),
    ],
    ids=["identity", "Cn", "D2", "T", "O"],
)
def test_worst_case_angular_error_known_values(grid, expected):
    error = worst_case_angular_error(grid, n_probes=20_000)
    assert error == pytest.approx(expected, rel=1e-3)
    assert error <= expected + 1e-6  # measured from below


def test_worst_case_angular_error_holds_for_fresh_probes():
    grid = _euler_zyz_to_matrices_zyx(
        get_uniform_euler_angles(theta_step=30, psi_step=30)
    )
    error = worst_case_angular_error(grid)
    farthest = _distance_to_nearest(_random_rotations(20_000, seed=1), grid).max()
    assert 0.95 * error < farthest <= error + 1e-6
    # Another seed agrees, and so does the grid in xyz or rotated as a whole
    assert worst_case_angular_error(grid, seed=1) == pytest.approx(error, rel=1e-3)
    assert worst_case_angular_error(grid.flip(-1, -2)) == pytest.approx(error, rel=1e-3)
    rotated = _random_rotations(1, seed=2) @ grid
    assert worst_case_angular_error(rotated) == pytest.approx(error, rel=1e-3)


def test_worst_case_angular_error_input_handling():
    grid = _rotations_about_z(6)
    error = worst_case_angular_error(grid, n_probes=1000)
    batched = grid.reshape(2, 3, 3, 3).float().requires_grad_()
    assert worst_case_angular_error(batched, n_probes=1000) == pytest.approx(
        error, rel=1e-3
    )
    with pytest.raises(ValueError, match="shape"):
        worst_case_angular_error(torch.zeros(5, 4))
    with pytest.raises(ValueError, match="at least one"):
        worst_case_angular_error(torch.zeros(0, 3, 3))
    with pytest.raises(ValueError, match="n_probes"):
        worst_case_angular_error(grid, n_probes=0)


@pytest.mark.parametrize("max_error", [60.0, 10.0])
def test_uniform_grid_with_max_error_meets_target(max_error):
    grid = uniform_grid_with_max_error(max_error)
    assert grid.shape[1:] == (3, 3)
    assert torch.allclose(
        grid @ grid.mT, torch.eye(3, dtype=grid.dtype).expand_as(grid)
    )
    assert 0.9 * max_error < worst_case_angular_error(grid) <= max_error


@pytest.mark.slow
def test_uniform_grid_with_max_error_is_smallest():
    """No smaller grid with whole numbers of steps meets the target."""
    max_error = 25.0
    size = len(uniform_grid_with_max_error(max_error))
    # A single probe farther than max_error from a grid proves the grid fails
    probes = _random_rotations(20_000, seed=3)
    n_checked = 0
    for n_theta in range(1, 12):
        for n_psi in range(1, 40):
            angles = _uniform_grid_angles(n_theta, n_psi)
            if len(angles) < size:
                grid = _euler_zyz_to_matrices_zyx(angles)
                assert _distance_to_nearest(probes, grid).max() > max_error
                n_checked += 1
    assert n_checked > 50


def test_uniform_grid_with_max_error_limits():
    assert len(uniform_grid_with_max_error(180.0)) == 2
    for max_error in (0.1, 0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="max_error_degrees must be at least"):
            uniform_grid_with_max_error(max_error)


def test_table_is_sorted_and_matches_grids():
    table = _load_table()
    errors = [error for _, _, error in table]
    sizes = [
        len(_uniform_grid_angles(n_theta, 1)) * n_psi for n_theta, n_psi, _ in table
    ]
    assert errors == sorted(set(errors), reverse=True)
    assert sizes == sorted(sizes)
    for n_theta, n_psi, error in table[:200:20]:
        angles = _uniform_grid_angles(n_theta, n_psi)
        assert angles[:, 1].max() <= 180 + 1e-6
        assert angles[:, 2].unique().numel() == n_psi
        measured = worst_case_angular_error(_euler_zyz_to_matrices_zyx(angles))
        assert measured == pytest.approx(error, rel=1e-3)
