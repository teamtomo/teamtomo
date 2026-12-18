import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from torch_so3 import point_group_operators, symmetric_geodesic_distance

GROUP_ORDERS = {
    "C1": 1,
    "C2": 2,
    "C5": 5,
    "C7": 7,
    "D2": 4,
    "D3": 6,
    "D7": 14,
    "T": 12,
    "O": 24,
    "I1": 60,
    "I2": 60,
    "I3": 60,
    "I4": 60,
}

# RELION generator axes in xyz (relion/src/symmetries.cpp) with their orders
RELION_ICOSAHEDRAL_AXES_XYZ = {
    "I1": [
        ((1.0, 0.0, 0.0), 2),
        ((0.85065080702670, 0.0, -0.5257311142635), 5),
        ((0.9341723640, 0.3568220765, 0.0), 3),
    ],
    "I2": [
        ((0.0, 0.0, 1.0), 2),
        ((0.525731114, 0.0, 0.850650807), 5),
        ((0.0, 0.356822076, 0.934172364), 3),
    ],
    "I3": [
        ((-0.5257311143, 0.0, 0.8506508070), 2),
        ((0.0, 0.0, 1.0), 5),
        ((-0.4911234778630044, 0.3568220764705179, 0.7946544753759428), 3),
    ],
    "I4": [
        ((0.5257311143, 0.0, 0.8506508070), 2),
        ((0.8944271932547096, 0.0, 0.4472135909903704), 5),
        ((0.4911234778630044, 0.3568220764705179, 0.7946544753759428), 3),
    ],
}


def xyz_to_zyx(M_xyz: np.ndarray) -> torch.Tensor:
    """Matrices acting on xyz column vectors -> matrices acting on zyx."""
    return torch.as_tensor(np.ascontiguousarray(M_xyz[..., ::-1, ::-1]))


def contains(ops: torch.Tensor, M: torch.Tensor, tol: float = 1e-6) -> bool:
    return bool(((ops - M).abs().amax(dim=(-2, -1)) < tol).any())


def same_set(A: torch.Tensor, B: torch.Tensor, tol: float = 1e-6) -> bool:
    return len(A) == len(B) and all(contains(B, M, tol) for M in A)


def random_rotations(n: int, seed: int = 0) -> torch.Tensor:
    R = Rotation.random(n, random_state=seed).as_matrix()
    return torch.as_tensor(R, dtype=torch.float64)


@pytest.mark.parametrize(("symmetry", "order"), GROUP_ORDERS.items())
def test_group_structure(symmetry, order):
    ops = point_group_operators(symmetry, dtype=torch.float64)
    assert ops.shape == (order, 3, 3)
    eye = torch.eye(3, dtype=torch.float64)
    # identity first
    torch.testing.assert_close(ops[0], eye)
    # proper rotations
    torch.testing.assert_close(ops @ ops.transpose(-1, -2), eye.expand_as(ops))
    torch.testing.assert_close(
        torch.linalg.det(ops), torch.ones(order, dtype=torch.float64)
    )
    # closed under composition
    products = (ops[:, None] @ ops[None, :]).reshape(-1, 3, 3)
    assert all(contains(ops, M) for M in products)
    # no duplicates
    distances = (ops[:, None] - ops[None, :]).abs().amax(dim=(-2, -1))
    assert int((distances < 1e-6).sum()) == order


def test_case_insensitive_and_dtype_device():
    ops = point_group_operators("d4", dtype=torch.float32, device="cpu")
    assert ops.dtype == torch.float32
    assert ops.device.type == "cpu"
    torch.testing.assert_close(ops, point_group_operators("D4"))
    assert len(point_group_operators("i2")) == 60


@pytest.mark.parametrize("symmetry", ["C1", "C2", "C6", "D2", "D5", "T", "O"])
def test_matches_scipy(symmetry):
    scipy_ops = Rotation.create_group(symmetry, axis="Z").as_matrix()
    ops = point_group_operators(symmetry, dtype=torch.float64)
    assert same_set(ops, xyz_to_zyx(scipy_ops))


def test_i1_matches_scipy():
    scipy_ops = Rotation.create_group("I").as_matrix()
    ops = point_group_operators("I1", dtype=torch.float64)
    assert same_set(ops, xyz_to_zyx(scipy_ops))


@pytest.mark.parametrize("symmetry", ["I1", "I2", "I3", "I4"])
def test_icosahedral_contains_relion_axes(symmetry):
    ops = point_group_operators(symmetry, dtype=torch.float64)
    for axis, order in RELION_ICOSAHEDRAL_AXES_XYZ[symmetry]:
        axis = np.asarray(axis) / np.linalg.norm(axis)
        for k in range(1, order):
            rotvec = axis * 2 * math.pi * k / order
            M = xyz_to_zyx(Rotation.from_rotvec(rotvec).as_matrix())
            assert contains(ops, M, tol=1e-6), (symmetry, axis, order, k)


def test_icosahedral_settings_differ():
    settings = {s: point_group_operators(s, dtype=torch.float64) for s in GROUP_ORDERS}
    names = ["I1", "I2", "I3", "I4"]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not same_set(settings[a], settings[b]), (a, b)


def test_zyx_conversion():
    """Operators act on zyx vectors: v_zyx' = M_zyx v_zyx == flip(M_xyz v_xyz)."""
    x, y, z = (torch.tensor(v, dtype=torch.float64) for v in np.eye(3)[::-1])
    # x, y, z unit vectors in zyx order
    torch.testing.assert_close(x, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))

    # C4: +90 deg about z maps x -> y and fixes z
    c4 = point_group_operators("C4", dtype=torch.float64)
    assert any(torch.allclose(M @ x, y) and torch.allclose(M @ z, z) for M in c4)

    # D2's 2-fold on x fixes x and flips y, z
    d2 = point_group_operators("D2", dtype=torch.float64)
    assert any(torch.allclose(M @ x, x) and torch.allclose(M @ y, -y) for M in d2)

    # general check against the xyz operators of I3 (a frame with no axis symmetry)
    ops_zyx = point_group_operators("I3", dtype=torch.float64)
    ops_xyz = ops_zyx.flip(-2, -1)
    v_xyz = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64)
    expected_zyx = (ops_xyz @ v_xyz).flip(-1)
    torch.testing.assert_close(ops_zyx @ v_xyz.flip(-1), expected_zyx)
    # and I3's 5-fold axis lies on z: in zyx that is the first component
    five_fold = xyz_to_zyx(Rotation.from_rotvec([0, 0, 2 * math.pi / 5]).as_matrix())
    assert contains(ops_zyx, five_fold)
    assert torch.allclose(five_fold @ z, z)


@pytest.mark.parametrize("bad", ["I", "i", " I "])
def test_bare_icosahedral_raises(bad):
    with pytest.raises(ValueError, match="I1"):
        point_group_operators(bad)


@pytest.mark.parametrize("bad", ["", "C0", "D0", "C", "Q2", "I5", "C2.5", "Cx"])
def test_unknown_symmetry_raises(bad):
    with pytest.raises(ValueError):
        point_group_operators(bad)


@pytest.mark.parametrize("symmetry", ["C3", "D4", "T", "O", "I2"])
def test_symmetric_distance_zero_for_equivalent_poses(symmetry):
    ops = point_group_operators(symmetry, dtype=torch.float64)
    R = random_rotations(5)
    equivalent = R[:, None] @ ops[None]  # (5, N, 3, 3)
    d = symmetric_geodesic_distance(R[:, None], equivalent, ops)
    assert d.shape == (5, len(ops))
    assert float(d.abs().max()) < 1e-6


@pytest.mark.parametrize("symmetry", ["C3", "D4", "T", "O", "I2"])
def test_symmetric_distance_properties(symmetry):
    ops = point_group_operators(symmetry, dtype=torch.float64)
    R1, R2 = random_rotations(20, seed=1), random_rotations(20, seed=2)
    d = symmetric_geodesic_distance(R1, R2, ops)
    plain = symmetric_geodesic_distance(R1, R2, ops[:1])
    assert d.shape == (20,)
    assert bool((d >= 0).all()) and bool((d <= plain + 1e-12).all())
    # symmetric in its arguments
    torch.testing.assert_close(d, symmetric_geodesic_distance(R2, R1, ops))
    # invariant to symmetry operations applied to either pose
    for S in ops:
        torch.testing.assert_close(d, symmetric_geodesic_distance(R1 @ S, R2, ops))
        torch.testing.assert_close(d, symmetric_geodesic_distance(R1, R2 @ S, ops))
    # invariant to a common change of lab frame
    Q = random_rotations(1, seed=3)
    torch.testing.assert_close(d, symmetric_geodesic_distance(Q @ R1, Q @ R2, ops))


def test_symmetric_distance_c1_is_geodesic_distance():
    ops = point_group_operators("C1", dtype=torch.float64)
    R1, R2 = random_rotations(50, seed=4), random_rotations(50, seed=5)
    d = symmetric_geodesic_distance(R1, R2, ops)
    expected = (
        Rotation.from_matrix(R1.numpy()).inv() * Rotation.from_matrix(R2.numpy())
    ).magnitude()
    torch.testing.assert_close(d, torch.as_tensor(expected))


def test_symmetric_distance_broadcasts():
    ops = point_group_operators("D2")
    R1 = random_rotations(4).float()
    R2 = random_rotations(3, seed=7).float()
    d = symmetric_geodesic_distance(R1[:, None], R2[None, :], ops)
    assert d.shape == (4, 3)
