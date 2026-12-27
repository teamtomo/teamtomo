import math

import pytest
import torch

from torch_affine_utils.transforms_3d import Rx, Ry, Rz, T, S

TRANSFORMS = [Rx, Ry, Rz, T, S]


def _zyx(v):
    """A homogeneous zyxw column vector."""
    return torch.tensor([*v, 1.0]).view((4, 1))


def test_rotation_around_x():
    """Rotation of y around x should become z (zyx vectors)."""
    assert torch.allclose(Rx(90) @ _zyx([0, 1, 0]), _zyx([1, 0, 0]), atol=1e-6)
    assert torch.allclose(Rx(90) @ _zyx([1, 0, 0]), _zyx([0, -1, 0]), atol=1e-6)
    assert torch.allclose(Rx(90) @ _zyx([0, 0, 1]), _zyx([0, 0, 1]), atol=1e-6)


def test_rotation_around_y():
    """Rotation of z around y should be x (zyx vectors)."""
    assert torch.allclose(Ry(90) @ _zyx([1, 0, 0]), _zyx([0, 0, 1]), atol=1e-6)
    assert torch.allclose(Ry(90) @ _zyx([0, 0, 1]), _zyx([-1, 0, 0]), atol=1e-6)
    assert torch.allclose(Ry(90) @ _zyx([0, 1, 0]), _zyx([0, 1, 0]), atol=1e-6)


def test_rotation_around_z():
    """Rotation of x around z should give y (zyx vectors)."""
    assert torch.allclose(Rz(90) @ _zyx([0, 0, 1]), _zyx([0, 1, 0]), atol=1e-6)
    assert torch.allclose(Rz(90) @ _zyx([0, 1, 0]), _zyx([0, 0, -1]), atol=1e-6)
    assert torch.allclose(Rz(90) @ _zyx([1, 0, 0]), _zyx([1, 0, 0]), atol=1e-6)


@pytest.mark.parametrize(
    ("rotation", "xyz_rows"),
    [
        (Rx, lambda c, s: [[1, 0, 0], [0, c, -s], [0, s, c]]),
        (Ry, lambda c, s: [[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        (Rz, lambda c, s: [[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    ],
)
def test_rotations_are_the_xyz_matrices_reversed(rotation, xyz_rows):
    """At 30 degrees no entry is shared by the xyz and zyx forms by symmetry."""
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    xyz = torch.tensor(xyz_rows(c, s))
    expected = torch.flip(xyz, dims=(-2, -1))
    assert torch.allclose(rotation(30)[:3, :3], expected, atol=1e-6)
    assert not torch.allclose(rotation(30)[:3, :3], xyz, atol=1e-6)


@pytest.mark.parametrize("rotation", [Rx, Ry, Rz])
def test_rotations_take_no_order_option(rotation):
    with pytest.raises(TypeError):
        rotation(30, zyx=True)


def test_translation():
    """Translations"""
    M = T([1, 2, 3])
    v = torch.tensor([0, 0, 0, 1]).view((4, 1)).float()
    expected = torch.tensor([1, 2, 3, 1]).view((4, 1)).float()
    assert torch.allclose(M @ v, expected, atol=1e-6)


def test_scaling():
    """Translations"""
    M = S([1, 2, 3])
    v = torch.tensor([1, 1, 1, 1]).view((4, 1)).float()
    expected = torch.tensor([1, 2, 3, 1]).view((4, 1)).float()
    assert torch.allclose(M @ v, expected, atol=1e-6)


def test_devices():
    """Test that the matrices are created on the correct device."""
    for op in TRANSFORMS:
        assert op(torch.tensor(0)).device.type == "cpu"
        assert op(torch.tensor(0, device="meta")).device.type == "meta"
        # Wish we could test this, but it doesn't work
        # because we can't grab data from a meta tensor
        # assert op(torch.tensor(0, device="meta"), device="cpu").device.type == 'cpu'
        assert op(torch.tensor(0), device="meta").device.type == "meta"


def test_batching():
    """Test that the matrices are created with the correct batch size."""

    # Single values should give 4x4 matrices for all transforms
    for op in TRANSFORMS:
        # Test with a single value
        matrix = op(0)
        assert matrix.shape == (4, 4)

    # 1D tensor should give (n,4,4) matrices for all transforms
    for op in [Rx, Ry, Rz]:
        assert op(torch.tensor([0, 90, 180, 250])).shape == (4, 4, 4)

    # 1D tensor with length 3 should result in 4x4 matrices for T and S
    for op in [T, S]:
        matrix = op(torch.tensor([0, 90, 180]))
        assert matrix.shape == (4, 4)

    # 1D tensors with length greater than 3 should raise an error for T and S
    for op in [T, S]:
        try:
            op(torch.tensor([0, 90, 180, 250]))
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"{op.__name__} should raise an error for 1D tensors with length > 3"
            )

    # 2D tensor should give (m,n,4,4) matrices for all rotations
    for op in [Rx, Ry, Rz]:
        assert op(torch.tensor([[0, 90], [180, 250]])).shape == (2, 2, 4, 4)

    # (n,3) tensor should result in (n,4,4) matrices for T and S
    for op in [T, S]:
        matrix = op(torch.tensor([[0, 0, 0], [5, 5, 5]]))
        assert matrix.shape == (2, 4, 4)

    # (n,>3) tensor should raise an error for T and S
    for op in [T, S]:
        try:
            op(torch.tensor([[0, 0, 0, 0], [5, 5, 5, 5]]))
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"{op.__name__} should raise an error for tensors with last "
                "dimension > 3"
            )


def test_batched_matrices_equal_single_matrices():
    """Entry (i, j) of a batch is the matrix for input (i, j)."""
    angles = torch.tensor([[10.0, 90.0, 200.0], [-30.0, 45.0, 0.0]])
    for op in [Rx, Ry, Rz]:
        matrices = op(angles)
        for i, j in torch.cartesian_prod(torch.arange(2), torch.arange(3)):
            assert torch.allclose(matrices[i, j], op(angles[i, j]))

    vectors = torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    for op in [T, S]:
        matrices = op(vectors)
        for i in range(2):
            assert torch.allclose(matrices[i], op(vectors[i]))


def test_backpropagation():
    """Test that gradients can be back propagated from output to input."""
    for op in TRANSFORMS:
        x = torch.tensor([90.0, 60.0, 30.0], requires_grad=True)
        y = op(x)
        assert y.requires_grad

        # y needs to be a scalar value (i.e. a loss) for backpropagation to work
        # hence the sum() operation
        y.sum().backward()
        assert x.grad is not None
