import pytest
import torch
from torch_affine_utils.transforms_2d import T as T_2d, S as S_2d
from torch_affine_utils.transforms_3d import T as T_3d, S as S_3d
from torch_transform_image import (
    affine_transform_image_2d,
    affine_transform_image_3d,
    rotate_then_shift_image_2d,
    shift_then_rotate_image_2d,
    rotate_then_shift_image_3d,
    shift_then_rotate_image_3d,
)


def test_affine_transform_image_2d():
    # set up test image with dot at (18, 14)
    image = torch.zeros((28, 28), dtype=torch.float32)
    image[18, 14] = 1
    image = image.float()

    # check that image is zero at center
    assert image[14, 14] == 0

    # define transform
    M = T_2d([4, 0])  # move coordinates up 4 in h dim

    # sample
    result = affine_transform_image_2d(
        image,
        M,
        interpolation="bicubic",
    )

    # sanity check, array center which was 4 voxels below the dot should now be 1
    assert result.shape == image.shape
    assert result[14, 14] == 1
    assert result[18, 14] == 0


def test_affine_transform_image_2d_scaling():
    # set up test image with dot at (18, 14)
    image = torch.zeros((28, 28), dtype=torch.float32)
    image[18, 14] = 1
    image = image.float()

    # define transform
    M = S_2d([0.5, 0.5])  # Scale by 2

    # sample
    result = affine_transform_image_2d(
        image, M, interpolation="bicubic", output_shape=(56, 56)
    )

    # sanity check, array center which was 4 pixels below the dot should now be 1
    assert result.shape == (56, 56)
    assert result[36, 28] == 1
    assert result[18, 14] == 0


def test_rotate_shift_image_2d():
    image = torch.zeros((28, 28), dtype=torch.float32)
    image[18, 14] = 1
    image = image.float()

    result = rotate_then_shift_image_2d(
        image=image,
        rotate=90,
        shift_yx=[2, 0],
        interpolation="bicubic",
    )

    # sanity check, array center which was 4 voxels below the dot should now be 1
    assert image[12, 12] == 0
    assert result[16, 10] == 1
    assert result[18, 14] == 0


def test_shift_rotate_image_2d():
    image = torch.zeros((28, 28), dtype=torch.float32)
    image[18, 14] = 1
    image = image.float()

    result = shift_then_rotate_image_2d(
        image=image,
        rotate=90,
        shift_yx=[2, 0],
        interpolation="bicubic",
    )

    # sanity check, array center which was 4 voxels below the dot should now be 1
    assert image[12, 12] == 0
    assert result[14, 8] == 1
    assert result[18, 14] == 0


def test_affine_transform_image_3d():
    # set up test image with dot at (18, 14)
    image = torch.zeros((28, 28, 28), dtype=torch.float32)
    image[18, 14, 14] = 1
    image = image.float()

    # check that image is zero at center
    assert image[14, 14, 14] == 0

    # define transform
    M = T_3d([4, 0, 0])  # move coordinates up 4 in d dim

    # sample
    result = affine_transform_image_3d(
        image,
        M,
        interpolation="trilinear",
    )

    # sanity check, array center which was 4 voxels below the dot should now be 1
    assert result.shape == image.shape
    assert result[14, 14, 14] == 1
    assert result[18, 14, 14] == 0


def test_affine_transform_image_3d_scaling():
    # set up test image with dot at (18, 14)
    image = torch.zeros((28, 28, 28), dtype=torch.float32)
    image[18, 14, 14] = 1
    image = image.float()

    # define transform
    M = S_3d([0.5, 0.5, 0.5])  # scale by 2

    # sample
    result = affine_transform_image_3d(
        image,
        M,
        interpolation="trilinear",
        output_shape=(56, 56, 56),
    )

    # sanity check, array center which was 4 voxels below the dot should now be 1
    assert result.shape == (56, 56, 56)
    assert result[36, 28, 28] == 1
    assert result[18, 14, 14] == 0


def test_rotate_shift_image_3d():
    image = torch.zeros((28, 28, 28), dtype=torch.float32)
    image[14, 7, 14] = 1
    image = image.float()

    result = rotate_then_shift_image_3d(
        image=image,
        rotate_zyx=[90, 0, 0],
        shift_zyx=[0, 0, 5],
        interpolation="trilinear",
    )
    assert image[14, 14, 26] == 0
    assert torch.allclose(result[14, 14, 26], torch.tensor(1.0), atol=1e-6)
    assert result[14, 7, 14] == 0


def test_shift_rotate_image_3d():
    image = torch.zeros((28, 28, 28), dtype=torch.float32)
    image[14, 7, 14] = 1
    image = image.float()

    result = shift_then_rotate_image_3d(
        image=image,
        rotate_zyx=[90, 0, 0],
        shift_zyx=[0, 0, 5],
        interpolation="trilinear",
    )

    assert image[14, 19, 21] == 0
    assert torch.allclose(result[14, 19, 21], torch.tensor(1.0), atol=1e-6)
    assert result[14, 7, 14] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_rotate_then_shift_image_3d_cuda_device():
    image = torch.zeros((28, 28, 28), dtype=torch.float32, device="cuda")
    image[14, 7, 14] = 1

    result = rotate_then_shift_image_3d(
        image=image,
        rotate_zyx=[0, 30, 0],
        shift_zyx=[0, 0, 0],
        interpolation="trilinear",
    )
    assert result.device.type == "cuda"
    assert result.shape == image.shape
    assert torch.isfinite(result).all()


DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="no MPS device"
        ),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_affine_transform_image_2d_matrices_are_yx(device):
    """A shear whose yx and xy readings differ: (y, x) is read from (y + x/2, x)."""
    image = torch.zeros((16, 16), device=device)
    image[10, 4] = 1  # (y, x)
    M = torch.tensor([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device)
    result = affine_transform_image_2d(image, M, interpolation="nearest")
    # output (8, 4) reads input (8 + 4 / 2, 4) = (10, 4)
    assert torch.nonzero(result).tolist() == [[8, 4]]
    with pytest.raises(TypeError):
        affine_transform_image_2d(image, M, interpolation="nearest", yx_matrices=True)


@pytest.mark.parametrize("device", DEVICES)
def test_affine_transform_image_3d_matrices_are_zyx(device):
    """A shear and a shift whose zyx and xyz readings differ."""
    image = torch.zeros((16, 16, 16), device=device)
    image[10, 3, 4] = 1  # (z, y, x)
    M = torch.eye(4, device=device)
    M[0, 2] = 0.5  # z is read from z + x / 2
    M[1, 3] = 1.0  # and y from y + 1
    result = affine_transform_image_3d(image, M, interpolation="nearest")
    # output (8, 2, 4) reads input (8 + 4 / 2, 2 + 1, 4) = (10, 3, 4)
    assert torch.nonzero(result).tolist() == [[8, 2, 4]]
    with pytest.raises(TypeError):
        affine_transform_image_3d(image, M, interpolation="nearest", zyx_matrices=True)
