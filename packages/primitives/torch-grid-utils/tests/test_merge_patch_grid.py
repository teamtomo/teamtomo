import pytest
import torch

from torch_grid_utils import merge_patch_grid, patch_grid


@pytest.mark.parametrize("taper_margin", [0, 1, 2])
def test_merge_patch_grid_2d_roundtrip(taper_margin):
    """Merging the patches of an image gives back the image."""
    image = torch.rand((12, 15))
    patches, _ = patch_grid(image, patch_shape=(5, 5), patch_step=(2, 3))
    merged = merge_patch_grid(
        patches, image_shape=(12, 15), patch_step=(2, 3), taper_margin=taper_margin
    )
    assert merged.shape == image.shape
    assert torch.allclose(merged, image, atol=1e-6)


@pytest.mark.parametrize("taper_margin", [0, (1, 2, 2)])
def test_merge_patch_grid_3d_roundtrip(taper_margin):
    """Merging the patches of a volume gives back the volume."""
    volume = torch.rand((9, 12, 15))
    patches, _ = patch_grid(volume, patch_shape=(5, 5, 5), patch_step=(2, 3, 3))
    merged = merge_patch_grid(
        patches,
        image_shape=(9, 12, 15),
        patch_step=(2, 3, 3),
        taper_margin=taper_margin,
    )
    assert merged.shape == volume.shape
    assert torch.allclose(merged, volume, atol=1e-6)


def test_merge_patch_grid_batched():
    """Leading batch dimensions are preserved."""
    images = torch.rand((2, 3, 12, 15))
    patches, _ = patch_grid(images, patch_shape=(5, 5), patch_step=(2, 3))
    merged = merge_patch_grid(
        patches, image_shape=(12, 15), patch_step=(2, 3), taper_margin=1
    )
    assert merged.shape == images.shape
    assert torch.allclose(merged, images, atol=1e-6)


def test_merge_patch_grid_uncovered_pixels_are_zero():
    """Even-length patches from `patch_grid` don't reach the last pixel."""
    image = torch.rand((10, 10)) + 1
    patches, _ = patch_grid(image, patch_shape=(4, 4), patch_step=(2, 2))
    merged = merge_patch_grid(patches, image_shape=(10, 10), patch_step=(2, 2))
    assert torch.all(merged[-1, :] == 0)
    assert torch.all(merged[:, -1] == 0)
    assert torch.allclose(merged[:-1, :-1], image[:-1, :-1])


def test_merge_patch_grid_taper_blends_overlap():
    """With a taper over the overlap, values cross over smoothly between patches."""
    # two patches covering pixels 0-7 and 6-13, overlapping at 6 and 7
    patches, _ = patch_grid(torch.zeros((1, 15)), patch_shape=(1, 8), patch_step=(1, 6))
    assert patches.shape == (1, 2, 1, 8)
    patches[..., 0, :, :] = 0
    patches[..., 1, :, :] = 1
    merged = merge_patch_grid(
        patches, image_shape=(1, 15), patch_step=(1, 6), taper_margin=(0, 2)
    )
    overlap = merged[0, 6:8]
    assert torch.all(merged[0, :6] == 0)
    assert torch.all(merged[0, 8:14] == 1)
    assert torch.all((overlap > 0) & (overlap < 1))
    assert overlap[0] < overlap[1]


def test_merge_patch_grid_mismatched_grid():
    patches, _ = patch_grid(torch.rand((12, 15)), patch_shape=(5, 5), patch_step=(2, 3))
    with pytest.raises(ValueError):
        merge_patch_grid(patches, image_shape=(20, 15), patch_step=(2, 3))


def test_merge_patch_grid_taper_margin_too_large():
    patches, _ = patch_grid(torch.rand((12, 15)), patch_shape=(5, 5), patch_step=(2, 3))
    with pytest.raises(ValueError):
        merge_patch_grid(
            patches, image_shape=(12, 15), patch_step=(2, 3), taper_margin=3
        )
