import itertools

import pytest
import torch

from torch_grid_utils import (
    patch_grid,
    patch_grid_centers,
    patch_grid_lazy,
)


def _image_slices(center, patch_shape):
    """Slices of the image that the patch around `center` covers."""
    starts = [int(c) - p // 2 for c, p in zip(center, patch_shape, strict=True)]
    return tuple(slice(i, i + p) for i, p in zip(starts, patch_shape, strict=True))


@pytest.mark.parametrize(
    ("image_shape", "patch_shape", "patch_step", "distribute_patches", "centers"),
    [
        ((10, 13), (3, 4), (2, 3), False, [[1, 3, 5, 7], [2, 5, 8]]),
        # the last center moves to the end, the others by a share of that
        ((10, 13), (3, 4), (2, 3), True, [[1, 3, 6, 8], [2, 6, 10]]),
        ((8, 11, 9), (2, 3, 5), (3, 3, 2), False, [[1, 4], [1, 4, 7], [2, 4, 6]]),
        ((8, 11, 9), (2, 3, 5), (3, 3, 2), True, [[1, 6], [1, 5, 9], [2, 4, 6]]),
    ],
)
def test_patch_grid(image_shape, patch_shape, patch_step, distribute_patches, centers):
    """Each patch is the part of the image around its center, per batch image."""
    images = torch.randn(2, *image_shape)
    patches, patch_centers = patch_grid(
        images=images,
        patch_shape=patch_shape,
        patch_step=patch_step,
        distribute_patches=distribute_patches,
    )
    axes = [torch.tensor(c) for c in centers]
    expected = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    assert torch.equal(patch_centers, expected)

    grid_shape = patch_centers.shape[:-1]
    assert patches.shape == (2, *grid_shape, *patch_shape)
    for position in itertools.product(*map(range, grid_shape)):
        window = _image_slices(patch_centers[position], patch_shape)
        assert torch.equal(patches[(slice(None), *position)], images[(..., *window)])


@pytest.mark.parametrize("batch_shape", [(), (2,)])
@pytest.mark.parametrize("ndim", [2, 3])
def test_patch_grid_lazy_matches_patch_grid(ndim, batch_shape):
    """Indexing the lazy grid gives the same patches as indexing the full one."""
    kwargs = {
        "images": torch.randn(*batch_shape, *(12, 13, 14)[:ndim]),
        "patch_shape": (2, 3, 4)[:ndim],
        "patch_step": (2, 3, 2)[:ndim],
    }
    patches, centers = patch_grid(**kwargs)
    lazy_patches, lazy_centers = patch_grid_lazy(**kwargs)
    assert torch.equal(lazy_centers, centers)
    assert lazy_patches.shape == patches.shape

    grid_shape = centers.shape[:-1]
    indices = torch.tensor([2, 0, 1, 2])
    keys = [
        slice(None),
        slice(0, 3, 2),
        torch.tensor([0, 3, 2]),  # the same numbers as the slice before it
        indices,
        [2, 0],
        ...,
        (1, 2),
        (-1, slice(1, 3)),
        (slice(0, 2), slice(0, 2)),
        (slice(1, 3), -1),
        (slice(None), indices),
        (indices, indices.flip(0)),
        (indices[:, None], indices[:2]),
        torch.rand(grid_shape) > 0.5,
        (slice(1, 3),) * ndim,
        (indices,) * ndim,
        (0,) * ndim,
    ]
    batch = (slice(None),) * len(batch_shape)
    for key in keys:
        grid_key = key if isinstance(key, tuple) else (key,)
        expected = patches[(*batch, *grid_key)]
        torch.testing.assert_close(lazy_patches[key], expected, rtol=0, atol=0)

    # a lone integer keeps its axis
    for i in (0, 1, -1):
        expected = patches[(*batch, [i])]
        torch.testing.assert_close(lazy_patches[i], expected, rtol=0, atol=0)
    with pytest.raises(IndexError):
        lazy_patches[grid_shape[0]]


@pytest.mark.parametrize("ndim", [2, 3])
def test_patch_grid_lazy_leading_keys_index_the_batch(ndim):
    images = torch.randn(3, *(12, 13, 14)[:ndim])
    kwargs = {"patch_shape": (2, 3, 4)[:ndim], "patch_step": (2, 3, 2)[:ndim]}
    patches, _ = patch_grid(images, **kwargs)
    lazy_patches, _ = patch_grid_lazy(images, **kwargs)
    for batch_key in (1, slice(1, 3)):
        key = (batch_key, *(slice(1, 3), 0, slice(0, 2))[:ndim])
        assert torch.equal(lazy_patches[key], patches[key])


def test_patch_grid_lazy_random_subset():
    """Test lazy patch grid random subset extraction."""
    image = torch.randn(10, 10)
    patch_shape = (3, 3)
    patch_step = (2, 2)

    lazy_patches, _ = patch_grid_lazy(
        images=image,
        patch_shape=patch_shape,
        patch_step=patch_step,
        distribute_patches=False,
    )

    # Get random subset
    patches, subset_centers = lazy_patches.random_subset(n_patches=5)

    assert patches.shape == (5, *patch_shape)
    for patch, center in zip(patches, subset_centers, strict=True):
        assert torch.equal(patch, image[_image_slices(center, patch_shape)])


def test_patch_grid_lazy_cache():
    """Test lazy patch grid caching."""
    image = torch.randn(10, 10)
    patch_shape = (3, 3)
    patch_step = (2, 2)

    lazy_patches, _ = patch_grid_lazy(
        images=image,
        patch_shape=patch_shape,
        patch_step=patch_step,
        distribute_patches=False,
    )

    # Access same patches twice - should use cache
    subset1 = lazy_patches[0:2, 0:2]
    subset2 = lazy_patches[0:2, 0:2]

    assert torch.allclose(subset1, subset2)

    # Clear cache
    lazy_patches.clear_cache()
    assert len(lazy_patches._cache) == 0


def test_patch_grid_error_mismatched_dims():
    """Test that mismatched dimensions raise an error."""
    image = torch.randn(10, 10)

    with pytest.raises(
        ValueError, match="patch shape and step must have the same number"
    ):
        patch_grid(
            images=image,
            patch_shape=(3, 3),
            patch_step=(2,),  # Mismatched dimensions
            distribute_patches=False,
        )


def test_patch_grid_centers_error_mismatched_dims():
    """Test that mismatched dimensions raise an error in patch_grid_centers."""
    with pytest.raises(ValueError, match="image shape, patch length and patch step"):
        patch_grid_centers(
            image_shape=(10, 10),
            patch_shape=(3, 3, 3),  # Mismatched dimensions
            patch_step=(2, 2),
            distribute_patches=False,
        )


def test_patch_grid_centers_error_unsupported_dim():
    """Test that unsupported dimensions raise an error."""
    with pytest.raises(NotImplementedError, match="only 2D and 3D"):
        patch_grid_centers(
            image_shape=(10, 10, 10, 10),  # 4D not supported
            patch_shape=(3, 3, 3, 3),
            patch_step=(2, 2, 2, 2),
            distribute_patches=False,
        )
