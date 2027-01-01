import pytest
import torch

from torch_noise2noise._sampling import (
    _as_image_list,
    _joint_mean_std,
    _sample_patch_pairs,
    _split_regions,
)


def _coordinate_image(shape):
    """Image whose value encodes the position of each pixel."""
    return torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)


def test_as_image_list_flattens_leading_dims():
    images = _as_image_list([torch.rand((2, 3, 8, 8)), torch.rand((8, 10))], ndim=2)
    assert len(images) == 7
    assert images[-1].shape == (8, 10)


def test_as_image_list_rejects_too_few_dims():
    with pytest.raises(ValueError):
        _as_image_list(torch.rand(8), ndim=2)


def test_joint_mean_std_matches_concatenation():
    images = [torch.rand((8, 8)) * 3, torch.rand((4, 6)) + 2]
    mean, std = _joint_mean_std(images)
    everything = torch.cat([image.flatten() for image in images])
    assert mean == pytest.approx(float(everything.mean()), rel=1e-5)
    assert std == pytest.approx(float(everything.std(correction=0)), rel=1e-5)


def test_split_regions_hold_out_end_of_last_axis():
    training, validation = _split_regions(
        [(32, 40), (32, 100)], patch_sidelength=8, validation_fraction=0.2
    )
    assert [(r.start, r.stop) for r in training] == [(0, 32), (0, 80)]
    assert [(r.start, r.stop) for r in validation] == [(32, 40), (80, 100)]


def test_split_regions_without_validation():
    training, validation = _split_regions(
        [(16, 16)], patch_sidelength=8, validation_fraction=0
    )
    assert [(r.start, r.stop) for r in training] == [(0, 16)]
    assert validation == []


@pytest.mark.parametrize(
    ("shape", "validation_fraction"), [((4, 16), 0.0), ((16, 16), 0.25)]
)
def test_split_regions_rejects_regions_smaller_than_patch(shape, validation_fraction):
    with pytest.raises(ValueError):
        _split_regions(
            [shape], patch_sidelength=8, validation_fraction=validation_fraction
        )


@pytest.mark.parametrize("shape", [(24, 40), (12, 16, 40)])
def test_sampled_pairs_share_position_and_augmentation(shape):
    a = _coordinate_image(shape)
    b = a + 1e6
    regions, _ = _split_regions([shape], patch_sidelength=8, validation_fraction=0)
    inputs, targets, _, _ = _sample_patch_pairs(
        [a],
        [b],
        regions,
        patch_sidelength=8,
        n_patches=32,
        generator=torch.Generator().manual_seed(0),
        augment=True,
    )
    assert inputs.shape == (32, 1) + (8,) * len(shape)
    assert torch.equal((targets - inputs).abs(), torch.full_like(inputs, 1e6))
    swapped = (targets < inputs).flatten(1).all(dim=1)
    assert swapped.any() and not swapped.all()


def test_volumes_are_only_flipped_in_ways_which_keep_the_missing_wedge_in_place():
    volume = _coordinate_image((8, 8, 8))
    regions, _ = _split_regions([volume.shape], 8, validation_fraction=0)
    patches, _, _, _ = _sample_patch_pairs(
        [volume],
        [volume],
        regions,
        patch_sidelength=8,
        n_patches=32,
        generator=torch.Generator().manual_seed(0),
        augment=True,
    )
    allowed = [volume.flip(dims) for dims in ((), (1,), (0, 2), (0, 1, 2))]
    assert torch.equal(
        torch.unique(patches[:, 0], dim=0), torch.unique(torch.stack(allowed), dim=0)
    )


@pytest.mark.parametrize("ndim", [2, 3])
def test_sampled_pairs_say_how_they_are_oriented(ndim):
    """What was at `r` from the centre of a patch is now at `orientation @ r`."""
    n = 5
    image = _coordinate_image((n,) * ndim)
    regions, _ = _split_regions([image.shape], n, validation_fraction=0)
    pairs = _sample_patch_pairs(
        [image],
        [image],
        regions,
        patch_sidelength=n,
        n_patches=64,
        generator=torch.Generator().manual_seed(0),
        augment=True,
    )
    assert len(torch.unique(pairs.orientations, dim=0)) == (8 if ndim == 2 else 4)
    positions = torch.cartesian_prod(*[torch.arange(n) - n // 2] * ndim)
    for patch, orientation in zip(pairs.inputs[:, 0], pairs.orientations, strict=True):
        moved = (positions.float() @ orientation.T).long() + n // 2
        assert torch.equal(patch[tuple(moved.T)], image.flatten())


def test_sampled_patches_stay_in_region():
    a = _coordinate_image((16, 40)) % 40  # value is the column index
    _, validation = _split_regions(
        [(16, 40)], patch_sidelength=8, validation_fraction=0.25
    )
    inputs, _, _, orientations = _sample_patch_pairs(
        [a],
        [a],
        validation,
        patch_sidelength=8,
        n_patches=16,
        generator=torch.Generator().manual_seed(0),
        augment=False,
    )
    assert inputs.min() >= 30
    assert torch.equal(orientations, torch.eye(2).expand(16, 2, 2))


def test_sampled_pairs_say_which_image_they_come_from():
    images = [torch.full((16, 16 + 8 * i), float(i)) for i in range(3)]
    regions, _ = _split_regions(
        [tuple(image.shape) for image in images], 8, validation_fraction=0
    )
    inputs, _, image_indices, _ = _sample_patch_pairs(
        images,
        images,
        regions,
        patch_sidelength=8,
        n_patches=32,
        generator=torch.Generator().manual_seed(0),
        augment=True,
    )
    assert set(image_indices.tolist()) == {0, 1, 2}
    assert torch.equal(inputs[:, 0, 0, 0], image_indices.float())


def test_sampling_is_deterministic_given_seed():
    a, b = torch.rand((32, 32)), torch.rand((32, 32))
    regions, _ = _split_regions([(32, 32)], patch_sidelength=8, validation_fraction=0)

    def sample():
        return _sample_patch_pairs(
            [a],
            [b],
            regions,
            patch_sidelength=8,
            n_patches=4,
            generator=torch.Generator().manual_seed(3),
            augment=True,
        )

    assert all(torch.equal(x, y) for x, y in zip(sample(), sample(), strict=True))
