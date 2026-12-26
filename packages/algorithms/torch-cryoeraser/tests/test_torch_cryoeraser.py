import numpy as np
import pytest
import torch

from torch_cryoeraser.erase import erase_region_2d

HEIGHT, WIDTH = 128, 160


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(0)  # the fill noise and the fitted pixels use np.random


def _background(low, high):
    """A ramp along both axes, so that the local mean is not the global mean."""
    y = torch.linspace(0, 1, HEIGHT)[:, None]
    x = torch.linspace(0, 1, WIDTH)
    return low + (high - low) * (y + x) / 2


def _noisy(background, std, seed):
    generator = torch.Generator().manual_seed(seed)
    return background + std * torch.randn(background.shape, generator=generator)


def _mask(rows, cols):
    mask = torch.zeros((HEIGHT, WIDTH))
    mask[rows, cols] = 1
    return mask


def _check_erased(erased, image, mask, background, std):
    """Only masked pixels change, to noise around the local background."""
    mask = mask.bool()
    assert torch.equal(erased[~mask], image[~mask])
    residual = (erased - background)[mask]
    assert residual.mean().abs() < 0.15 * std
    assert residual.std() == pytest.approx(std, rel=0.1)


def test_erase_2d():
    background = _background(low=8.0, high=12.0)
    image = _noisy(background, std=1.0, seed=0)
    mask = _mask(slice(8, 48), slice(10, 60))
    image[mask.bool()] = 100.0  # a bright feature to erase
    erased = erase_region_2d(image=image, mask=mask)
    _check_erased(erased, image, mask, background, std=1.0)


def test_erase_batched_2d():
    """Each image is filled from its own mask, background and noise level."""
    backgrounds = torch.stack([_background(8.0, 12.0), _background(-1.0, -9.0)])
    stds = [1.0, 3.0]
    images = torch.stack(
        [_noisy(b, std, seed) for seed, (b, std) in enumerate(zip(backgrounds, stds))]
    )
    masks = torch.stack(
        [_mask(slice(8, 48), slice(10, 60)), _mask(slice(80, 120), slice(90, 150))]
    )
    images[masks.bool()] = 100.0
    erased = erase_region_2d(image=images, mask=masks)
    assert erased.shape == images.shape
    for case in zip(erased, images, masks, backgrounds, stds, strict=True):
        _check_erased(*case)
