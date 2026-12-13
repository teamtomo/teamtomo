"""Tests for the fiducial segmentation network."""

import pytest
import torch

from torch_segment_micrograph import predict_mask, predict_probabilities
from torch_segment_micrograph._fiducial import (
    _predict_tiled,
    _resize_bicubic,
    load_model,
)
from torch_segment_micrograph._unet import ResidualUNet18


def test_model_returns_two_class_logits():
    out = ResidualUNet18()(torch.rand(2, 1, 128, 128))
    assert out.shape == (2, 2, 128, 128)


@pytest.mark.parametrize("lightning_style", [True, False])
def test_load_model(tmp_path, lightning_style):
    state_dict = ResidualUNet18().state_dict()
    checkpoint = (
        {"state_dict": state_dict, "hyper_parameters": {"batch_size": 1}}
        if lightning_style
        else state_dict
    )
    torch.save(checkpoint, tmp_path / "model.ckpt")
    model = load_model(tmp_path / "model.ckpt")
    assert not model.training
    for key, value in model.state_dict().items():
        assert torch.equal(value, state_dict[key])


def test_tiled_prediction():
    """Images larger than a tile give per-pixel probabilities."""
    image = torch.rand(600, 520)
    out = _predict_tiled(image, ResidualUNet18().eval())
    assert out.shape == image.shape
    assert out.min() >= 0
    assert out.max() <= 1


@pytest.mark.parametrize("size", [(300, 200), (40, 70)])
def test_resize_bicubic_matches_torchvision(size):
    """The network was trained and first released with torchvision's resize."""
    tvf = pytest.importorskip("torchvision.transforms.functional")
    image = torch.rand(128, 96)
    expected = tvf.resize(
        image[None], size=list(size), interpolation=tvf.InterpolationMode.BICUBIC
    )[0]
    assert torch.equal(_resize_bicubic(image, size), expected)


def test_probabilities_with_checkpoint(tmp_path):
    """The whole pipeline, with random weights so nothing is downloaded."""
    torch.save(ResidualUNet18().state_dict(), tmp_path / "weights.pt")
    image = torch.rand(1, 2, 200, 300)
    out = predict_probabilities(
        image,
        8.0,
        "fiducial",
        device="cpu",
        model_checkpoint_file=tmp_path / "weights.pt",
    )
    assert out.shape == image.shape
    assert out.dtype == torch.float32
    assert out.min() >= 0
    assert out.max() <= 1


@pytest.mark.slow
def test_segments_synthetic_fiducials():
    """The pretrained network finds dark discs in noise."""
    generator = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(torch.arange(900), torch.arange(1100), indexing="ij")
    beads = torch.zeros(900, 1100, dtype=torch.bool)
    for cy, cx in [(200, 300), (500, 800), (700, 150)]:
        beads |= (y - cy) ** 2 + (x - cx) ** 2 < 15**2
    image = torch.randn(900, 1100, generator=generator) - 6 * beads
    mask = predict_mask(image, 4.0, "fiducial", device="cpu")
    assert mask[beads].all()  # every disc is fully covered
    assert mask.sum() < 4 * beads.sum()  # masks are somewhat larger than the discs


@pytest.mark.parametrize("shape", [(64, 64), (120, 179), (179, 600)])
def test_tiled_prediction_of_images_smaller_than_a_tile(shape):
    """Tiler gives no tiles for sides <= its overlap (179 px); these are padded.

    Without padding the output is all zeros. A network with all-zero logits
    predicts exactly 0.5 everywhere, which keeps the check deterministic.
    """
    network = torch.nn.Conv2d(1, 2, kernel_size=1)
    torch.nn.init.zeros_(network.weight)
    torch.nn.init.zeros_(network.bias)
    out = _predict_tiled(torch.rand(shape), network)
    assert out.shape == shape
    assert torch.all(out == 0.5)


@pytest.mark.slow
def test_small_image_matches_crop_of_large_image():
    """A small image gives the same mask as the matching crop of a large one."""
    generator = torch.Generator().manual_seed(1)
    h, w = 1000, 1200
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    beads = torch.zeros(h, w, dtype=torch.bool)
    for cy, cx in torch.randint(20, 980, (60, 2), generator=generator).tolist():
        beads |= (y - cy) ** 2 + (x - cx) ** 2 < 7**2
    image = torch.randn(h, w, generator=generator) - 6 * beads
    # 8 Å/px is the network's pixel spacing, so the crops are not rescaled
    large = predict_mask(image, 8.0, "fiducial", device="cpu")
    n_compared = 0
    for size in (64, 120, 179):
        for cy, cx in [(100, 100), (400, 500), (600, 300)]:
            crop = (slice(cy, cy + size), slice(cx, cx + size))
            small = predict_mask(image[crop], 8.0, "fiducial", device="cpu")
            assert (small ^ large[crop]).float().mean() < 0.01
            n_compared += int(large[crop].any())
    assert n_compared >= 5  # most crops contain fiducials
