"""The deprecated wrappers warn and forward to torch-segment-micrograph."""

import importlib

import pytest
import torch
import torch_segment_micrograph
import torch_segment_micrograph._features as features_module

from torch_segment_fiducials_2d import (
    predict_fiducial_mask,
    predict_fiducial_probabilities,
)


@pytest.fixture
def fake_network(monkeypatch):
    """Replace the network with a function returning the input image."""
    calls = []

    def fake(image, pixel_spacing, device, model_checkpoint_file):
        calls.append((pixel_spacing, device, model_checkpoint_file))
        return image

    monkeypatch.setitem(features_module._PREDICT, "fiducial", fake)
    return calls


def test_probabilities_warns_and_forwards(fake_network):
    image = torch.rand(2, 16, 16)
    with pytest.warns(DeprecationWarning, match="torch-segment-micrograph") as record:
        # numpy input worked before the deprecation, so it still has to
        out = predict_fiducial_probabilities(
            image.numpy(), pixel_spacing=4.0, model_checkpoint_file="weights.ckpt"
        )
    assert record[0].filename == __file__
    assert torch.equal(out, image)
    assert fake_network == [(4.0, None, "weights.ckpt")]


def test_mask_warns_and_forwards(fake_network):
    image = torch.tensor([[0.2, 0.5, 0.7]])
    with pytest.warns(DeprecationWarning, match="torch-segment-micrograph") as record:
        mask = predict_fiducial_mask(image, 8.0, 0.4)
    assert record[0].filename == __file__
    assert mask.tolist() == [[False, True, True]]


def test_model_module_warns():
    with pytest.warns(DeprecationWarning, match="torch-segment-micrograph"):
        model = importlib.import_module("torch_segment_fiducials_2d.model")
    assert model.ResidualUNet18 is torch_segment_micrograph._unet.ResidualUNet18


@pytest.mark.slow
def test_matches_torch_segment_micrograph():
    image = torch.rand(600, 500, generator=torch.Generator().manual_seed(0))
    with pytest.warns(DeprecationWarning):
        old = predict_fiducial_probabilities(image, pixel_spacing=6.0)
    new = torch_segment_micrograph.predict_probabilities(image, 6.0, "fiducial")
    assert torch.equal(old, new)
