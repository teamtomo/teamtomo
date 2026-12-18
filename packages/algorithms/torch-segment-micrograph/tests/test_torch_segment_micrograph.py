"""Tests for torch_segment_micrograph."""

import dataclasses

import pytest
import torch

import torch_segment_micrograph._features as features_module
from torch_segment_micrograph import (
    FeatureInfo,
    list_features,
    predict_mask,
    predict_probabilities,
)


def test_list_features():
    features = list_features()
    assert list(features) == ["fiducial"]
    info = features["fiducial"]
    assert isinstance(info, FeatureInfo)
    assert info.name == "fiducial"
    assert info.pixel_spacing == 8.0
    assert info.default_threshold == 0.5
    with pytest.raises(dataclasses.FrozenInstanceError):
        info.name = "x"  # type: ignore[misc]


def test_every_feature_has_a_predict_callable():
    assert set(features_module._PREDICT) == set(features_module.FEATURES)
    for name, info in features_module.FEATURES.items():
        assert info.name == name


@pytest.mark.parametrize("fn", [predict_probabilities, predict_mask])
def test_unknown_feature_raises(fn):
    with pytest.raises(ValueError, match=r"Unknown feature 'ribosome'.*fiducial"):
        fn(torch.zeros(8, 8), 8.0, "ribosome")


@pytest.fixture
def fake_fiducial(monkeypatch):
    """Replace the fiducial network with a function returning the input image."""
    calls = []

    def fake(image, pixel_spacing, device, **kwargs):
        calls.append((image, pixel_spacing, device, kwargs))
        return image.double()  # wrong dtype on purpose: front-end returns float32

    monkeypatch.setitem(features_module._PREDICT, "fiducial", fake)
    return calls


def test_predict_probabilities_dispatch(fake_fiducial):
    image = torch.rand(2, 16, 16)
    out = predict_probabilities(image, 4.0, "fiducial", device="cpu", extra=1)
    assert out.dtype == torch.float32
    assert out.device == image.device
    assert torch.equal(out, image)
    [(called_image, spacing, device, kwargs)] = fake_fiducial
    assert called_image is image
    assert spacing == 4.0
    assert device == "cpu"
    assert kwargs == {"extra": 1}


def test_predict_mask_thresholds(fake_fiducial):
    image = torch.tensor([[0.2, 0.5, 0.7]])
    assert predict_mask(image, 8.0, "fiducial").tolist() == [[False, False, True]]
    mask = predict_mask(image, 8.0, "fiducial", threshold=0.1)
    assert mask.dtype == torch.bool
    assert mask.tolist() == [[True, True, True]]
