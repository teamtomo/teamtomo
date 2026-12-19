import re

import pytest
import torch

import torch_segment_tomogram as tst
from torch_segment_tomogram import _predict
from torch_segment_tomogram._registry import HF_REVISION, MODELS, get_model_spec


def test_list_features():
    features = tst.list_features()
    assert len(features) == 25
    for name, info in features.items():
        assert info.name == name
        network = "void" if name == "sample" else name
        assert info.model.removeprefix("1 - ").startswith(f"easymode {network} ")
        assert "10.64898/2026.05.19.726344" in info.citation
        assert info.url.startswith("https://mgflast.github.io/easymode/models/")
        assert info.default_threshold == 0.5
        assert info.pixel_spacing in (10.0, 20.0, 30.0, 50.0)


def test_curated_networks():
    features = tst.list_features()
    assert "sv3-3d" in features["ribosome"].model
    assert "sv2-3d" in features["membrane"].model
    assert "sv2-2.5d" in features["nucleus"].model
    assert features["nucleus"].pixel_spacing == 50.0
    assert {feature for feature, _ in MODELS} == set(features) - {"sample"}


def test_registry_entries():
    assert len(MODELS) == 25
    pipelines = {"ezm-3d": "slab", "ezm-2d": "2.5d", "unet-groupnorm": "tiled-3d"}
    for spec in MODELS.values():
        assert re.fullmatch(r"[0-9a-f]{64}", spec.sha256)
        assert HF_REVISION in spec.url and spec.url.endswith(spec.filename)
        assert "10.64898/2026.05.19.726344" in spec.citation
        assert ("Ais" in spec.citation) == spec.variant.startswith("sv2")
        assert spec.pipeline == pipelines[spec.architecture]


def test_get_model_spec_unknown():
    with pytest.raises(ValueError, match="no easymode network"):
        get_model_spec("actin", "sv3-3d")


def test_list_features_returns_a_copy():
    tst.list_features().clear()
    assert len(tst.list_features()) == 25


def test_unknown_feature():
    with pytest.raises(ValueError, match="valid features: actin"):
        tst.predict_probabilities(torch.zeros(4, 8, 8), 10.0, "banana")


def test_requires_3d_input():
    with pytest.raises(ValueError, match=r"\(d, h, w\)"):
        tst.predict_probabilities(torch.zeros(8, 8), 10.0, "ribosome")


@pytest.fixture
def fake_network(monkeypatch):
    calls = []

    def fake(spec, tomogram, pixel_spacing, **kwargs):
        calls.append((spec.feature, spec.variant, pixel_spacing, kwargs))
        return torch.linspace(0, 1, tomogram.numel()).reshape(tomogram.shape)

    monkeypatch.setattr(_predict, "run_network", fake)
    return calls


def test_predict_runs_curated_network(fake_network):
    options = {
        "device": "cpu",
        "tta": 4,
        "tile_size": 64,
        "tile_overlap": 8,
        "batch_size": 3,
    }
    x = torch.zeros(2, 4, 4)
    assert tst.predict_probabilities(x, 13.5, "membrane", **options).shape == x.shape
    tst.predict_mask(x, 13.5, "membrane", **options)
    assert fake_network == [("membrane", "sv2-3d", 13.5, options)] * 2


def test_predict_mask_threshold(fake_network):
    x = torch.zeros(2, 4, 5)
    p = tst.predict_probabilities(x, 10.0, "ribosome")
    mask = tst.predict_mask(x, 10.0, "ribosome")
    assert mask.dtype == torch.bool
    torch.testing.assert_close(mask, p > 0.5)
    torch.testing.assert_close(
        tst.predict_mask(x, 10.0, "ribosome", threshold=0.9), p > 0.9
    )


def test_sample_is_not_void(fake_network):
    x = torch.zeros(2, 4, 5)
    void = tst.predict_probabilities(x, 30.0, "void")
    sample = tst.predict_probabilities(x, 30.0, "sample")
    torch.testing.assert_close(sample, 1 - void)
    torch.testing.assert_close(tst.predict_mask(x, 30.0, "sample"), sample > 0.5)
    assert [c[:2] for c in fake_network] == [("void", "sv2-2.5d")] * 3
    info = tst.list_features()["sample"]
    assert info.model == "1 - " + tst.list_features()["void"].model


def test_sample_resamples_z_to_the_network_spacing(monkeypatch):
    shapes = []

    def fake(spec, tomogram, pixel_spacing, **kwargs):
        shapes.append(tuple(tomogram.shape))
        return torch.full(tomogram.shape, 0.25)

    monkeypatch.setattr(_predict, "run_network", fake)
    x = torch.zeros(40, 4, 5)
    sample = tst.predict_probabilities(x, 15.0, "sample")  # void runs at 30 Å/px
    assert shapes == [(20, 4, 5)]
    assert sample.shape == x.shape
    torch.testing.assert_close(sample, torch.full(x.shape, 0.75))
    tst.predict_probabilities(x, 15.0, "void")  # easymode's own features: XY only
    assert shapes[-1] == (40, 4, 5)
