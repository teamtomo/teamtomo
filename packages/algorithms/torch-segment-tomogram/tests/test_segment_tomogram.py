import re

import pytest
import torch

import torch_segment_tomogram as tst
from torch_segment_tomogram import _fetch, _predict
from torch_segment_tomogram._registry import (
    HF_REVISION,
    MEMBRANE_COMPLEX_HF_REVISION,
    MODELS,
    get_model_spec,
)

MEMBRANE_COMPLEXES = {
    "flagellar_motor",
    "type_iv_pilus_machine",
    "type_iv_secretion_system",
}


def test_list_features():
    features = tst.list_features()
    assert len(features) == 28
    for name, info in features.items():
        assert info.name == name
        assert info.default_threshold == 0.5
        assert info.pixel_spacing in (10.0, 20.0, 30.0, 50.0)
        if name in MEMBRANE_COMPLEXES:
            assert info.model == f"{name} centre-2.5d (ezm-2d-centre)"
            assert "Owens" in info.citation and "easymode" in info.citation
            assert info.url.startswith("https://huggingface.co/")
            assert info.pixel_spacing == 10.0
        else:
            network = "void" if name == "sample" else name
            assert info.model.removeprefix("1 - ").startswith(f"easymode {network} ")
            assert "10.64898/2026.05.19.726344" in info.citation
            assert info.url.startswith("https://mgflast.github.io/easymode/models/")


def test_curated_networks():
    features = tst.list_features()
    assert "sv3-3d" in features["ribosome"].model
    assert "sv2-3d" in features["membrane"].model
    assert "sv2-2.5d" in features["nucleus"].model
    assert features["nucleus"].pixel_spacing == 50.0
    assert {feature for feature, _ in MODELS} == set(features) - {"sample"}


def test_registry_entries():
    assert len(MODELS) == 28
    pipelines = {
        "ezm-3d": "slab",
        "ezm-2d": "2.5d",
        "unet-groupnorm": "tiled-3d",
        "ezm-2d-centre": "centre",
    }
    for spec in MODELS.values():
        assert re.fullmatch(r"[0-9a-f]{64}", spec.sha256)
        assert spec.url.endswith(spec.filename)
        assert spec.pipeline == pipelines[spec.architecture]
        if spec.feature in MEMBRANE_COMPLEXES:
            assert MEMBRANE_COMPLEX_HF_REVISION in spec.url
            assert "mgflast" not in spec.url
            continue
        assert HF_REVISION in spec.url
        assert "10.64898/2026.05.19.726344" in spec.citation
        assert ("Ais" in spec.citation) == spec.variant.startswith("sv2")


def test_membrane_complex_weights_come_from_their_own_repository():
    for feature in MEMBRANE_COMPLEXES:
        spec = get_model_spec(feature, "centre-2.5d")
        assert _fetch._POOCH.get_url(spec.filename) == spec.url
    ribosome = get_model_spec("ribosome", "sv3-3d")
    assert _fetch._POOCH.get_url(ribosome.filename) == ribosome.url


def test_get_model_spec_unknown():
    with pytest.raises(ValueError, match="no easymode network"):
        get_model_spec("actin", "sv3-3d")


def test_list_features_returns_a_copy():
    tst.list_features().clear()
    assert len(tst.list_features()) == 28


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
    options["z_spacing"] = 10.0  # the default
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


def test_z_is_resampled_to_10_angstrom_by_default(fake_network):
    x = torch.zeros(4, 4, 4)
    tst.predict_probabilities(x, 20.0, "void")
    tst.predict_mask(x, 20.0, "void")
    tst.predict_probabilities(x, 20.0, "void", z_spacing=None)
    tst.predict_mask(x, 20.0, "void", z_spacing=None)
    assert [c[3]["z_spacing"] for c in fake_network] == [10.0, 10.0, None, None]


@pytest.mark.parametrize("z_spacing", [0.0, -10.0, float("nan")])
def test_z_spacing_must_be_positive(z_spacing):
    with pytest.raises(ValueError, match="z_spacing must be positive"):
        tst.predict_mask(torch.zeros(4, 4, 4), 20.0, "void", z_spacing=z_spacing)


def test_sample_is_not_void(fake_network):
    x = torch.zeros(2, 4, 5)
    void = tst.predict_probabilities(x, 30.0, "void")
    sample = tst.predict_probabilities(x, 30.0, "sample")
    torch.testing.assert_close(sample, 1 - void)
    torch.testing.assert_close(tst.predict_mask(x, 30.0, "sample"), sample > 0.5)
    assert [c[:2] for c in fake_network] == [("void", "sv2-2.5d")] * 3
    info = tst.list_features()["sample"]
    assert info.model == "1 - " + tst.list_features()["void"].model
