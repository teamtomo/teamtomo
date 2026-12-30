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
    assert len(features) == 27
    for name, info in features.items():
        assert info.name == name
        assert info.default_threshold == 0.5
        assert info.pixel_spacing in (10.0, 20.0, 30.0, 50.0)
        if name in MEMBRANE_COMPLEXES:
            assert info.model == f"{name} centre-2.5d (ezm-2d-centre)"
            assert "Owens" in info.citation and "easymode" not in info.citation
            assert info.url.startswith("https://huggingface.co/")
            assert info.pixel_spacing == 10.0
        else:
            assert info.model.startswith(f"easymode {name} ")
            assert "10.64898/2026.05.19.726344" in info.citation
            assert info.url.startswith("https://mgflast.github.io/easymode/models/")


def test_curated_networks():
    features = tst.list_features()
    assert "sv3-3d" in features["ribosome"].model
    assert "sv2-3d" in features["membrane"].model
    assert "sv2-2.5d" in features["nucleus"].model
    assert features["nucleus"].pixel_spacing == 50.0
    assert {feature for feature, _ in MODELS} == set(features)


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
    assert len(tst.list_features()) == 27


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


def membrane_tomogram(normal, shape=(72, 72, 72), spacing=20.0):
    """A dark sheet through the centre; the side the normal points to is brighter."""
    grid = torch.stack(
        torch.meshgrid(
            *(torch.arange(n, dtype=torch.float32) for n in shape), indexing="ij"
        ),
        -1,
    )
    centre = (torch.tensor(shape) - 1) / 2
    height = (grid - centre) @ normal * spacing  # Å above the sheet
    sheet = -3.0 * torch.exp(-0.5 * (height / 20.0) ** 2)
    return sheet + torch.where(height > 0, 0.0, -1.0), centre


@pytest.mark.parametrize(
    "normal",
    [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.6, 0.8), (0.48, -0.6, -0.64)],
)
def test_membrane_normals_point_to_the_brighter_side(normal):
    normal = torch.tensor(normal)
    tomogram, centre = membrane_tomogram(normal)
    tomogram = tomogram + 0.05 * torch.randn(tomogram.shape)
    points = torch.stack([centre, centre + torch.tensor([0.0, 3.0, -2.0])])
    normals, planarity = tst.membrane_normals(tomogram, points, 20.0)
    assert normals.shape == (2, 3) and planarity.shape == (2,)
    torch.testing.assert_close(normals[0], normal, atol=0.05, rtol=0)
    assert (planarity > 0.9).all()


def test_membrane_normals_axis_from_membrane_probabilities():
    """The axis follows the segmentation, the sign the tomogram's density."""
    tomogram, centre = membrane_tomogram(torch.tensor([1.0, 0.0, 0.0]))
    tilted = torch.tensor([0.8, 0.6, 0.0])
    sheet, _ = membrane_tomogram(tilted)
    membrane = (sheet < -2.0).float()
    normals, _ = tst.membrane_normals(tomogram, centre[None], 20.0, membrane=membrane)
    torch.testing.assert_close(normals[0], tilted, atol=0.05, rtol=0)
    nowhere = torch.zeros_like(membrane)
    normals, _ = tst.membrane_normals(tomogram, centre[None], 20.0, membrane=nowhere)
    torch.testing.assert_close(
        normals[0], torch.tensor([1.0, 0.0, 0.0]), atol=0.05, rtol=0
    )


def test_membrane_normals_no_points():
    normals, planarity = tst.membrane_normals(
        torch.zeros(8, 8, 8), torch.zeros(0, 3), 10.0
    )
    assert normals.shape == (0, 3) and planarity.shape == (0,)


def test_relion_euler_angles():
    normals = torch.nn.functional.normalize(torch.randn(50, 3, dtype=torch.float64))
    rot, tilt, psi = torch.deg2rad(tst.relion_euler_angles(normals)).unbind(1)
    assert (rot == 0).all()
    # third column of RELION's rotation matrix: the reference +Z axis, as xyz
    axis_xyz = torch.stack(
        [
            -torch.cos(psi) * torch.sin(tilt),
            torch.sin(psi) * torch.sin(tilt),
            tilt.cos(),
        ],
        1,
    )
    torch.testing.assert_close(axis_xyz, normals.flip(1), atol=1e-9, rtol=0)
    up = tst.relion_euler_angles(torch.tensor([[1.0, 0.0, 0.0]]))
    torch.testing.assert_close(up[0, :2], torch.zeros(2))
