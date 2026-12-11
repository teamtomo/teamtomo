import pytest
import torch

from torch_estimate_tomogram_misalignment import (
    CREDITS,
    MisalignmentScorer,
    estimate_misalignment,
    score_patches,
)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return MisalignmentScorer().eval()


def test_patch_grid_and_centers(model):
    tomogram = torch.randn(150, 200, 120)
    result = estimate_misalignment(tomogram, pixel_spacing=10.0, model=model)
    assert result.n_patches == 3 * 2  # y starts 0, 52, 104; x starts 0, 24
    assert result.iteration is None
    centers = result.patch_centers
    assert centers.shape == (6, 3)
    assert (centers[:, 0] == 27 + 48).all()
    assert sorted(set(centers[:, 1].tolist())) == [48, 100, 152]
    assert sorted(set(centers[:, 2].tolist())) == [48, 72]


def test_weighted_aggregation(model):
    tomogram = torch.randn(100, 180, 180)
    r = estimate_misalignment(tomogram, pixel_spacing=10.0, model=model)
    s = r.patch_scores.double()
    p = r.patch_log_precisions.double().exp()
    w = p / p.sum()
    mean = (w * s).sum()
    assert r.score == pytest.approx(float(mean), rel=1e-6)
    assert r.spread == pytest.approx(
        float((w * (s - mean) ** 2).sum().sqrt()), rel=1e-5
    )
    assert r.effective_patches == pytest.approx(
        float(p.sum() ** 2 / (p**2).sum()), rel=1e-6
    )
    assert 1 <= r.effective_patches <= r.n_patches


def test_resampling_maps_centers_back(model):
    tomogram = torch.randn(60, 150, 150)
    result = estimate_misalignment(tomogram, pixel_spacing=20.0, model=model)
    # 20 A -> 10 A doubles every axis: 120 x 300 x 300
    assert result.n_patches == 4 * 4
    assert result.patch_centers[:, 1].max() <= 149
    assert result.patch_centers[:, 0].unique().numel() == 1


def test_small_tomogram_is_padded(model):
    result = estimate_misalignment(
        torch.randn(40, 70, 60), pixel_spacing=10.0, model=model
    )
    assert result.n_patches == 1


def test_tta(model):
    patches = torch.randn(5, 32, 32, 32)
    s1, _ = score_patches(patches, model, tta=1, batch_size=2)
    s8, lp8 = score_patches(patches, model, tta=8, batch_size=3)
    assert s1.shape == s8.shape == lp8.shape == (5,)
    with torch.no_grad():
        flipped = model(patches.flip(-1)[:, None])[0]
        plain = model(patches[:, None])[0]
    s2, _ = score_patches(patches, model, tta=2)
    torch.testing.assert_close(s2, (flipped + plain) / 2)
    with pytest.raises(ValueError):
        score_patches(patches, model, tta=9)


def test_bad_inputs(model):
    with pytest.raises(ValueError):
        estimate_misalignment(torch.randn(10, 10), 10.0, model=model)
    with pytest.raises(ValueError):
        estimate_misalignment(torch.randn(10, 10, 10), 0.0, model=model)


def test_credits():
    assert "10.64898/2026.04.29.721716" in CREDITS.citation  # MissAlignment
    assert "10.64898/2026.05.19.726344" in CREDITS.citation  # easymode
    assert CREDITS.weights_revision in CREDITS.weights_url
    assert "GPL" in CREDITS.weights_license
