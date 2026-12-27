import pytest
import torch

from torch_estimate_tomogram_misalignment import (
    CREDITS,
    MisalignmentScorer,
    estimate_patch_misalignment,
    estimate_tomogram_misalignment,
    score_patches,
)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MisalignmentScorer().eval()


@pytest.fixture(scope="module")
def tomogram():
    generator = torch.Generator().manual_seed(1)
    return torch.randn(150, 200, 120, generator=generator)


@pytest.fixture(scope="module")
def six_patch_result(tomogram, model):
    return estimate_tomogram_misalignment(tomogram, pixel_spacing=10.0, model=model)


def test_patch_grid_and_centers(six_patch_result):
    result = six_patch_result
    assert result.n_patches == 3 * 2  # y starts 0, 52, 104; x starts 0, 24
    assert result.iteration is None
    centers = result.patch_centers
    assert centers.shape == (6, 3)
    assert (centers[:, 0] == 27 + 48).all()
    assert sorted(set(centers[:, 1].tolist())) == [48, 100, 152]
    assert sorted(set(centers[:, 2].tolist())) == [48, 72]


def test_weighted_aggregation(six_patch_result):
    r = six_patch_result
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
    tomogram = torch.randn(60, 75, 75)
    result = estimate_tomogram_misalignment(tomogram, pixel_spacing=20.0, model=model)
    # 20 A -> 10 A doubles every axis: 120 x 150 x 150
    assert result.n_patches == 2 * 2
    assert result.patch_centers[:, 1].max() <= 74
    assert result.patch_centers[:, 0].unique().numel() == 1


def test_small_tomogram_is_padded(model):
    result = estimate_tomogram_misalignment(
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
        estimate_tomogram_misalignment(torch.randn(10, 10), 10.0, model=model)
    with pytest.raises(ValueError):
        estimate_tomogram_misalignment(torch.randn(10, 10, 10), 0.0, model=model)


def test_credits():
    assert "10.64898/2026.04.29.721716" in CREDITS.citation  # MissAlignment
    assert "10.64898/2026.05.19.726344" in CREDITS.citation  # easymode
    assert CREDITS.weights_revision in CREDITS.weights_url
    assert "GPL" in CREDITS.weights_license


def test_patch_matches_tomogram_patch(tomogram, six_patch_result, model):
    r = six_patch_result
    # first patch of the grid: central 96 slices, y 0:96, x 0:96
    patch = tomogram[27:123, :96, :96]
    p = estimate_patch_misalignment(patch, pixel_spacing=10.0, model=model)
    assert p.iteration is None
    assert p.score.shape == ()
    torch.testing.assert_close(p.score, r.patch_scores[0])
    torch.testing.assert_close(p.log_precision, r.patch_log_precisions[0])


def test_patch_central_crop_and_padding(model):
    big = torch.randn(150, 130, 110)
    cropped = big[27:123, 17:113, 7:103]
    a = estimate_patch_misalignment(big, 10.0, model=model)
    b = estimate_patch_misalignment(cropped, 10.0, model=model)
    torch.testing.assert_close(a.score, b.score)
    small = estimate_patch_misalignment(torch.randn(40, 50, 60), 10.0, model=model)
    assert torch.isfinite(small.score)


def test_patch_resampling(model):
    # a 5 A patch of 192 px is resampled to the 96 px the network expects
    patch = torch.randn(192, 192, 192)
    a = estimate_patch_misalignment(patch, 5.0, model=model)
    resampled = torch.nn.functional.interpolate(
        patch[None, None], size=(96, 96, 96), mode="trilinear", align_corners=True
    )[0, 0]
    b = estimate_patch_misalignment(resampled, 10.0, model=model)
    torch.testing.assert_close(a.score, b.score)


def test_patch_tta_matches_score_patches(model):
    from torch_estimate_tomogram_misalignment._preprocess import normalize_patches

    patch = torch.randn(96, 96, 96)
    p = estimate_patch_misalignment(patch, 10.0, model=model, tta=4)
    s, lp = score_patches(normalize_patches(patch[None]), model, tta=4)
    torch.testing.assert_close(p.score, s[0])
    torch.testing.assert_close(p.log_precision, lp[0])


def test_patch_is_differentiable(model):
    patch = torch.randn(48, 48, 48, requires_grad=True)
    estimate_patch_misalignment(patch, 20.0, model=model).score.backward()
    assert patch.grad is not None
    assert torch.isfinite(patch.grad).all()
    assert patch.grad.abs().sum() > 0


def test_patch_bad_inputs(model):
    with pytest.raises(ValueError):
        estimate_patch_misalignment(torch.randn(2, 10, 10, 10), 10.0, model=model)
    with pytest.raises(ValueError):
        estimate_patch_misalignment(torch.randn(10, 10, 10), -1.0, model=model)
