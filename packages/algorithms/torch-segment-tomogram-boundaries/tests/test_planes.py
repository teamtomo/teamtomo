import pytest
import torch

from torch_segment_tomogram_boundaries import (
    SlabPlanes,
    fit_slab_planes,
    mask_from_planes,
    slab_thickness,
)


def test_recovers_tilted_slab():
    shape = (80, 96, 128)
    truth = SlabPlanes(top=(0.05, -0.03, 55.0), bottom=(0.05, -0.03, 25.0))
    mask = mask_from_planes(truth, shape)
    planes = fit_slab_planes(mask, device="cpu")
    for fitted, true in zip(planes, truth, strict=True):
        assert fitted[0] == pytest.approx(true[0], abs=0.01)
        assert fitted[1] == pytest.approx(true[1], abs=0.01)
        assert fitted[2] == pytest.approx(true[2], abs=1.5)
    refit = mask_from_planes(planes, shape)
    assert (refit != mask).float().mean() < 0.02


def test_ignores_a_stray_blob():
    shape = (80, 96, 128)
    truth = SlabPlanes(top=(0.0, 0.0, 50.0), bottom=(0.0, 0.0, 30.0))
    mask = mask_from_planes(truth, shape)
    mask[50:70, 10:25, 10:25] = True  # e.g. a contaminant on the surface
    top, bottom = fit_slab_planes(mask, device="cpu")
    assert top[2] == pytest.approx(50.0, abs=1.5)
    assert bottom[2] == pytest.approx(30.0, abs=1.5)


def test_thickness_of_a_tilted_slab():
    planes = SlabPlanes(top=(0.1, 0.0, 40.0), bottom=(0.1, 0.0, 20.0))
    t = slab_thickness(planes, (64, 8, 8))
    assert t.shape == (8, 8)
    torch.testing.assert_close(
        t, torch.full((8, 8), 20 / (1.01**0.5), dtype=torch.float64)
    )


def test_too_few_points():
    with pytest.raises(ValueError, match="not enough"):
        fit_slab_planes(torch.zeros(10, 10, 10, dtype=torch.bool), device="cpu")
