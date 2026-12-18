"""Slow tests: download the pretrained weights and compare with easymode/TF goldens.

The goldens in ``data/easymode_score_golden.json`` were produced by easymode's own
Keras misalignment model and ``score_volume`` (TensorFlow, CPU), loaded with the
same checkpoint weights, on seeded Gaussian-noise volumes. TF and torch differ
by float32 round-off (mostly in GroupNorm), so patch scores agree to ~1e-3.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from torch_estimate_tomogram_misalignment import (
    estimate_patch_misalignment,
    estimate_tomogram_misalignment,
    load_pretrained_model,
)
from torch_estimate_tomogram_misalignment._fetch import fetch_weights
from torch_estimate_tomogram_misalignment._registry import ARCHIVE_SHA256, ITERATIONS

GOLDEN = json.loads(
    (Path(__file__).parent / "data/easymode_score_golden.json").read_text()
)


def _volume(case: dict) -> torch.Tensor:
    rng = np.random.default_rng(case["seed"])
    return torch.from_numpy(rng.standard_normal(case["shape"]).astype(np.float32))


@pytest.mark.slow
def test_fetch_weights():
    import hashlib

    path = fetch_weights()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ARCHIVE_SHA256


@pytest.mark.slow
@pytest.mark.parametrize("iteration", ITERATIONS)
def test_load_all_iterations(iteration):
    model = load_pretrained_model(iteration)
    assert sum(p.numel() for p in model.parameters()) == 295_825


@pytest.mark.slow
@pytest.mark.parametrize(
    ("case", "iteration"),
    [(c, int(k)) for c in GOLDEN["cases"] for k in c["iterations"]],
    ids=lambda v: v["name"] if isinstance(v, dict) else f"iter{v}",
)
def test_matches_easymode(case, iteration):
    expected = case["iterations"][str(iteration)]
    result = estimate_tomogram_misalignment(
        _volume(case), case["pixel_spacing"], iteration=iteration
    )
    assert result.n_patches == expected["n_patches"]
    assert result.score == pytest.approx(expected["score"], abs=2e-3)
    assert result.spread == pytest.approx(expected["spread"], abs=2e-3)
    assert result.effective_patches == pytest.approx(
        expected["effective_patches"], rel=1e-3
    )
    if "patch_scores" in expected:
        np.testing.assert_allclose(
            result.patch_scores.numpy(), expected["patch_scores"], atol=2e-3, rtol=0
        )
        np.testing.assert_allclose(
            result.patch_log_precisions.numpy(),
            expected["patch_log_precisions"],
            atol=2e-3,
            rtol=0,
        )


@pytest.mark.slow
def test_patch_matches_easymode():
    case = next(c for c in GOLDEN["cases"] if c["pixel_spacing"] == 10.0)
    expected = case["iterations"]["8"]
    z, y, x = expected["patch_centers_resampled"][0]
    patch = _volume(case)[z - 48 : z + 48, y - 48 : y + 48, x - 48 : x + 48]
    result = estimate_patch_misalignment(patch, 10.0, iteration=8)
    assert result.iteration == 8
    assert float(result.score) == pytest.approx(expected["patch_scores"][0], abs=2e-3)
    assert float(result.log_precision) == pytest.approx(
        expected["patch_log_precisions"][0], abs=2e-3
    )
