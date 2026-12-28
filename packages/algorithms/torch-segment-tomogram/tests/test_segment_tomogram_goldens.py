"""Slow tests: compare with outputs of the original TensorFlow easymode/Ais code.

Goldens are produced by ``scripts/make_goldens.py`` (which runs the reference
TF code) from a crop of CZI cryoET data portal dataset 10000, run TS_026
(13.48 Å/px). Point ``TORCH_SEGMENT_TOMOGRAM_GOLDENS`` at the directory it
wrote; the tests are skipped without it. Weights are downloaded (or found in
``TORCH_SEGMENT_TOMOGRAM_CACHE``).

Criteria, from the conversion study:

- ``ezm`` (sv2) networks: max |dp| <= 1e-3 and IoU >= 0.999 at threshold 0.5.
- sv3 (GroupNorm U-Net): TF's float32 GroupNorm drifts (~0.05 in probability
  at the 99.9th percentile on real data, more at isolated voxels), so against
  TF float32: IoU >= 0.98 and 99.9th percentile |dp| <= 0.1. The whole sv3
  pipeline is also compared in float64 (TF float64 vs torch float64), where it
  must agree tightly, and so must the network alone.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

import torch_segment_tomogram as tst
from torch_segment_tomogram._fetch import fetch_weights
from torch_segment_tomogram._inference import (
    load_model,
    load_model_from_file,
    run_network,
)
from torch_segment_tomogram._registry import get_model_spec

GOLDENS = os.environ.get("TORCH_SEGMENT_TOMOGRAM_GOLDENS")
# None: CUDA, then MPS, then CPU (CPU is slow for these 3D networks)
DEVICE = os.environ.get("TORCH_SEGMENT_TOMOGRAM_TEST_DEVICE")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        GOLDENS is None, reason="TORCH_SEGMENT_TOMOGRAM_GOLDENS not set"
    ),
]

CASES = {
    # case: (feature, variant, min IoU, quantile of |dp|, max of that quantile)
    "ribosome_sv2-3d": ("ribosome", "sv2-3d", 0.999, 1.0, 1e-3),
    "membrane_sv2-3d": ("membrane", "sv2-3d", 0.999, 1.0, 1e-3),
    "nucleus_sv2-2.5d": ("nucleus", "sv2-2.5d", 0.999, 1.0, 1e-3),
    "ribosome_sv3-3d": ("ribosome", "sv3-3d", 0.98, 0.999, 0.1),
}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


@pytest.mark.parametrize("case", sorted(CASES))
def test_matches_reference(case):
    directory = Path(GOLDENS)  # type: ignore[arg-type]
    if not (directory / f"{case}.npy").exists():
        pytest.skip(f"no golden for {case}")
    feature, variant, min_iou, quantile, max_diff = CASES[case]
    info = json.loads((directory / f"{case}.json").read_text())
    tomogram = torch.from_numpy(np.load(directory / f"input_{info['crop']}.npy"))
    expected = np.load(directory / f"{case}.npy")
    result = run_network(
        get_model_spec(feature, variant),
        tomogram,
        info["pixel_spacing"],
        tta=info["tta"],
        tile_size=info.get("tile"),
        tile_overlap=info.get("overlap"),
        device=DEVICE,
    ).numpy()
    assert result.shape == expected.shape
    assert np.quantile(np.abs(result - expected), quantile) <= max_diff
    assert (expected > 0.5).any()  # the crop must contain the feature
    assert iou(result > 0.5, expected > 0.5) >= min_iou


class _Float64(torch.nn.Module):
    """Run a network in float64 on float32 tiles."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.double()).float()


def test_groupnorm_pipeline_float64_matches_reference():
    """Whole sv3 pipeline in float64 vs easymode's segment_tomogram in TF float64."""
    directory = Path(GOLDENS)  # type: ignore[arg-type]
    if not (directory / "ribosome_sv3-3d_fp64.npy").exists():
        pytest.skip("no float64 pipeline golden")
    info = json.loads((directory / "ribosome_sv3-3d_fp64.json").read_text())
    tomogram = torch.from_numpy(np.load(directory / f"input_{info['crop']}.npy"))
    expected = np.load(directory / "ribosome_sv3-3d_fp64.npy")
    spec = get_model_spec("ribosome", "sv3-3d")
    model = load_model_from_file(spec, fetch_weights(spec)).double()
    result = run_network(
        spec,
        tomogram,
        info["pixel_spacing"],
        tta=info["tta"],
        tile_size=info["tile"],
        tile_overlap=info["overlap"],
        device="cpu",  # float64
        model=_Float64(model),
    ).numpy()
    assert (expected > 0.5).any()
    np.testing.assert_allclose(result, expected, atol=1e-4)
    assert iou(result > 0.5, expected > 0.5) >= 0.9999


def test_groupnorm_unet_float64_matches_reference():
    directory = Path(GOLDENS)  # type: ignore[arg-type]
    if not (directory / "ribosome_sv3-3d_box_fp64.npy").exists():
        pytest.skip("no float64 golden")
    model = load_model(get_model_spec("ribosome", "sv3-3d"), device="cpu")
    x = np.load(directory / "box64_input.npy")  # (1, z, y, x, 1), Keras layout
    expected = np.load(directory / "ribosome_sv3-3d_box_fp64.npy")
    with torch.no_grad():
        model64 = model.double()
        try:
            out = model64(torch.from_numpy(x).permute(0, 4, 1, 2, 3)).permute(
                0, 2, 3, 4, 1
            )
        finally:
            model.float()
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-9)


def test_public_mask_matches_reference():
    """``predict_mask`` end to end on the full tomogram slab."""
    directory = Path(GOLDENS)  # type: ignore[arg-type]
    info = json.loads((directory / "nucleus_sv2-2.5d.json").read_text())
    tomogram = torch.from_numpy(np.load(directory / f"input_{info['crop']}.npy"))
    expected = np.load(directory / "nucleus_sv2-2.5d.npy") > 0.5
    mask = tst.predict_mask(
        tomogram,
        info["pixel_spacing"],
        "nucleus",
        tta=info["tta"],
        device=DEVICE,
        z_spacing=None,  # easymode leaves z as it is
    )
    assert mask.shape == tomogram.shape and mask.dtype == torch.bool
    assert expected.any()
    assert iou(mask.numpy(), expected) >= 0.999
