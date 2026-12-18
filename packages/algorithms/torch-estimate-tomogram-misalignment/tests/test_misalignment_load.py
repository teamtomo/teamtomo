import hashlib
import io
import zipfile

import pytest
import torch

from torch_estimate_tomogram_misalignment import MisalignmentScorer, _load
from torch_estimate_tomogram_misalignment._registry import ARCHIVE_ROOT


def _missalignment_state_dict(model: MisalignmentScorer, compiled: bool) -> dict:
    """``model``'s weights under MissAlignment's Lightning key names."""
    prefix = "net._orig_mod." if compiled else "net."
    state = {}
    for i, block in enumerate(model.blocks):
        for j, module in enumerate((block.conv, block.norm)):
            for name, value in module.state_dict().items():
                state[f"{prefix}conv.{3 * i + j}.{name}"] = value
    for src, dst in (("fc", "features.0"), ("fc_norm", "features.1")):
        for name, value in getattr(model, src).state_dict().items():
            state[f"{prefix}{dst}.{name}"] = value
    state[f"{prefix}score_head.weight"] = model.score_head.weight
    state[f"{prefix}log_precision_head.weight"] = model.log_precision_head.weight
    state[f"{prefix}log_precision_head.bias"] = model.log_precision_head.bias
    return {k: v.detach().clone() for k, v in state.items()}


def _write_archive(tmp_path, checkpoint, iteration=1):
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    data = buffer.getvalue()
    archive = tmp_path / "weights.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(f"{ARCHIVE_ROOT}/iter{iteration}/model.ckpt", data)
    return archive, hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("compiled", [True, False])
def test_round_trip(tmp_path, monkeypatch, compiled):
    torch.manual_seed(0)
    reference = MisalignmentScorer().eval()
    for p in reference.parameters():  # make GroupNorm/LayerNorm affine non-trivial
        p.data.normal_()
    checkpoint = {
        "epoch": 3,
        "state_dict": _missalignment_state_dict(reference, compiled),
        "hyper_parameters": {"margin": 0.5},
    }
    archive, sha256 = _write_archive(tmp_path, checkpoint)
    monkeypatch.setitem(_load.CHECKPOINT_SHA256, 1, sha256)

    model = _load.load_model(archive, 1)
    x = torch.randn(2, 1, 32, 32, 32)
    with torch.no_grad():
        for a, b in zip(model(x), reference(x), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not model.training


def test_wrong_hash_rejected(tmp_path):
    state = _missalignment_state_dict(MisalignmentScorer(), compiled=True)
    archive, _ = _write_archive(tmp_path, {"state_dict": state})
    with pytest.raises(ValueError, match="sha256"):
        _load.read_checkpoint(archive, 1)


def test_architecture_mismatch_rejected():
    state = _missalignment_state_dict(MisalignmentScorer(), compiled=True)
    state["net._orig_mod.features.0.weight"] = torch.zeros(32, 64)
    with pytest.raises(ValueError, match="shape"):
        _load.checkpoint_state_dict({"state_dict": state})
    del state["net._orig_mod.score_head.weight"]
    with pytest.raises(ValueError, match="missing"):
        _load.checkpoint_state_dict({"state_dict": state})


def test_unknown_iteration(tmp_path):
    with pytest.raises(ValueError, match="iteration"):
        _load.read_checkpoint(tmp_path / "x.zip", 9)
