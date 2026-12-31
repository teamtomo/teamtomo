import pickle

import pytest
import torch

from torch_cryo_image_models import TiltSeries, loader_provenance


def _tilt_series(provenance=None):
    return TiltSeries(
        torch.tensor([-30.0, 0.0, 30.0]),
        torch.tensor(85.0),
        torch.zeros(3, 2),
        provenance=provenance,
    )


def test_loader_provenance_records_loader_source_and_versions(tmp_path):
    provenance = loader_provenance("from_test", tmp_path / "a.xml")
    assert provenance["loader"] == "from_test"
    assert provenance["source"] == str((tmp_path / "a.xml").resolve())
    packages = provenance["packages"]
    assert "torch-cryo-image-models" in packages
    assert "torch-affine-utils" in packages
    assert "numpy" not in packages  # only teamtomo packages


def test_loader_provenance_records_the_commit_of_a_source_checkout():
    # the tests run from the monorepo checkout, so a commit is recorded
    provenance = loader_provenance("from_test", None)
    assert len(provenance["git_commit"]) == 40
    assert isinstance(provenance["git_dirty"], bool)


def test_provenance_defaults_to_empty():
    assert _tilt_series().provenance == {}


def test_copy_keeps_an_independent_provenance():
    ts = _tilt_series(loader_provenance("from_test", None))
    copied = ts.copy()
    assert copied.provenance == ts.provenance
    copied.provenance["packages"]["torch-cryo-image-models"] = "changed"
    assert ts.provenance["packages"]["torch-cryo-image-models"] != "changed"


@pytest.mark.parametrize("save", ["pickle", "torch"])
def test_saving_keeps_provenance(save, tmp_path):
    ts = _tilt_series(loader_provenance("from_test", None))
    if save == "pickle":
        loaded = pickle.loads(pickle.dumps(ts))
    else:
        torch.save(ts, tmp_path / "ts.pt")
        loaded = torch.load(tmp_path / "ts.pt", weights_only=False)
    assert loaded.provenance == ts.provenance


def test_repr_shows_provenance():
    ts = _tilt_series(loader_provenance("from_test", "/data/ts.xml"))
    text = repr(ts)
    assert "n_tilts=3" in text
    assert "'loader': 'from_test'" in text
    assert "'torch-cryo-image-models'" in text
    assert ts.provenance["git_commit"][:12] in text
