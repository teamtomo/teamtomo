import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError

from teamtomo_basemodel import (
    BaseModelTeamTomo,
    ExcludedDataFrame,
    ExcludedNumpyArray,
    ExcludedTensor,
)


class Optics(BaseModelTeamTomo):
    voltage_kv: float
    beam_tilt_mrad: list[float] | None = None


class Micrograph(BaseModelTeamTomo):
    name: str
    shape: list[int]
    pixel_size: tuple[float, float]
    optics: Optics
    image: ExcludedTensor
    mask: ExcludedNumpyArray
    particles: ExcludedDataFrame


@pytest.fixture
def micrograph():
    return Micrograph(
        name="Tomographie_é",
        shape=[4, 6],
        pixel_size=(1.5, 1.25),
        optics=Optics(voltage_kv=300.0, beam_tilt_mrad=[0.1, -0.2]),
        image=torch.ones(4, 6),
        mask=np.ones((4, 6)),
        particles=pd.DataFrame({"x": [1.0]}),
    )


SAVED = {
    "name": "Tomographie_é",
    "shape": [4, 6],
    "pixel_size": (1.5, 1.25),
    "optics": {"voltage_kv": 300.0, "beam_tilt_mrad": [0.1, -0.2]},
}


@pytest.mark.parametrize("file_format", ["json", "yaml"])
def test_file_round_trip(micrograph, tmp_path, file_format):
    """Everything but the arrays comes back, nested models included."""
    path = tmp_path / f"micrograph.{file_format}"
    getattr(micrograph, f"to_{file_format}")(path)
    loaded = getattr(Micrograph, f"from_{file_format}")(path)
    assert isinstance(loaded, Micrograph)
    assert loaded.optics == micrograph.optics
    assert loaded == Micrograph(**SAVED)


@pytest.mark.parametrize("file_format", ["json", "yaml"])
def test_unknown_fields_are_rejected(tmp_path, file_format):
    path = tmp_path / f"optics.{file_format}"
    path.write_text('{"voltage_kv": 300.0, "wavelength": 0.02}')  # JSON is YAML too
    with pytest.raises(ValidationError, match="wavelength"):
        getattr(Optics, f"from_{file_format}")(path)


def test_excluded_fields_hold_data_but_are_not_saved(micrograph):
    assert torch.equal(micrograph.image, torch.ones(4, 6))
    assert micrograph.mask.shape == (4, 6)
    assert micrograph.particles["x"].to_list() == [1.0]
    assert micrograph.model_dump() == SAVED
    assert set(micrograph.get_schema()["properties"]) == set(SAVED)
    # and they are optional
    empty = Micrograph(**SAVED)
    assert empty.image is None and empty.mask is None and empty.particles is None
