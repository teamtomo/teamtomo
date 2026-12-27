"""Tests for CTF results JSON data I/O."""

import json

import pytest
import torch
from torch_cubic_spline_grids import CubicCatmullRomGrid3d

from torch_ctf_estimation.models import (
    CTFResultsOutput,
    Defocus2DResults,
    LinearDefocusModel,
    QuadraticPhaseShiftModel,
)
from torch_ctf_estimation.utils.data_io import (
    read_results_json,
    results_to_output_model,
    write_results_json,
)

GRID_VALUES = [[[1.0, 1.5], [2.0, 2.5]]]


def _grid(scale: float = 1.0) -> CubicCatmullRomGrid3d:
    return CubicCatmullRomGrid3d.from_grid_data(scale * torch.tensor(GRID_VALUES))


def _grid_result(**overrides) -> Defocus2DResults:
    """A 2D result with a grid defocus model; overrides merged in."""
    p = {
        "defocus_model_type": "grid",
        "defocus_model": _grid(),
        "astigmatism": 0.05,
        "astigmatism_angle": 10.0,
        "defocus_u": 1.8,
        "defocus_v": 1.7,
        "phase_shift_degrees": 0.0,
    }
    p.update(overrides)
    return Defocus2DResults(**p)


def test_results_to_output_model_linear_defocus():
    """A linear defocus model is written as its three parameters."""
    model = LinearDefocusModel(
        defocus_0=2.0, defocus_gradient_magnitude=-0.6, defocus_gradient_angle=30.0
    )
    output = results_to_output_model(
        _grid_result(defocus_model_type="linear", defocus_model=model)
    )
    defocus = output.defocus_results
    assert defocus.defocus_model_type == "linear"
    assert defocus.grid_defocus is None
    assert defocus.linear_defocus.defocus_0 == 2.0
    assert defocus.linear_defocus.defocus_gradient_magnitude == -0.6
    assert defocus.linear_defocus.defocus_gradient_angle == 30.0
    assert (defocus.defocus_u, defocus.defocus_v) == (1.8, 1.7)


def test_results_to_output_model_grid_defocus():
    """A grid defocus model is written as its shape and values."""
    output = results_to_output_model(_grid_result())
    defocus = output.defocus_results
    assert defocus.defocus_model_type == "grid"
    assert defocus.linear_defocus is None
    assert defocus.grid_defocus.shape == [1, 2, 2]
    assert defocus.grid_defocus.values == GRID_VALUES
    assert output.phase_shift_params is None


def test_results_to_output_model_phase_shift_quadratic():
    """A quadratic phase shift model is written as its six parameters."""
    parameters = {
        "C": 45.0,
        "alpha_rad": 0.1,
        "g1": 1.0,
        "k1": 2.0,
        "g2": 3.0,
        "k2": 4.0,
    }
    output = results_to_output_model(
        _grid_result(
            phase_shift_degrees=45.0,
            phase_shift_model_type="quadratic",
            phase_shift_model=QuadraticPhaseShiftModel(**parameters),
        )
    )
    phase_shift = output.phase_shift_params
    assert phase_shift.phase_shift_model_type == "quadratic"
    assert phase_shift.phase_shift_degrees == 45.0
    assert phase_shift.grid is None
    assert phase_shift.quadratic.model_dump() == parameters


def test_results_to_output_model_phase_shift_grid():
    """A grid phase shift model is written as its u and v grids."""
    output = results_to_output_model(
        _grid_result(
            phase_shift_degrees=45.0,
            phase_shift_model_type="grid",
            phase_shift_model=(_grid(), _grid(scale=2.0)),
        )
    )
    phase_shift = output.phase_shift_params
    assert phase_shift.phase_shift_model_type == "grid"
    assert phase_shift.quadratic is None
    assert phase_shift.grid.grid_u == {"shape": [1, 2, 2], "values": GRID_VALUES}
    assert phase_shift.grid.grid_v["values"] == (2 * torch.tensor(GRID_VALUES)).tolist()


@pytest.mark.parametrize("envelope_B", [None, 20.0])
def test_write_results_json_and_read_results_json(tmp_path, envelope_B):
    """The JSON file holds the output model, and reading it gives the model back."""
    result2d = _grid_result(envelope_B=envelope_B, cross_correlation_final=0.5)
    path = tmp_path / "ctf.json"
    write_results_json(result2d, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["envelope_B"] == envelope_B
    assert data["cross_correlation_final"] == 0.5
    assert data["phase_shift_params"] is None
    assert data["defocus_results"]["defocus_u"] == 1.8
    loaded = read_results_json(path)
    assert isinstance(loaded, CTFResultsOutput)
    assert loaded == results_to_output_model(result2d)
