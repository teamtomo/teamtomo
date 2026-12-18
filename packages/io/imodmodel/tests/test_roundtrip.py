"""Read -> write -> read round trips over every model file in the test data."""

import io
from pathlib import Path

import numpy as np
import pytest

from imodmodel import ImodModel
from imodmodel.models import IMAT, MINX, SLAN
from imodmodel.parsers import parse_model
from imodmodel.writers import (
    _write_imat,
    _write_minx,
    _write_slicer_angle,
    write_model,
)

MODEL_FILES = sorted((Path(__file__).parent / "test_data").glob("*.mod"))


def _write_bytes(model: ImodModel) -> bytes:
    buffer = io.BytesIO()
    write_model(buffer, model)
    return buffer.getvalue()


def _read_bytes(data: bytes) -> ImodModel:
    return parse_model(io.BytesIO(data))


def _assert_optional_array_equal(a, b):
    assert (a is None) == (b is None)
    if a is not None:
        np.testing.assert_array_equal(a, b)


def _assert_models_equal(a: ImodModel, b: ImodModel) -> None:
    assert a.id == b.id
    assert a.header == b.header
    assert a.extra == b.extra
    assert a.slicer_angles == b.slicer_angles
    assert a.minx == b.minx
    assert len(a.objects) == len(b.objects)
    for obj_a, obj_b in zip(a.objects, b.objects, strict=True):
        assert obj_a.header == obj_b.header
        assert obj_a.imat == obj_b.imat
        assert obj_a.extra == obj_b.extra
        assert len(obj_a.contours) == len(obj_b.contours)
        for cont_a, cont_b in zip(obj_a.contours, obj_b.contours, strict=True):
            assert cont_a.header == cont_b.header
            np.testing.assert_array_equal(cont_a.points, cont_b.points)
            _assert_optional_array_equal(cont_a.point_sizes, cont_b.point_sizes)
            assert cont_a.extra == cont_b.extra
        assert len(obj_a.meshes) == len(obj_b.meshes)
        for mesh_a, mesh_b in zip(obj_a.meshes, obj_b.meshes, strict=True):
            assert mesh_a.header == mesh_b.header
            np.testing.assert_array_equal(mesh_a.raw_vertices, mesh_b.raw_vertices)
            np.testing.assert_array_equal(mesh_a.raw_indices, mesh_b.raw_indices)
            assert mesh_a.extra == mesh_b.extra


@pytest.mark.parametrize("model_file", MODEL_FILES, ids=lambda p: p.name)
def test_read_write_read_preserves_data(model_file):
    """Writing a parsed model and re-reading it gives the same parsed data."""
    model = ImodModel.from_file(model_file)
    model2 = _read_bytes(_write_bytes(model))
    _assert_models_equal(model, model2)


@pytest.mark.parametrize("model_file", MODEL_FILES, ids=lambda p: p.name)
def test_write_is_idempotent(model_file):
    """write(read(write(m))) == write(m), byte for byte."""
    written = _write_bytes(ImodModel.from_file(model_file))
    assert _write_bytes(_read_bytes(written)) == written


@pytest.mark.parametrize(
    "writer, chunk",
    [
        (_write_imat, IMAT()),
        (
            _write_slicer_angle,
            SLAN(time=0, angles=(1, 2, 3), center=(4, 5, 6), label="x"),
        ),
        (_write_minx, MINX(**dict.fromkeys(MINX.model_fields, (1, 2, 3)))),
    ],
    ids=["IMAT", "SLAN", "MINX"],
)
def test_chunk_size_matches_payload(writer, chunk):
    """The recorded chunk size equals the number of payload bytes written."""
    buffer = io.BytesIO()
    writer(buffer, chunk)
    data = buffer.getvalue()
    assert int.from_bytes(data[:4], "big") == len(data) - 4


@pytest.mark.parametrize("model_file", MODEL_FILES, ids=lambda p: p.name)
@pytest.mark.parametrize("n_bytes_removed", [1, 4, 7])
def test_truncated_file_raises(model_file, n_bytes_removed):
    """A truncated file raises a clear error rather than hanging."""
    data = model_file.read_bytes()[:-n_bytes_removed]
    with pytest.raises(EOFError, match="truncated"):
        _read_bytes(data)


def test_missing_ieof_raises(two_contour_model_file):
    """A file whose IEOF marker is missing raises instead of looping forever."""
    data = two_contour_model_file.read_bytes()
    assert data.endswith(b"IEOF")
    with pytest.raises(EOFError):
        _read_bytes(data[:-4])
