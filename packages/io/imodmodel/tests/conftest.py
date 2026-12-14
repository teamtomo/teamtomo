from pathlib import Path

import pytest

TEST_DATA_DIRECTORY = Path(__file__).parent / "test_data"


@pytest.fixture
def two_contour_model_file() -> Path:
    """A simple model file with two contours."""
    return TEST_DATA_DIRECTORY / "two_contour_example.mod"


@pytest.fixture
def two_contour_model_file_handle(two_contour_model_file):
    """A file handle for a simple model with two contours."""
    with open(two_contour_model_file, mode="rb") as file_handle:
        yield file_handle


@pytest.fixture
def meshed_contour_model_file() -> Path:
    """A model file with meshed contours."""
    return TEST_DATA_DIRECTORY / "meshed_contour_example.mod"


@pytest.fixture
def meshed_curvature_model_file() -> Path:
    """A model file with curvature measurements from imodcurvature"""
    return TEST_DATA_DIRECTORY / "meshed_curvature_example.mod"


@pytest.fixture
def meshed_curvature_model_file_handle(meshed_curvature_model_file):
    """A file handle with curvature measurements from imodcurvature"""
    with open(meshed_curvature_model_file, mode="rb") as file_handle:
        yield file_handle


@pytest.fixture
def slicer_angle_model_file() -> Path:
    """A model file from Mohammed's slicerangle measurements."""
    return TEST_DATA_DIRECTORY / "slicer_angle_example.mod"


@pytest.fixture
def slicer_angle_model_file_handle(slicer_angle_model_file):
    """A file handle with Mohammed's slicerangle measurements."""
    with open(slicer_angle_model_file, mode="rb") as file_handle:
        yield file_handle


@pytest.fixture
def multiple_objects_model_file() -> Path:
    """A model file containing multiple object data."""
    return TEST_DATA_DIRECTORY / "multiple_objects_example.mod"


@pytest.fixture
def multiple_objects_model_file_handle(slicer_angle_model_file):
    """A file handle with multiple object data."""
    with open(slicer_angle_model_file, mode="rb") as file_handle:
        yield file_handle


@pytest.fixture
def point_sizes_model_file() -> Path:
    """A model file containing multiple object data."""
    return TEST_DATA_DIRECTORY / "point_sizes_example.mod"


@pytest.fixture
def point_sizes_model_file_handle(point_sizes_model_file):
    """A file handle with multiple object data."""
    with open(point_sizes_model_file, mode="rb") as file_handle:
        yield file_handle


_TESTS = Path(__file__).parent


def pytest_collection_modifyitems(items):
    """imodmodel and its tests still call pydantic v1's ``.dict()``, so its
    deprecation isn't an error here.

    The warning points at the caller, so the root configuration can't scope
    this ignore to the package by module. Prepended, so a test's own
    filterwarnings marks still win.
    """
    ignore = pytest.mark.filterwarnings(
        "ignore::pydantic.warnings.PydanticDeprecatedSince20"
    )
    for item in items:
        if _TESTS in item.path.parents:
            item.add_marker(ignore, append=False)
