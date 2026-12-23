import importlib
import sys

import pytest
import torch_cryo_image_models


@pytest.fixture
def fresh_import():
    """Import torch_tilt_series anew, so its deprecation warning fires again."""
    for name in [m for m in sys.modules if m.split(".")[0] == "torch_tilt_series"]:
        del sys.modules[name]
    return lambda name: importlib.import_module(name)


def test_import_warns_that_the_package_moved(fresh_import):
    with pytest.warns(DeprecationWarning, match="torch-cryo-image-models"):
        fresh_import("torch_tilt_series")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_names_are_those_of_torch_cryo_image_models(fresh_import):
    torch_tilt_series = fresh_import("torch_tilt_series")
    for name in torch_tilt_series.__all__:
        assert getattr(torch_tilt_series, name) is getattr(
            torch_cryo_image_models, name
        )
    assert torch_tilt_series.TiltSeries.from_aretomo_output is not None


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("submodule", ["io", "preprocessing", "tilt_series", "utils"])
def test_old_submodule_imports_resolve_to_the_moved_modules(fresh_import, submodule):
    old = fresh_import(f"torch_tilt_series.{submodule}")
    moved = getattr(torch_cryo_image_models, submodule)
    assert old is moved
    assert getattr(sys.modules["torch_tilt_series"], submodule) is moved
