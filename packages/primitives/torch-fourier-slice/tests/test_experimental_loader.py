"""Tests for the experimental Mojo kernel loader's error reporting.

The kernels module and the GPU check are faked, so these run on any machine,
with or without Mojo or a GPU.
"""

import sys
import types

import pytest

from torch_fourier_slice.experimental._backend import _loader


@pytest.fixture
def cpu_only_build(monkeypatch):
    """Make `_load` import a kernels build without GPU entry points."""
    mojo = types.ModuleType("mojo")
    mojo.importer = types.ModuleType("mojo.importer")
    monkeypatch.setitem(sys.modules, "mojo", mojo)
    monkeypatch.setitem(sys.modules, "mojo.importer", mojo.importer)
    monkeypatch.setitem(
        sys.modules,
        "fourier_slice_kernels",
        types.ModuleType("fourier_slice_kernels"),  # no DeviceSession
    )


def _load_into(monkeypatch):
    """Run `_load` and store its outcome as the module-level import would."""
    try:
        monkeypatch.setattr(_loader, "_MODULE", _loader._load())
        monkeypatch.setattr(_loader, "_LOAD_ERROR", None)
    except Exception as exc:
        monkeypatch.setattr(_loader, "_LOAD_ERROR", exc)


def test_cpu_only_cache_on_a_gpu_machine_says_to_rebuild(monkeypatch, cpu_only_build):
    """A cache built without a GPU, loaded where one is present, names the fix."""
    monkeypatch.setattr(_loader, "_gpu_present", lambda: True)
    _load_into(monkeypatch)

    assert not _loader.mojo_kernels_available()
    with pytest.raises(_loader._StaleKernelCacheError, match="__mojocache__"):
        _loader.kernels()


def test_cpu_only_cache_without_a_gpu_loads(monkeypatch, cpu_only_build):
    monkeypatch.setattr(_loader, "_gpu_present", lambda: False)
    _load_into(monkeypatch)

    assert _loader.mojo_kernels_available()
    assert _loader.kernels() is sys.modules["fourier_slice_kernels"]


def test_other_load_errors_suggest_installing_mojo(monkeypatch):
    monkeypatch.setattr(
        _loader, "_LOAD_ERROR", ModuleNotFoundError("No module named 'mojo'")
    )
    with pytest.raises(ImportError, match="mojo") as raised:
        _loader.kernels()
    assert not isinstance(raised.value, _loader._StaleKernelCacheError)
    assert "pip install" in str(raised.value)
