"""Tests for the experimental Mojo kernel loader's error reporting.

The kernels module, the ``mojo`` package and the GPU check are faked, so these
run on any machine, with or without Mojo or a GPU.
"""

import sys
import types

import pytest

from torch_fourier_slice.experimental._backend import _loader


@pytest.fixture
def fresh_load(monkeypatch):
    """Let `_load` run again under the test's fakes, and forget it afterwards."""
    _loader._load.cache_clear()
    yield
    _loader._load.cache_clear()  # the next call reloads for real


@pytest.fixture
def cpu_only_build(monkeypatch, fresh_load):
    """Make the loader import a kernels build without GPU entry points."""
    mojo = types.ModuleType("mojo")
    mojo.importer = types.ModuleType("mojo.importer")
    monkeypatch.setitem(sys.modules, "mojo", mojo)
    monkeypatch.setitem(sys.modules, "mojo.importer", mojo.importer)
    monkeypatch.setitem(
        sys.modules,
        "fourier_slice_kernels",
        types.ModuleType("fourier_slice_kernels"),  # no DeviceSession
    )


def test_cpu_only_cache_on_a_gpu_machine_says_to_rebuild(monkeypatch, cpu_only_build):
    """A cache built without a GPU, loaded where one is present, names the fix."""
    monkeypatch.setattr(_loader, "_gpu_present", lambda: True)

    assert not _loader.mojo_kernels_available()
    with pytest.raises(_loader._StaleKernelCacheError, match="__mojocache__") as raised:
        _loader.kernels()
    # not an ImportError, so importing torch_fourier_slice.experimental raises it
    # instead of falling back to the torch reference
    assert not isinstance(raised.value, ImportError)


def test_cpu_only_cache_without_a_gpu_loads(monkeypatch, cpu_only_build):
    monkeypatch.setattr(_loader, "_gpu_present", lambda: False)

    assert _loader.mojo_kernels_available()
    assert _loader.kernels() is sys.modules["fourier_slice_kernels"]


def test_missing_mojo_says_which_platforms_install_it(monkeypatch, fresh_load):
    monkeypatch.setitem(sys.modules, "mojo.importer", None)  # import fails

    assert not _loader.mojo_kernels_available()
    with pytest.raises(ImportError, match="mojo and max") as raised:
        _loader.kernels()
    assert isinstance(raised.value.__cause__, ModuleNotFoundError)


def test_other_build_errors_fall_back(monkeypatch, fresh_load):
    """A non-ImportError (e.g. a broken mojo toolchain) becomes an ImportError,
    which torch_fourier_slice.experimental falls back on."""
    toolchain_error = RuntimeError("error: Could not find `mojo` executable")

    def _broken_toolchain():
        raise toolchain_error

    monkeypatch.setattr(_loader, "_import_kernels", _broken_toolchain)

    assert not _loader.mojo_kernels_available()
    with pytest.raises(ImportError, match="mojo` executable") as raised:
        _loader.kernels()
    assert raised.value.__cause__ is toolchain_error
