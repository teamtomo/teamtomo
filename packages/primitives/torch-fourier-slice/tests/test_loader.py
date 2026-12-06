"""Tests for the Mojo kernel loader: what it reports, and when it can't be used.

The kernels module and the build step are faked, so these run on any machine,
with or without Mojo or a GPU.
"""

import os
import subprocess
import sys
import types

import pytest

from torch_fourier_slice._backend import _loader, _mojo_build


@pytest.fixture
def fresh_load(monkeypatch):
    """Let `_load` run again under the test's fakes, and restore the real state."""
    monkeypatch.setattr(_loader, "_state", None)


def _fake_load_extension(monkeypatch, result):
    def load_extension(name, source_dir):
        assert name == "fourier_slice_kernels"
        assert (source_dir / "fourier_slice_kernels.mojo").is_file()
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(_loader, "load_extension", load_extension)


def test_loaded_kernels_are_returned_and_cached(monkeypatch, fresh_load):
    module = types.ModuleType("fourier_slice_kernels")
    _fake_load_extension(monkeypatch, module)

    assert _loader.mojo_kernels_available()
    assert _loader.load_error() is None
    assert _loader.kernels() is module
    _fake_load_extension(monkeypatch, RuntimeError("must not load twice"))
    assert _loader.kernels() is module


@pytest.mark.parametrize(
    "error",
    [
        _mojo_build.MojoNotInstalledError("the Mojo kernels need mojo and max"),
        _mojo_build.MojoBuildError("compiling fourier_slice_kernels.mojo failed"),
        _mojo_build.MojoLoadError("the compiled Mojo kernels failed to load"),
    ],
)
def test_every_failure_is_an_import_error_that_is_kept(monkeypatch, fresh_load, error):
    _fake_load_extension(monkeypatch, error)

    assert not _loader.mojo_kernels_available()
    assert _loader.load_error() is error
    with pytest.raises(ImportError) as raised:
        _loader.kernels()
    assert raised.value is error


def test_other_toolchain_errors_become_build_errors(monkeypatch, fresh_load):
    """A non-ImportError (e.g. a broken mojo toolchain) is reported like one,
    so that torch_fourier_slice falls back instead of crashing."""
    toolchain_error = RuntimeError("error: Could not find `mojo` executable")
    _fake_load_extension(monkeypatch, toolchain_error)

    assert not _loader.mojo_kernels_available()
    with pytest.raises(_mojo_build.MojoBuildError, match="mojo` executable") as raised:
        _loader.kernels()
    assert raised.value.__cause__ is toolchain_error


def test_kernels_loaded_before_a_fork_are_unusable_in_the_child(
    monkeypatch, fresh_load
):
    """The Mojo runtime's threads don't survive fork(): a kernel call in the
    child would hang, so the loader refuses instead."""
    _fake_load_extension(monkeypatch, types.ModuleType("fourier_slice_kernels"))
    assert _loader.mojo_kernels_available()

    parent = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent + 1)  # "the forked child"

    assert not _loader.mojo_kernels_available()
    assert isinstance(_loader.load_error(), _loader.MojoForkedError)
    with pytest.raises(_loader.MojoForkedError, match="spawn"):
        _loader.kernels()


def test_a_failed_load_stays_the_same_failure_in_a_forked_child(
    monkeypatch, fresh_load
):
    error = _mojo_build.MojoNotInstalledError("no mojo")
    _fake_load_extension(monkeypatch, error)
    assert _loader.load_error() is error

    parent = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent + 1)

    assert _loader.load_error() is error


def test_gpu_kernels_are_reported_by_the_build(monkeypatch, fresh_load):
    module = types.ModuleType("fourier_slice_kernels")  # no DeviceSession
    _fake_load_extension(monkeypatch, module)
    assert not _loader.gpu_kernels_available()

    module.DeviceSession = object
    assert _loader.gpu_kernels_available()


def test_importing_the_package_does_not_load_the_kernels():
    """The build (tens of seconds on first use) and the Mojo runtime's threads
    are only paid for by code that computes something."""
    code = (
        "import sys\n"
        "import torch_fourier_slice\n"
        "from torch_fourier_slice._backend import _loader\n"
        "assert _loader._state is None\n"
        "assert 'fourier_slice_kernels' not in sys.modules\n"
        "assert 'mojo' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
