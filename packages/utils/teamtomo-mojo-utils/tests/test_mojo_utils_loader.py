"""Tests for ``KernelLoader``: what it reports, and when the kernels can't be used.

The build step is faked, so these run on any machine, with or without Mojo or a
GPU.
"""

import os
import threading
import types

import pytest

from teamtomo_mojo_utils import (
    MOJO_INCLUDE_DIR,
    KernelLoader,
    MojoBuildError,
    MojoFallbackWarning,
    MojoForkedError,
    MojoLoadError,
    MojoNotInstalledError,
    build,
    fallback,
)

NAMES = {"cpu": "pkg_cpu", "gpu": "pkg_gpu"}


@pytest.fixture
def loader(tmp_path):
    for name in NAMES.values():
        (tmp_path / f"{name}.mojo").write_text("")
    return KernelLoader(tmp_path, NAMES, package="pkg")


def _fake_load_extension(monkeypatch, result, gpu_result=None):
    """Fake the build: the CPU module gives ``result``, the GPU module
    ``gpu_result`` (the same as the CPU one if not given). Returns the calls."""
    calls = []

    def load_extension(name, source_dir, include_dirs=()):
        calls.append((name, source_dir, tuple(include_dirs)))
        outcome = result
        if name == NAMES["gpu"] and gpu_result is not None:
            outcome = gpu_result
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(build, "load_extension", load_extension)
    return calls


def test_builds_the_named_module_with_the_shared_mojo_sources(monkeypatch, loader):
    cpu = types.ModuleType("pkg_cpu")
    calls = _fake_load_extension(monkeypatch, cpu)

    assert loader.kernels("cpu") is cpu
    assert calls == [("pkg_cpu", loader.source_dir, (MOJO_INCLUDE_DIR,))]


def test_loaded_kernels_are_returned_and_cached(monkeypatch, loader):
    cpu = types.ModuleType("pkg_cpu")
    gpu = types.ModuleType("pkg_gpu")
    _fake_load_extension(monkeypatch, cpu, gpu)

    assert loader.load_error("cpu") is None
    assert loader.load_error("gpu") is None
    assert loader.kernels("cpu") is cpu
    assert loader.kernels("gpu") is gpu
    _fake_load_extension(monkeypatch, RuntimeError("must not load twice"))
    assert loader.kernels("cpu") is cpu
    assert loader.kernels("gpu") is gpu


def test_a_failed_gpu_build_leaves_the_cpu_kernels(monkeypatch, loader):
    cpu = types.ModuleType("pkg_cpu")
    error = MojoBuildError("Metal Compiler failed to compile metallib")
    _fake_load_extension(monkeypatch, cpu, error)

    assert loader.load_error("cpu") is None
    assert loader.load_error("gpu") is error
    assert loader.kernels("cpu") is cpu
    with pytest.raises(ImportError) as raised:
        loader.kernels("gpu")
    assert raised.value is error


def test_nothing_is_built_until_asked_for(monkeypatch, loader):
    _fake_load_extension(
        monkeypatch,
        types.ModuleType("pkg_cpu"),
        AssertionError("the GPU module must not be built"),
    )
    assert not loader._state
    loader.kernels("cpu")
    assert "gpu" not in loader._state


@pytest.mark.parametrize(
    "error",
    [
        MojoNotInstalledError("the Mojo kernels need mojo and max"),
        MojoBuildError("compiling pkg_cpu.mojo failed"),
        MojoLoadError("the compiled Mojo kernels failed to load"),
    ],
)
def test_every_failure_is_an_import_error_that_is_kept(monkeypatch, loader, error):
    _fake_load_extension(monkeypatch, error)

    assert loader.load_error("cpu") is error
    with pytest.raises(ImportError) as raised:
        loader.kernels("cpu")
    assert raised.value is error


def test_other_toolchain_errors_become_build_errors(monkeypatch, loader):
    """A non-ImportError (e.g. a broken mojo toolchain) is reported like one,
    so that the package falls back instead of crashing."""
    toolchain_error = RuntimeError("error: Could not find `mojo` executable")
    _fake_load_extension(monkeypatch, toolchain_error)

    assert isinstance(loader.load_error("cpu"), MojoBuildError)
    with pytest.raises(MojoBuildError, match="mojo` executable") as raised:
        loader.kernels("cpu")
    assert raised.value.__cause__ is toolchain_error


def test_kernels_loaded_before_a_fork_are_unusable_in_the_child(monkeypatch, loader):
    """The Mojo runtime's threads don't survive fork(): a kernel call in the
    child would hang, so the loader refuses instead."""
    _fake_load_extension(monkeypatch, types.ModuleType("pkg_cpu"))
    assert loader.load_error("cpu") is None

    parent = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent + 1)  # "the forked child"

    assert isinstance(loader.load_error("cpu"), MojoForkedError)
    with pytest.raises(MojoForkedError, match="spawn"):
        loader.kernels("cpu")


def test_a_failed_load_stays_the_same_failure_in_a_forked_child(monkeypatch, loader):
    error = MojoNotInstalledError("no mojo")
    _fake_load_extension(monkeypatch, error)
    assert loader.load_error("cpu") is error

    parent = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent + 1)

    assert loader.load_error("cpu") is error


def test_concurrent_first_uses_load_once(monkeypatch, loader):
    cpu = types.ModuleType("pkg_cpu")
    calls = _fake_load_extension(monkeypatch, cpu)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(loader.kernels("cpu")))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [cpu] * 8
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# device sessions
# ---------------------------------------------------------------------------


class _DummySession:
    """Stands in for the Mojo ``DeviceSession``: records the device it is for."""

    def __init__(self, device_id=0):
        self.device_id = device_id


def test_one_session_per_device_index(monkeypatch, loader):
    _fake_load_extension(
        monkeypatch,
        types.ModuleType("pkg_cpu"),
        types.SimpleNamespace(DeviceSession=_DummySession),
    )
    sessions = {index: loader.device_session(index) for index in (0, 1, 3)}
    for index, session in sessions.items():
        assert session.device_id == index
        # cached: one session (one DeviceContext) per device for the process
        assert loader.device_session(index) is session
    assert len({id(session) for session in sessions.values()}) == 3


def test_no_session_without_the_gpu_kernels(monkeypatch, loader):
    error = MojoBuildError("no GPU compiler toolchain")
    _fake_load_extension(monkeypatch, types.ModuleType("pkg_cpu"), error)

    with pytest.raises(ImportError) as raised:
        loader.device_session(0)
    assert raised.value is error


# ---------------------------------------------------------------------------
# the fallback warning (the messages are tested in test_mojo_utils_fallback.py)
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_warnings(monkeypatch):
    monkeypatch.setattr(fallback, "_warned", set())
    monkeypatch.delenv(fallback.QUIET_ENV, raising=False)
    monkeypatch.delenv(fallback.STRICT_ENV, raising=False)


def test_fallback_warns_once_per_kind_and_process(monkeypatch, loader, fresh_warnings):
    error = MojoLoadError("libstdc++.so.6: GLIBCXX_3.4.30")
    with pytest.warns(MojoFallbackWarning) as warned:
        loader.report_fallback("cpu", error)
        loader.report_fallback("cpu", error)
        loader.report_fallback("gpu", error)
    assert len(warned) == 2
    assert "Mojo CPU kernels" in str(warned[0].message)
    assert "Mojo GPU kernels" in str(warned[1].message)
    assert all("pkg is running WITHOUT" in str(w.message) for w in warned)

    parent = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent + 1)
    with pytest.warns(MojoFallbackWarning):
        loader.report_fallback("cpu", error)


def test_a_missing_mojo_package_is_warned_about(loader, fresh_warnings):
    with pytest.warns(MojoFallbackWarning, match="pkg is running WITHOUT"):
        loader.report_fallback("cpu", MojoNotInstalledError("needs mojo and max"))


def test_build_failures_name_the_cache_to_clear(loader, fresh_warnings):
    with pytest.warns(MojoFallbackWarning) as warned:
        loader.report_fallback("cpu", MojoBuildError("error: boom"))
    for directory in build.cache_dirs("pkg_cpu", loader.source_dir):
        assert str(directory) in str(warned[0].message)


def test_fallback_warning_points_at_the_caller(loader, fresh_warnings):
    def public_function():
        loader.report_fallback("cpu", MojoBuildError("x"), stacklevel=2)

    with pytest.warns(MojoFallbackWarning) as warned:
        public_function()  # the warning should point at this line
    assert warned[0].filename == __file__
    assert warned[0].lineno == public_function.__code__.co_firstlineno + 4
