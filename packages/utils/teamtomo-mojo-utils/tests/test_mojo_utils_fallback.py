"""Tests for the fallback warning: each cause, its fix, and when it is shown.

Errors and platforms are simulated, so these run on any machine.
"""

import importlib.metadata
import os
import pathlib
import platform
import warnings

import pytest

from teamtomo_mojo_utils import (
    MojoBuildError,
    MojoCacheError,
    MojoFallbackError,
    MojoFallbackWarning,
    MojoForkedError,
    MojoLoadError,
    MojoNotInstalledError,
    fallback,
    report_fallback,
    report_slow_call,
)
from teamtomo_mojo_utils.fallback import Platform, diagnose, fallback_message

PKG = "torch-example"
LINUX = Platform("Linux", "x86_64", glibc=(2, 35))
APPLE_SILICON = Platform("Darwin", "arm64", macos=(15, 6))
_DETECT_PLATFORM = fallback.detect_platform
NOT_INSTALLED = MojoNotInstalledError("the Mojo kernels need the mojo and max packages")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """No warnings given yet, no environment variables, a supported platform."""
    monkeypatch.setattr(fallback, "_warned", set())
    monkeypatch.delenv(fallback.QUIET_ENV, raising=False)
    monkeypatch.delenv(fallback.STRICT_ENV, raising=False)
    monkeypatch.setattr(fallback, "detect_platform", lambda: LINUX)


def _message(error, here=LINUX, kind="cpu", **kwargs):
    return fallback_message(PKG, kind, error, here=here, **kwargs)


# ---------------------------------------------------------------------------
# the frame
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_message_names_the_package_and_kind(kind):
    message = _message(MojoBuildError("error: boom"), kind=kind)

    assert f"teamtomo: {PKG} is running WITHOUT its Mojo kernels" in message
    assert f"the Mojo {kind.upper()} kernels can't be used" in message
    assert f"{PKG} is using its pure-torch backend instead" in message
    for line in ("Why: ", "Fix: ", "export TEAMTOMO_MOJO_QUIET=1"):
        assert line in message
    assert "export TEAMTOMO_MOJO_STRICT=1" in message
    assert "Underlying error: MojoBuildError: error: boom" in message


def test_underlying_error_keeps_only_the_last_lines():
    error = MojoBuildError("\n".join(f"line {i}" for i in range(100)))

    message = _message(error)

    assert "line 99" in message and "line 92" in message
    assert "line 91" not in message


# ---------------------------------------------------------------------------
# 1. platforms Mojo can't run on
# ---------------------------------------------------------------------------


def test_old_glibc_leads_with_the_tested_container_recipe():
    here = Platform("Linux", "x86_64", glibc=(2, 28))
    diagnosis = diagnose(PKG, "gpu", NOT_INSTALLED, here=here)
    message = _message(NOT_INSTALLED, here=here, kind="gpu")

    assert diagnosis.cause == "old-glibc"
    assert "glibc 2.28" in message and "glibc 2.34 or newer" in message
    assert "Rocky / RHEL / CentOS 8" in message
    assert "apptainer exec --nv docker://gcc:13" in message
    assert "docker run --gpus all -it gcc:13" in message
    assert "python:3.12-bookworm" in message
    assert f"pip install {PKG}" in message
    assert message.index("gcc:13") < message.index("python:3.12-bookworm")


def test_old_glibc_seen_at_load_time():
    here = Platform("Linux", "x86_64", glibc=(2, 28))
    error = MojoLoadError("version `GLIBC_2.34' not found")

    assert diagnose(PKG, "cpu", error, here=here).cause == "old-glibc"


def test_windows_points_to_wsl2():
    here = Platform("Windows", "amd64")
    message = _message(NOT_INSTALLED, here=here)

    assert diagnose(PKG, "cpu", NOT_INSTALLED, here=here).cause == "windows"
    assert "doesn't run natively on Windows" in message
    assert "WSL2 with Ubuntu 22.04 or newer" in message
    assert "on Windows itself, not inside WSL" in message


def test_intel_mac_says_there_is_no_native_route():
    here = Platform("Darwin", "x86_64", macos=(13, 6))
    message = _message(NOT_INSTALLED, here=here)

    assert diagnose(PKG, "cpu", NOT_INSTALLED, here=here).cause == "intel-mac"
    assert "Intel CPU" in message
    assert "no way to run the Mojo kernels natively on an Intel Mac" in message
    assert "CPU kernels only, never the GPU ones" in message


def test_rosetta_python_on_apple_silicon():
    here = Platform("Darwin", "x86_64", macos=(15, 1), rosetta=True)
    message = _message(NOT_INSTALLED, here=here)

    assert diagnose(PKG, "cpu", NOT_INSTALLED, here=here).cause == "rosetta"
    assert "native arm64 Python" in message


def test_old_macos():
    here = Platform("Darwin", "arm64", macos=(14, 7))

    assert diagnose(PKG, "cpu", NOT_INSTALLED, here=here).cause == "old-macos"
    assert "macOS 15 (Sequoia) or newer" in _message(NOT_INSTALLED, here=here)


@pytest.mark.parametrize(
    ("here", "cause"),
    [
        (Platform("Linux", "x86_64", glibc=None), "no-glibc"),
        (Platform("Linux", "ppc64le", glibc=(2, 35)), "unsupported-cpu"),
        (Platform("FreeBSD", "amd64"), "unsupported-os"),
    ],
)
def test_other_unsupported_platforms(here, cause):
    assert diagnose(PKG, "cpu", NOT_INSTALLED, here=here).cause == cause


def test_this_platform_is_detected():
    here = _DETECT_PLATFORM()  # the real one, not the fixture's

    assert here.system == platform.system()
    if here.system == "Linux":
        assert here.glibc is None or here.glibc >= (2, 0)
    if here.system == "Darwin":
        assert here.macos and here.macos[0] >= 11
    assert "glibc 2.28" in Platform("Linux", "x86_64", glibc=(2, 28)).describe()
    assert APPLE_SILICON.describe() == "macOS 15.6 arm64"


# ---------------------------------------------------------------------------
# 2. a supported platform without the packages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("here", [LINUX, APPLE_SILICON])
def test_missing_packages_on_a_supported_platform(here):
    message = _message(NOT_INSTALLED, here=here)

    assert diagnose(PKG, "cpu", NOT_INSTALLED, here=here).cause == "not-installed"
    requirements = " ".join(f"'{r}'" for r in fallback._requirements(PKG))
    assert f"pip install {requirements}" in message
    assert f"uv add {requirements}" in message


# ---------------------------------------------------------------------------
# 3. - 8. the other causes
# ---------------------------------------------------------------------------


def test_compiler_failure_checks_versions_and_clears_the_cache(tmp_path):
    caches = [tmp_path / "__mojocache__", tmp_path / "user-cache"]
    error = MojoBuildError("compiling x.mojo with mojo failed:\nerror: oops")
    message = _message(error, cache_dirs=caches)

    assert diagnose(PKG, "cpu", error).cause == "build-failed"
    assert "pip show mojo max" in message
    assert f"rm -rf '{caches[0]}' '{caches[1]}'" in message
    assert "https://github.com/teamtomo/teamtomo/issues" in message


def test_unknown_gpu_architecture_names_the_gpu_and_the_supported_ones():
    error = MojoBuildError(
        "compiling x_gpu.mojo with mojo failed:\nUnknown GPU architecture detected"
    )
    gpu = "Tesla V100-SXM2-32GB (sm_70)"
    message = _message(error, kind="gpu", gpu=gpu)

    assert diagnose(PKG, "gpu", error, gpu=gpu).cause == "no-gpu-target"
    assert f"no GPU code generation for this GPU:\n  {gpu}." in message
    for supported in ("H100", "A100", "MI300X", "M1 to M5", "RTX 20xx"):
        assert supported in message
    assert "keep the tensors on the CPU" in message


def test_missing_metal_toolchain_on_macos():
    error = MojoBuildError("Metal Compiler failed to compile metallib")
    message = _message(error, here=APPLE_SILICON, kind="gpu")

    assert diagnose(PKG, "gpu", error, here=APPLE_SILICON).cause == "metal-toolchain"
    assert "xcodebuild -downloadComponent MetalToolchain" in message


def test_ptxas_failure_points_at_the_driver():
    error = MojoBuildError("error: ptxas fatal: Unsupported .version 9.0")

    assert diagnose(PKG, "gpu", error).cause == "ptxas"
    assert "MODULAR_NVPTX_COMPILER_PATH" in _message(error, kind="gpu")


def test_libstdcxx_from_conda():
    error = MojoLoadError(
        "/opt/conda/lib/libstdc++.so.6: version `GLIBCXX_3.4.30' not found"
    )
    message = _message(error)

    assert diagnose(PKG, "cpu", error).cause == "libstdcxx"
    assert "import torch before numpy" in message
    assert "conda install -c conda-forge 'libstdcxx-ng>=12'" in message
    assert "clean venv / uv environment" in message


def test_forked_process():
    message = _message(MojoForkedError())

    assert diagnose(PKG, "cpu", MojoForkedError()).cause == "forked"
    assert "multiprocessing_context='spawn'" in message
    assert "multiprocessing.set_start_method('spawn')" in message


def test_cache_not_writable():
    error = MojoCacheError("no writable directory to cache the compiled kernels in")
    message = _message(error, cache_dirs=[pathlib.Path("/read/only")])

    assert diagnose(PKG, "cpu", error).cause == "cache-not-writable"
    assert "/read/only" in message
    assert 'export TEAMTOMO_MOJO_CACHE_DIR="$TMPDIR/teamtomo-mojo"' in message


def test_anything_else_shows_the_error_and_asks_for_an_issue():
    error = ImportError("something nobody expected")
    message = _message(error)

    assert diagnose(PKG, "cpu", error).cause == "unknown"
    assert "something nobody expected" in message
    assert "open an issue at https://github.com/teamtomo/teamtomo/issues" in message


def test_the_cause_of_a_wrapped_error_is_classified():
    error = MojoBuildError("the Mojo gpu kernels failed to build or load: x")
    error.__cause__ = RuntimeError("Unknown GPU architecture detected")

    assert diagnose(PKG, "gpu", error, gpu="X").cause == "no-gpu-target"


# ---------------------------------------------------------------------------
# when it is shown
# ---------------------------------------------------------------------------


def test_warns_once_per_package_kind_and_process(monkeypatch):
    error = MojoBuildError("error: boom")
    with pytest.warns(MojoFallbackWarning) as warned:
        for _ in range(3):
            report_fallback(PKG, "cpu", error)
            report_fallback(PKG, "gpu", error)
            report_fallback("torch-other", "cpu", error)
    assert len(warned) == 3

    parent = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent + 1)  # a forked child
    with pytest.warns(MojoFallbackWarning):
        report_fallback(PKG, "cpu", error)


@pytest.mark.parametrize("value", ["1", "true", "yes"])
def test_quiet_silences_it(monkeypatch, value):
    monkeypatch.setenv(fallback.QUIET_ENV, value)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report_fallback(PKG, "cpu", NOT_INSTALLED)
        report_slow_call(PKG, "dtype", "the dtype is float64", "Cast it.")


@pytest.mark.parametrize("value", ["", "0", "false"])
def test_quiet_off_values_still_warn(monkeypatch, value):
    monkeypatch.setenv(fallback.QUIET_ENV, value)
    with pytest.warns(MojoFallbackWarning):
        report_fallback(PKG, "cpu", NOT_INSTALLED)


def test_strict_raises_instead_every_time(monkeypatch):
    monkeypatch.setenv(fallback.STRICT_ENV, "1")
    monkeypatch.setenv(fallback.QUIET_ENV, "1")  # strict wins
    for _ in range(2):
        with pytest.raises(MojoFallbackError, match="WITHOUT its Mojo kernels") as e:
            report_fallback(PKG, "cpu", NOT_INSTALLED)
        assert e.value.__cause__ is NOT_INSTALLED
    with pytest.raises(MojoFallbackError, match="float64"):
        report_slow_call(PKG, "dtype", "the dtype is float64", "Cast it.")


def test_slow_calls_warn_once_per_reason():
    with pytest.warns(MojoFallbackWarning) as warned:
        for _ in range(3):
            report_slow_call(PKG, "dtype", "the dtype is float64", "Cast it.")
            report_slow_call(PKG, "torch.func", "torch.func is active", "Don't.")
    assert len(warned) == 2
    message = str(warned[0].message)
    assert PKG in message and "the dtype is float64" in message
    assert "Cast it." in message and fallback.QUIET_ENV in message


UTILS_METADATA = ["mojo ==9.8.7 ; sys_platform == 'linux'"]


@pytest.mark.parametrize(
    ("package_metadata", "expected"),
    [
        (["torch", "max >=9.8 ; sys_platform == 'linux'"], ("mojo==9.8.7", "max>=9.8")),
        (["pandas", "mojo ==9.8.6"], ("mojo==9.8.6",)),
        (None, ("mojo==9.8.7",)),
    ],
    ids=["gpu-package", "own-mojo-pin", "no-metadata"],
)
def test_requirements_come_from_the_package_metadata(
    monkeypatch, package_metadata, expected
):
    def requires(name):
        if name == "teamtomo-mojo-utils":
            return UTILS_METADATA
        if package_metadata is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return package_metadata

    monkeypatch.setattr(importlib.metadata, "requires", requires)
    assert fallback._requirements(PKG) == expected
