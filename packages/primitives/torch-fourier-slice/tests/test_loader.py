"""Tests for this package's Mojo kernel loader: what it reports, and when it can't
be used.

The build step is faked, so these run on any machine, with or without Mojo or a
GPU. The loading itself (caching, failures, fork) is ``KernelLoader``'s, tested
in teamtomo-mojo-utils.
"""

import subprocess
import sys
import types

import pytest
import teamtomo_mojo_utils
from teamtomo_mojo_utils import build

from torch_fourier_slice._backend import _loader


@pytest.fixture
def fresh_load(monkeypatch):
    """Let the kernels load again under the test's fakes, and restore the state."""
    monkeypatch.setattr(_loader.KERNELS, "_state", {})


def _fake_load_extension(monkeypatch, result, gpu_result=None):
    """Fake the build: the CPU module gives ``result``, the GPU module
    ``gpu_result`` (the same as the CPU one if not given)."""

    def load_extension(name, source_dir, include_dirs=()):
        assert name in ("fourier_slice_cpu", "fourier_slice_gpu")
        assert (source_dir / f"{name}.mojo").is_file()
        assert teamtomo_mojo_utils.MOJO_INCLUDE_DIR in include_dirs
        outcome = result
        if name == "fourier_slice_gpu" and gpu_result is not None:
            outcome = gpu_result
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(build, "load_extension", load_extension)


def test_loaded_kernels_are_returned_and_cached(monkeypatch, fresh_load):
    cpu = types.ModuleType("fourier_slice_cpu")
    gpu = types.ModuleType("fourier_slice_gpu")
    _fake_load_extension(monkeypatch, cpu, gpu)

    assert _loader.mojo_kernels_available()
    assert _loader.mojo_kernels_available("mps")
    assert _loader.load_error() is None
    assert _loader.cpu_kernels() is cpu
    assert _loader.gpu_kernels() is gpu
    _fake_load_extension(monkeypatch, RuntimeError("must not load twice"))
    assert _loader.cpu_kernels() is cpu
    assert _loader.gpu_kernels() is gpu


def test_a_failed_gpu_build_leaves_the_cpu_kernels(monkeypatch, fresh_load):
    """A broken GPU compiler (e.g. no Metal Toolchain) must not cost the CPU
    kernels: the two are separate builds."""
    cpu = types.ModuleType("fourier_slice_cpu")
    error = teamtomo_mojo_utils.MojoBuildError(
        "Metal Compiler failed to compile metallib"
    )
    _fake_load_extension(monkeypatch, cpu, error)

    assert _loader.mojo_kernels_available("cpu")
    assert not _loader.mojo_kernels_available("cuda")
    assert not _loader.mojo_kernels_available("mps")
    assert _loader.load_error("gpu") is error
    assert _loader.cpu_kernels() is cpu
    with pytest.raises(ImportError) as raised:
        _loader.gpu_kernels()
    assert raised.value is error


def test_the_gpu_kernels_are_only_built_when_asked_for(monkeypatch, fresh_load):
    """A CPU-only machine never pays for (or warns about) the GPU build."""
    _fake_load_extension(
        monkeypatch,
        types.ModuleType("fourier_slice_cpu"),
        AssertionError("the GPU module must not be built"),
    )

    assert _loader.mojo_kernels_available()
    _loader.cpu_kernels()
    assert "gpu" not in _loader.KERNELS._state


def test_importing_the_package_does_not_load_the_kernels():
    """The build (tens of seconds on first use) and the Mojo runtime's threads
    are only paid for by code that computes something."""
    code = (
        "import sys\n"
        "import torch_fourier_slice\n"
        "from torch_fourier_slice._backend import _loader\n"
        "assert not _loader.KERNELS._state\n"
        "assert 'fourier_slice_cpu' not in sys.modules\n"
        "assert 'fourier_slice_gpu' not in sys.modules\n"
        "assert 'mojo' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_without_teamtomo_mojo_utils_the_torch_backend_runs_silently():
    """Where mojo has no wheels (Windows, Intel macOS, old glibc) neither it nor
    teamtomo-mojo-utils is installed: the package imports, reports the kernels
    as not installed, and runs on torch without a warning."""
    code = """
import sys, warnings
sys.modules["teamtomo_mojo_utils"] = None  # as if not installed
warnings.simplefilter("error")
import torch
import torch_fourier_slice as tfs
from torch_fourier_slice._backend import _loader

assert _loader.KERNELS is None
assert not tfs.mojo_kernels_available()
assert not tfs.mojo_kernels_available("mps")
assert isinstance(_loader.load_error("gpu"), _loader.MojoNotInstalledError)
volume = torch.randn(8, 8, 8)
rotations = torch.eye(3)[None]
projections = tfs.project_3d_to_2d(volume, rotations)
with tfs.use_backend("torch"):
    assert torch.equal(projections, tfs.project_3d_to_2d(volume, rotations))
try:
    with tfs.use_backend("mojo"):
        tfs.project_3d_to_2d(volume, rotations)
except RuntimeError as error:
    assert "mojo and max" in str(error), error
else:
    raise AssertionError("the mojo backend must raise")
print("ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr
