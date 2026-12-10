"""Backend selection, and when the auto backend falls back to torch."""

import os
import subprocess
import sys
import textwrap
import threading
import types

import pytest
import torch

import torch_image_interpolation as tii
from torch_image_interpolation import backend, sample_image_2d
from torch_image_interpolation._mojo_backend import _kernels, _mojo_build

requires_mojo = pytest.mark.skipif(
    not tii.mojo_available("cpu"),
    reason="mojo package not installed / kernels failed to compile",
)


@pytest.fixture(autouse=True)
def auto_backend(monkeypatch):
    """Start from the default backend, whatever the environment variable says."""
    monkeypatch.setattr(backend, "_default", "auto")


@pytest.fixture
def fresh_kernels(monkeypatch):
    """Let the kernels load again under the test's fakes; restored afterwards."""
    monkeypatch.setattr(_kernels, "_state", {})
    monkeypatch.setattr(_kernels, "_warned", set())


def _fake_load_extension(monkeypatch, result):
    def load_extension(name, source_dir):
        assert (source_dir / f"{name}.mojo").is_file()
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(_kernels, "load_extension", load_extension)


def _image_and_coordinates():
    g = torch.Generator().manual_seed(0)
    return torch.randn(19, 23, generator=g), torch.rand(50, 2, generator=g) * 18


# ---------------------------------------------------------------------------
# selecting a backend
# ---------------------------------------------------------------------------


def test_use_backend_restores_and_nests():
    assert tii.get_backend() == "auto"
    with tii.use_backend("torch"):
        with tii.use_backend("mojo"):
            assert tii.get_backend() == "mojo"
        assert tii.get_backend() == "torch"
    assert tii.get_backend() == "auto"


def test_set_backend_is_process_wide():
    tii.set_backend("torch")  # the `auto_backend` fixture restores the default
    seen = []
    thread = threading.Thread(target=lambda: seen.append(tii.get_backend()))
    thread.start()
    thread.join()
    assert tii.get_backend() == "torch" and seen == ["torch"]


def test_use_backend_does_not_leak_into_other_threads():
    """Overlapping `with` blocks in two threads used to overwrite one
    process-wide setting, and could leave it changed for good."""
    inside, release, seen = threading.Event(), threading.Event(), []

    def other():
        with tii.use_backend("torch"):
            inside.set()
            release.wait(timeout=10)
            seen.append(tii.get_backend())

    thread = threading.Thread(target=other)
    thread.start()
    assert inside.wait(timeout=10)
    assert tii.get_backend() == "auto"  # the other thread's block is its own
    with tii.use_backend("mojo"):
        release.set()
        thread.join()
        assert tii.get_backend() == "mojo"
    assert seen == ["torch"] and tii.get_backend() == "auto"


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="one of"):
        tii.set_backend("numpy")
    with pytest.raises(ValueError, match="one of"), tii.use_backend("numpy"):
        pass


# ---------------------------------------------------------------------------
# the kernels being unavailable
# ---------------------------------------------------------------------------


def test_missing_mojo_falls_back_silently(monkeypatch, fresh_kernels, recwarn):
    """The normal state of a platform without mojo wheels: no warning."""
    _fake_load_extension(
        monkeypatch, _mojo_build.MojoNotInstalledError("needs mojo and max")
    )
    image, coordinates = _image_and_coordinates()

    assert not tii.mojo_available("cpu")
    samples = sample_image_2d(image, coordinates)

    with tii.use_backend("torch"):
        assert torch.equal(samples, sample_image_2d(image, coordinates))
    assert not recwarn.list
    with tii.use_backend("mojo"), pytest.raises(RuntimeError, match="mojo and max"):
        sample_image_2d(image, coordinates)


def test_broken_kernels_fall_back_with_one_warning(monkeypatch, fresh_kernels):
    """A build or load failure costs the Mojo kernels: say so, once."""
    _fake_load_extension(
        monkeypatch, _mojo_build.MojoLoadError("libstdc++.so.6: GLIBCXX_3.4.30")
    )
    image, coordinates = _image_and_coordinates()

    with pytest.warns(tii.MojoFallbackWarning, match="GLIBCXX_3.4.30") as warned:
        samples = sample_image_2d(image, coordinates)
        sample_image_2d(image, coordinates)

    assert len(warned) == 1
    with tii.use_backend("torch"):
        assert torch.equal(samples, sample_image_2d(image, coordinates))


def test_a_failed_gpu_module_leaves_the_cpu_kernels_alone(monkeypatch, fresh_kernels):
    cpu_module = types.ModuleType("image_interpolation_cpu")

    def load_extension(name, source_dir):
        if name == "image_interpolation_gpu":
            raise _mojo_build.MojoBuildError("no GPU compiler toolchain")
        return cpu_module

    monkeypatch.setattr(_kernels, "load_extension", load_extension)

    assert _kernels.cpu_kernels() is cpu_module
    with pytest.warns(tii.MojoFallbackWarning, match="GPU compiler"):
        assert not _kernels.kernels_available("gpu")
    assert _kernels.kernels_available("cpu")


def test_kernels_loaded_before_a_fork_are_unusable_in_the_child(
    monkeypatch, fresh_kernels
):
    _fake_load_extension(monkeypatch, types.ModuleType("image_interpolation_cpu"))
    assert _kernels.kernels_available("cpu")

    parent = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent + 1)  # "the forked child"

    with pytest.warns(tii.MojoFallbackWarning, match="fork"):
        assert not _kernels.kernels_available("cpu")
    assert isinstance(_kernels.load_error("cpu"), _kernels.MojoForkedError)
    with pytest.raises(_kernels.MojoForkedError, match="spawn"):
        _kernels.cpu_kernels()


def test_importing_the_package_loads_no_mojo():
    code = (
        "import sys\n"
        "import torch_image_interpolation\n"
        "assert 'mojo' not in sys.modules\n"
        "assert 'image_interpolation_cpu' not in sys.modules\n"
        "assert 'image_interpolation_gpu' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------
# child processes
# ---------------------------------------------------------------------------


def _run(code, tmp_path, **kwargs):
    """Run ``code`` as a script file, so that its functions can be pickled."""
    script = tmp_path / "script.py"
    script.write_text(textwrap.dedent(code))
    return subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=300,
        **kwargs,
    )


@requires_mojo
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_after_use_falls_back_to_torch_with_a_warning(tmp_path):
    """A parallel kernel call (more than 2048 samples) in a child forked after
    the kernels were loaded used to hang forever: the Mojo runtime's threads
    don't survive the fork. That is every DataLoader worker on Linux."""
    result = _run(
        """
        import multiprocessing, warnings
        import torch
        import torch_image_interpolation as tii

        def work(_):
            image = torch.ones(32, 32, 32)
            coordinates = torch.rand(100_000, 3) * 31
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                samples = tii.sample_image_3d(image, coordinates)
            with tii.use_backend("torch"):
                expected = tii.sample_image_3d(image, coordinates)
            return (
                tii.mojo_available("cpu"),
                torch.equal(samples, expected),
                [
                    str(w.message)
                    for w in caught
                    if w.category is tii.MojoFallbackWarning
                ],
            )

        if __name__ == "__main__":
            tii.set_backend("auto")  # whatever the environment variable says
            assert tii.mojo_available("cpu")  # loads the kernels in the parent
            with multiprocessing.get_context("fork").Pool(1) as pool:
                ((available, equal, messages),) = pool.map_async(work, [0]).get(120)
            assert not available and equal, (available, equal)
            assert len(messages) == 1 and "fork" in messages[0], messages
            print("ok")
        """,
        tmp_path,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr


@requires_mojo
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_before_first_use_runs_the_kernels(tmp_path):
    result = _run(
        """
        import multiprocessing, warnings
        import torch
        import torch_image_interpolation as tii

        def work(_):
            warnings.simplefilter("error")
            with tii.use_backend("mojo"):
                tii.sample_image_3d(torch.ones(32, 32, 32), torch.rand(100_000, 3))
            return tii.mojo_available("cpu")

        if __name__ == "__main__":
            with multiprocessing.get_context("fork").Pool(1) as pool:
                assert pool.map_async(work, [0]).get(timeout=240) == [True]
            print("ok")
        """,
        tmp_path,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr


@requires_mojo
@pytest.mark.skipif(os.name == "nt", reason="POSIX PATH lookup")
def test_child_pythons_start_when_another_python3_is_first_on_path(tmp_path):
    """Loading the Mojo runtime pointed PYTHONEXECUTABLE at the first python3 on
    PATH. Run by its absolute path (a venv that isn't activated, a Jupyter
    kernel, a job script), every child Python then started as that other one."""
    other = tmp_path / "python3"
    other.write_text("#!/bin/sh\nexit 97\n")
    other.chmod(0o755)
    result = _run(
        """
        import multiprocessing, subprocess, sys
        import torch
        import torch_image_interpolation as tii

        def prefix(_):
            import torch_image_interpolation
            return sys.prefix

        if __name__ == "__main__":
            with tii.use_backend("mojo"):  # loads the Mojo runtime
                tii.sample_image_2d(torch.ones(8, 8), torch.rand(4, 2))
            child = subprocess.run(
                [sys.executable, "-c", "import sys; print(sys.prefix)"],
                capture_output=True, text=True,
            )
            assert child.returncode == 0, child.stderr
            assert child.stdout.strip() == sys.prefix, (child.stdout, sys.prefix)
            with multiprocessing.get_context("spawn").Pool(1) as pool:
                assert pool.map_async(prefix, [0]).get(timeout=120) == [sys.prefix]
            print("ok")
        """,
        tmp_path,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr
