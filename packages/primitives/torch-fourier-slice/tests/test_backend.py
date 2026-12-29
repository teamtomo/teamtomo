"""Backend selection: auto / reference / mojo, and when auto falls back to torch."""

import inspect
import os
import subprocess
import sys
import textwrap
import threading
import warnings

import pytest
import torch
from _ops import requires_mojo
from teamtomo_mojo_utils import (
    MojoBuildError,
    MojoLoadError,
    MojoNotInstalledError,
    fallback,
)

import torch_fourier_slice as tfs
from torch_fourier_slice import (
    backend,
    reference,
)
from torch_fourier_slice._backend import _loader


def _volume_rfft_and_rotations():
    g = torch.Generator().manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(3, 3, 3, generator=g))
    return torch.fft.rfftn(torch.randn(12, 12, 12, generator=g)), q


@pytest.fixture(autouse=True)
def auto_backend(monkeypatch):
    """Start from the default backend, whatever the environment variables say,
    with no fallback warned about yet."""
    monkeypatch.setattr(backend, "_default", "auto")
    monkeypatch.setattr(fallback, "_warned", set())
    monkeypatch.delenv(fallback.QUIET_ENV, raising=False)
    monkeypatch.delenv(fallback.STRICT_ENV, raising=False)


@pytest.fixture
def unavailable(monkeypatch):
    """Make the CPU and GPU kernels unavailable for a given reason."""

    def make(error):
        state = {kind: (error, os.getpid()) for kind in ("cpu", "gpu")}
        monkeypatch.setattr(_loader.KERNELS, "_state", state)

    return make


# ---------------------------------------------------------------------------
# selecting a backend
# ---------------------------------------------------------------------------


def test_default_is_auto_and_use_backend_restores():
    assert tfs.get_backend() == "auto"
    with tfs.use_backend("reference"):
        assert tfs.get_backend() == "reference"
        with tfs.use_backend("mojo"):
            assert tfs.get_backend() == "mojo"
        assert tfs.get_backend() == "reference"
    assert tfs.get_backend() == "auto"


def test_set_backend_is_process_wide():
    tfs.set_backend("reference")  # the `auto_backend` fixture restores the default
    seen = []
    thread = threading.Thread(target=lambda: seen.append(tfs.get_backend()))
    thread.start()
    thread.join()
    assert tfs.get_backend() == "reference" and seen == ["reference"]


def test_use_backend_does_not_leak_into_other_threads():
    """Concurrent `with` blocks used to overwrite one process-wide setting."""
    inside, release, seen = threading.Event(), threading.Event(), []

    def other():
        with tfs.use_backend("reference"):
            inside.set()
            release.wait(timeout=10)
            seen.append(tfs.get_backend())

    thread = threading.Thread(target=other)
    thread.start()
    assert inside.wait(timeout=10)
    assert tfs.get_backend() == "auto"  # the other thread's block is its own
    with tfs.use_backend("mojo"):
        release.set()
        thread.join()
        assert tfs.get_backend() == "mojo"
    assert seen == ["reference"] and tfs.get_backend() == "auto"


@pytest.mark.parametrize("select", [tfs.set_backend, tfs.use_backend])
def test_unknown_backend_raises(select):
    with pytest.raises(ValueError, match="one of"):
        with_or_none = select("numpy")
        if with_or_none is not None:
            with_or_none.__enter__()


def test_environment_variable_sets_the_default():
    code = "import torch_fourier_slice as t; print(t.get_backend())"
    for value, expected in (("reference", "reference"), ("MOJO", "mojo")):
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "TORCH_FOURIER_SLICE_BACKEND": value},
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip() == expected
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "TORCH_FOURIER_SLICE_BACKEND": "numpy"},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "TORCH_FOURIER_SLICE_BACKEND must be one of" in result.stderr


def test_torch_is_a_deprecated_name_for_reference():
    """``"torch"``, the reference backend's old name, warns and selects it."""
    with pytest.deprecated_call(match="'torch' is deprecated, use 'reference'") as rec:
        tfs.set_backend("torch")  # type: ignore[arg-type]
    assert tfs.get_backend() == "reference"
    assert [w.filename for w in rec] == [__file__]  # points at the caller
    tfs.set_backend("auto")
    with pytest.deprecated_call(match="'torch' is deprecated") as rec:
        with tfs.use_backend("torch"):  # type: ignore[arg-type]
            assert tfs.get_backend() == "reference"
    assert [w.filename for w in rec] == [__file__]
    assert tfs.get_backend() == "auto"


def test_torch_in_the_environment_variable_is_deprecated():
    code = "import torch_fourier_slice; print(torch_fourier_slice.get_backend())"
    result = subprocess.run(
        [sys.executable, "-W", "always::DeprecationWarning", "-c", code],
        env={**os.environ, "TORCH_FOURIER_SLICE_BACKEND": "torch"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "reference"
    assert "DeprecationWarning" in result.stderr
    assert (
        "TORCH_FOURIER_SLICE_BACKEND 'torch' is deprecated, use 'reference'"
        in result.stderr
    )


def test_reference_functions_keep_signature_and_docstring():
    for name in reference.__all__:
        public, pinned = getattr(tfs, name), getattr(reference, name)
        assert pinned is not public
        assert pinned.__doc__ == public.__doc__
        assert pinned.__wrapped__ is public
        assert pinned.__module__ == "torch_fourier_slice.reference"


def test_reference_reexports_gridding_correction_unwrapped():
    assert reference.gridding_correction is tfs.gridding_correction


@requires_mojo
def test_reference_module_and_backend_agree_and_differ_from_mojo():
    """The pinned functions really run torch, the default really runs Mojo."""
    volume_rfft, rotations = _volume_rfft_and_rotations()

    mojo = tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)
    pinned = reference.extract_central_slices_rfft_3d(volume_rfft, rotations)
    with tfs.use_backend("reference"):
        selected = tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)

    assert torch.equal(pinned, selected)
    assert not torch.equal(mojo, pinned)  # float32 rounding of another code path
    assert torch.allclose(mojo, pinned, atol=1e-5 * pinned.abs().max())


# ---------------------------------------------------------------------------
# falling back
# ---------------------------------------------------------------------------


def test_broken_kernels_fall_back_with_one_warning(unavailable):
    """A build or load failure costs the Mojo kernels: say so, once."""
    unavailable(MojoLoadError("libstdc++.so.6: GLIBCXX_3.4.30 not found"))
    volume_rfft, rotations = _volume_rfft_and_rotations()

    with pytest.warns(tfs.MojoFallbackWarning, match="GLIBCXX_3.4.30") as warned:
        slices = tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)
        tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)

    assert len(warned) == 1
    message = str(warned[0].message)
    assert "torch-fourier-slice is running WITHOUT its Mojo kernels" in message
    assert "import torch before numpy" in message
    assert warned[0].filename == __file__  # points at the user's call
    assert torch.equal(
        slices, reference.extract_central_slices_rfft_3d(volume_rfft, rotations)
    )


def test_a_missing_mojo_warns_and_falls_back(unavailable):
    """auto keeps every function running; the warning comes on top."""
    unavailable(MojoNotInstalledError("the kernels need mojo and max"))
    volume_rfft, rotations = _volume_rfft_and_rotations()

    with pytest.warns(tfs.MojoFallbackWarning, match="WITHOUT its Mojo kernels"):
        slices = tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)
    assert torch.equal(
        slices, reference.extract_central_slices_rfft_3d(volume_rfft, rotations)
    )


def test_the_warning_points_at_the_users_call_however_deep(unavailable):
    """project_3d_to_2d reaches the backend through more layers than extract_*."""
    unavailable(MojoBuildError("error: boom"))

    with pytest.warns(tfs.MojoFallbackWarning) as warned:
        tfs.project_3d_to_2d(torch.randn(8, 8, 8), torch.eye(3)[None])
    assert warned[0].filename == __file__


def test_quiet_silences_the_fallback(unavailable, monkeypatch):
    monkeypatch.setenv(fallback.QUIET_ENV, "1")
    unavailable(MojoNotInstalledError("the kernels need mojo and max"))
    volume_rfft, rotations = _volume_rfft_and_rotations()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)


def test_strict_raises_instead_of_falling_back(unavailable, monkeypatch):
    monkeypatch.setenv(fallback.STRICT_ENV, "1")
    unavailable(MojoBuildError("error: boom"))
    volume_rfft, rotations = _volume_rfft_and_rotations()

    with pytest.raises(tfs.MojoFallbackError, match="torch-fourier-slice"):
        tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)
    with tfs.use_backend("reference"):  # an explicit choice is no fallback
        tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)


def test_mojo_backend_raises_instead_of_falling_back(unavailable):
    unavailable(MojoNotInstalledError("the kernels need mojo and max"))
    volume_rfft, rotations = _volume_rfft_and_rotations()

    with (
        tfs.use_backend("mojo"),
        pytest.raises(RuntimeError, match=r"'mojo' was requested.*mojo and max"),
    ):
        tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)


def test_reference_backend_never_touches_the_kernels(monkeypatch):
    def fail(kind):
        raise AssertionError("the reference backend must not load the Mojo kernels")

    monkeypatch.setattr(_loader.KERNELS, "load", fail)
    volume_rfft, rotations = _volume_rfft_and_rotations()

    with tfs.use_backend("reference"):
        tfs.extract_central_slices_rfft_3d(volume_rfft, rotations)
    reference.project_3d_to_2d(torch.randn(8, 8, 8), rotations)


def test_a_failed_gpu_build_leaves_the_cpu_kernels(monkeypatch):
    """The GPU kernels are their own build: when it fails (e.g. no Metal
    Toolchain), GPU tensors fall back to torch and CPU tensors keep the kernels."""
    gpu_error = MojoBuildError("Metal Compiler failed to compile metallib")
    monkeypatch.setattr(
        _loader, "load_error", lambda kind="cpu": gpu_error if kind == "gpu" else None
    )

    class OnGpu:
        device = torch.device("cuda:0")

    monkeypatch.setattr(
        torch._C._functorch, "is_functorch_wrapped_tensor", lambda tensor: False
    )
    monkeypatch.setattr(backend, "_in_forward_ad", lambda tensor: False)

    with pytest.warns(tfs.MojoFallbackWarning, match=r"(?s)GPU kernels.*metallib"):
        assert not backend.use_mojo(OnGpu())
    assert backend.use_mojo(torch.zeros(1))
    with (
        tfs.use_backend("mojo"),
        pytest.raises(RuntimeError, match=r"gpu kernels are unavailable.*metallib"),
    ):
        backend.use_mojo(OnGpu())


def test_other_device_types_fall_back(monkeypatch):
    """Only CUDA (incl. ROCm, which torch also calls cuda) and mps reach the kernels."""
    monkeypatch.setattr(_loader, "load_error", lambda kind="cpu": None)

    class OnXpu:
        device = torch.device("xpu:1")

    monkeypatch.setattr(
        torch._C._functorch, "is_functorch_wrapped_tensor", lambda tensor: False
    )
    monkeypatch.setattr(backend, "_in_forward_ad", lambda tensor: False)

    assert not backend.use_mojo(OnXpu())
    with tfs.use_backend("mojo"), pytest.raises(RuntimeError, match="'xpu'"):
        backend.use_mojo(OnXpu())


def test_torch_func_transforms_run_on_the_reference_backend():
    """The kernels' autograd functions don't support torch.func; auto mode
    must keep working as the torch implementation does."""
    volume_rfft, rotations = _volume_rfft_and_rotations()

    def loss(poses):
        return tfs.extract_central_slices_rfft_3d(volume_rfft, poses).abs().sum()

    with pytest.warns(tfs.MojoFallbackWarning, match=r"torch\.func") as warned:
        grad = torch.func.grad(loss)(rotations)
        torch.func.grad(loss)(rotations)
    assert len(warned) == 1  # once per reason

    poses = rotations.clone().requires_grad_(True)
    reference.extract_central_slices_rfft_3d(volume_rfft, poses).abs().sum().backward()
    assert torch.allclose(grad, poses.grad, atol=1e-4 * poses.grad.abs().max())

    with tfs.use_backend("mojo"), pytest.raises(RuntimeError, match=r"torch\.func"):
        torch.func.grad(loss)(rotations)


def test_forward_mode_autodiff_runs_on_the_reference_backend():
    volume_rfft, rotations = _volume_rfft_and_rotations()
    tangent = torch.randn_like(volume_rfft)

    with torch.autograd.forward_ad.dual_level():
        with warnings.catch_warnings():
            # torch's own jvp decompositions use the deprecated torch.jit.script
            warnings.simplefilter("ignore", DeprecationWarning)
            dual = torch.autograd.forward_ad.make_dual(volume_rfft, tangent)
        with pytest.warns(tfs.MojoFallbackWarning, match="forward-mode"):
            out = tfs.extract_central_slices_rfft_3d(dual, rotations)
        jvp = torch.autograd.forward_ad.unpack_dual(out).tangent

    # the extraction is linear in the volume
    expected = reference.extract_central_slices_rfft_3d(tangent, rotations)
    assert jvp is not None
    assert torch.allclose(jvp, expected, atol=1e-5 * expected.abs().max())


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
    """A kernel call in a child forked after the kernels were loaded used to
    hang forever (the Mojo runtime's threads don't survive the fork)."""
    result = _run(
        """
        import multiprocessing, warnings
        import torch
        import torch_fourier_slice as tfs

        def work(_):
            volume, rotations = torch.ones(8, 8, 8), torch.eye(3)[None]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                images = tfs.project_3d_to_2d(volume, rotations)
            expected = tfs.reference.project_3d_to_2d(volume, rotations)
            return (
                tfs.mojo_kernels_available(),
                torch.equal(images, expected),
                [
                    str(w.message)
                    for w in caught
                    if w.category is tfs.MojoFallbackWarning
                ],
            )

        if __name__ == "__main__":
            tfs.set_backend("auto")  # whatever the environment variable says
            assert tfs.mojo_kernels_available()  # loads the kernels in the parent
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
    """Importing the package doesn't load the kernels, so a worker forked from
    a parent that only imported it loads its own Mojo runtime."""
    result = _run(
        """
        import multiprocessing, warnings
        import torch
        import torch_fourier_slice as tfs

        def work(_):
            warnings.simplefilter("error")
            volume_rfft = torch.fft.rfftn(torch.ones(8, 8, 8))
            tfs.extract_central_slices_rfft_3d(volume_rfft, torch.eye(3)[None])
            return tfs.mojo_kernels_available()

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
        import multiprocessing, os, subprocess, sys
        import torch
        import torch_fourier_slice as tfs

        def prefix(_):
            import torch_fourier_slice
            return sys.prefix

        if __name__ == "__main__":
            assert tfs.mojo_kernels_available()  # loads the Mojo runtime
            tfs.project_3d_to_2d(torch.ones(8, 8, 8), torch.eye(3)[None])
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


def test_fftfreq_max_defaults_to_nyquist():
    """Every cutoff defaults to 0.5; ``None`` keeps every frequency, as in the
    classic functions. (The signatures above pin the Mojo functions to these.)"""
    defaults = {
        name: parameter.default
        for name in reference.__all__
        if (
            parameter := inspect.signature(getattr(reference, name)).parameters.get(
                "fftfreq_max"
            )
        )
    }
    assert defaults
    assert all(default == 0.5 for default in defaults.values()), defaults


def test_falls_back_to_torch_without_mojo():
    """Where the mojo package isn't installed, every function runs on the torch
    backend, with one warning that says so."""
    code = (
        "import sys, warnings\n"
        "warnings.simplefilter('error')\n"
        "sys.modules['mojo'] = None\n"  # make `import mojo` fail
        "import torch\n"
        "import torch_fourier_slice as tfs\n"
        "assert not tfs.mojo_kernels_available()\n"
        "volume = torch.randn(8, 8, 8)\n"
        "rotations = torch.eye(3)[None]\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    images = tfs.project_3d_to_2d(volume, rotations)\n"
        "    tfs.project_3d_to_2d(volume, rotations)\n"
        "assert [w.category for w in caught] == [tfs.MojoFallbackWarning], caught\n"
        "assert 'WITHOUT its Mojo kernels' in str(caught[0].message)\n"
        "expected = tfs.reference.project_3d_to_2d(volume, rotations)\n"
        "assert torch.equal(images, expected)\n"
        "try:\n"
        "    with tfs.use_backend('mojo'):\n"
        "        tfs.project_3d_to_2d(volume, rotations)\n"
        "except RuntimeError as error:\n"
        "    assert 'mojo and max' in str(error), error\n"
        "else:\n"
        "    raise AssertionError('the mojo backend must raise without mojo')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
