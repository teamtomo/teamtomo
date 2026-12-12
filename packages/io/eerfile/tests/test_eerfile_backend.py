"""Backend selection and the fallback to the reference decoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import eerfile
from eerfile._mojo_backend import MojoNotInstalledError, _kernels


def test_set_and_use_backend():
    assert eerfile.get_backend() == "auto"
    with eerfile.use_backend("reference"):
        assert eerfile.get_backend() == "reference"
        with eerfile.use_backend("mojo"):
            assert eerfile.get_backend() == "mojo"
    assert eerfile.get_backend() == "auto"
    eerfile.set_backend("reference")
    try:
        assert eerfile.get_backend() == "reference"
    finally:
        eerfile.set_backend("auto")
    with pytest.raises(ValueError, match="backend"):
        eerfile.set_backend("torch")  # type: ignore[arg-type]


def test_reference_backend_matches(movie):
    with eerfile.use_backend("reference"):
        expected = eerfile.render_groups(movie, 2, super_resolution=2)
    got = eerfile.render_groups(movie, 2, super_resolution=2)
    torch.testing.assert_close(got, expected)


def _break_kernels(monkeypatch, *kinds):
    load = _kernels.KERNELS.load
    error = MojoNotInstalledError("no mojo here")
    monkeypatch.setattr(
        _kernels.KERNELS, "load", lambda kind: error if kind in kinds else load(kind)
    )


def test_fallback_without_mojo(movie, monkeypatch):
    """Without the Mojo kernels, auto falls back, warning once at the user's call;
    strict and "mojo" raise."""
    _break_kernels(monkeypatch, "cpu", "gpu")
    expected = eerfile.render(movie, 2.0, total_fluence=4.0, backend="reference")
    with pytest.warns(eerfile.MojoFallbackWarning) as warned:
        for _ in range(2):
            np.testing.assert_array_equal(
                eerfile.render(movie, 2.0, total_fluence=4.0), expected
            )
    assert len(warned) == 1
    assert warned[0].filename == __file__
    assert "eerfile is using its reference decoder" in str(warned[0].message)
    with pytest.raises(MojoNotInstalledError):
        eerfile.render_groups(movie, 2, backend="mojo")
    monkeypatch.setenv("TEAMTOMO_MOJO_STRICT", "1")
    with pytest.raises(eerfile.MojoFallbackError, match="reference decoder"):
        eerfile.render_groups(movie, 2)


def test_fallback_without_gpu_kernels(movie, monkeypatch):
    """Without the GPU kernels, a GPU output is decoded on the CPU and copied."""
    if not torch.backends.mps.is_available() and not torch.cuda.is_available():
        pytest.skip("no GPU")
    if not eerfile.mojo_available("cpu"):
        pytest.skip("no Mojo CPU kernels")
    device = "cuda" if torch.cuda.is_available() else "mps"
    _break_kernels(monkeypatch, "gpu")
    expected = eerfile.render_groups(movie, 2)
    with pytest.warns(eerfile.MojoFallbackWarning, match="its CPU decoder"):
        got = eerfile.render_groups(movie, 2, device=device)
    assert got.device.type == device
    assert torch.equal(got.cpu(), expected)


def test_mojo_available():
    assert isinstance(eerfile.mojo_available("cpu"), bool)
