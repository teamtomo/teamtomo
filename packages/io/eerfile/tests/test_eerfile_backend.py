"""Backend selection and the fallback to the reference decoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import eerfile
from eerfile._mojo_backend import MojoNotInstalledError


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


def test_fallback_without_mojo(movie, monkeypatch):
    """Without the Mojo kernels, auto falls back and mojo raises why."""
    from eerfile import _mojo_backend

    def unavailable(kind="cpu"):
        return MojoNotInstalledError("no mojo here")

    monkeypatch.setattr(_mojo_backend, "load_error", unavailable)
    monkeypatch.setattr(_mojo_backend, "kernels_available", lambda kind="cpu": False)
    expected = eerfile.render(movie, 2.0, total_fluence=4.0, backend="reference")
    np.testing.assert_array_equal(
        eerfile.render(movie, 2.0, total_fluence=4.0), expected
    )
    with pytest.raises(MojoNotInstalledError):
        eerfile.render_groups(movie, 2, backend="mojo")


def test_mojo_available():
    assert isinstance(eerfile.mojo_available("cpu"), bool)
