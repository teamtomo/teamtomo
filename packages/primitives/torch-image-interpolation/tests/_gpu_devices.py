"""The GPU devices the tests run the Mojo kernels on, and why one is left out.

Every GPU device type a test can run on is always parametrised, and skipped with
the reason where it can't run (no such device, or the GPU kernels failed to
build or load), so that the ``-rs`` summary shows what a run did not test.
"""

from __future__ import annotations

import pytest
import torch

from torch_image_interpolation._mojo_backend._kernels import load_error

_PRESENT = {"cuda": torch.cuda.is_available, "mps": torch.backends.mps.is_available}


def gpu_skip_reason(device: str) -> str | None:
    """Why the Mojo kernels can't be tested on ``device``, or None if they can."""
    if not _PRESENT[device]():
        return f"no {device.upper()} device"
    # `load_error` rather than `kernels_available`: a GPU build that fails must
    # skip these, not warn (an error under this package's pytest configuration)
    # while the module is collected
    error = load_error("gpu")
    if error is not None:
        summary = str(error).strip().splitlines()[0]
        return f"needs the Mojo GPU kernels, which are unavailable: {summary}"
    return None


def requires_mojo_gpu(device: str) -> pytest.MarkDecorator:
    """Skip a test unless the Mojo kernels can run on ``device``."""
    reason = gpu_skip_reason(device)
    return pytest.mark.skipif(reason is not None, reason=reason or "")


def gpu_param(device: str) -> object:
    """``device`` as a ``device`` parameter, skipped where it can't run."""
    return pytest.param(device, marks=requires_mojo_gpu(device))
