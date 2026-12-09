"""The devices the Mojo kernel tests run on, and why a run leaves one out.

Every device a test can run on is parametrised, and skipped with the reason where
it can't run (no such device, or the kernels failed to build or load), so that
the ``-rs`` summary shows what a run did not test.

torch-fourier-slice and torch-image-interpolation carry the same copy of this
file (``tests/test_mojo_build_in_sync.py`` at the repository root keeps them
identical): the packages' tests run in one pytest session, which imports it
once. Each package binds it to its own kernels, ``MOJO = MojoDevices(load_error)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

if TYPE_CHECKING:
    from collections.abc import Callable

_PRESENT = {
    "cpu": lambda: True,
    "cuda": torch.cuda.is_available,
    "mps": torch.backends.mps.is_available,
}


class MojoDevices:
    """Skip marks for the Mojo kernels of one package.

    ``load_error(kind)`` is the package's loader function: why its ``"cpu"`` or
    ``"gpu"`` kernels can't be used, or None. It is called rather than
    ``*_available``, as a build that fails must skip the tests, not warn (an
    error under these packages' pytest configuration) while they are collected.
    """

    def __init__(self, load_error: Callable[[str], BaseException | None]) -> None:
        self._load_error = load_error

    def _kernels_reason(self, device: str) -> str | None:
        # a GPU test also needs the CPU kernels, which it compares with
        for kind in ("cpu",) if device == "cpu" else ("cpu", "gpu"):
            error = self._load_error(kind)
            if error is not None:
                summary = str(error).strip().splitlines()[0]
                return (
                    f"needs the Mojo {kind.upper()} kernels, which are "
                    f"unavailable: {summary}"
                )
        return None

    def skip_reason(self, device: str) -> str | None:
        """Why the Mojo kernels can't be tested on ``device``, or None if they can."""
        if not _PRESENT[device]():
            return f"no {device.upper()} device"
        return self._kernels_reason(device)

    def requires(self, device: str) -> pytest.MarkDecorator:
        """Skip a test unless the Mojo kernels can run on ``device``."""
        reason = self.skip_reason(device)
        return pytest.mark.skipif(reason is not None, reason=reason or "")

    def param(self, device: str) -> object:
        """``device`` as a test parameter, skipped where the kernels can't run."""
        return pytest.param(device, marks=self.requires(device))

    def requires_cuda_devices(self, count: int) -> pytest.MarkDecorator:
        """Skip a test unless the Mojo kernels can run on ``count`` CUDA devices."""
        found = torch.cuda.device_count()
        reason = (
            f"needs {count} CUDA devices, found {found}"
            if found < count
            else self._kernels_reason("cuda")
        )
        return pytest.mark.skipif(reason is not None, reason=reason or "")
