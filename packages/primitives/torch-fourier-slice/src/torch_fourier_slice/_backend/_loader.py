"""Loading of the Mojo extension modules, once per process and on first use.

Two extension modules are built from ``torch_fourier_slice/_backend/_mojo/``:

* ``fourier_slice_cpu`` -- the CPU kernels.
* ``fourier_slice_gpu`` -- the GPU kernels, plus the ``DeviceSession`` holding a
  device's ``DeviceContext``.

Each is compiled, cached and loaded on its first use, not at import, by
``teamtomo_mojo_utils.KernelLoader`` (see ``teamtomo_mojo_utils.build`` for
where a build is cached and what it is keyed on). When a module can't be had --
the ``mojo`` package is not installed, the build fails, the built library can't
be loaded, the process was forked after it was loaded -- the error is kept, and
the ``auto`` backend uses torch instead.

teamtomo-mojo-utils is installed with this package where ``mojo`` is (Linux and
Apple Silicon macOS). Where it isn't, the kernels are reported as not installed.
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING, Literal

try:
    from teamtomo_mojo_utils import (
        KernelLoader,
        MojoForkedError,
        MojoNotInstalledError,
    )
except ImportError:  # installed with mojo, on the platforms with its wheels
    KernelLoader = None  # type: ignore[assignment,misc]

    class MojoNotInstalledError(ImportError):  # type: ignore[no-redef]
        """The ``mojo`` package (the compiler) is not installed."""

    class MojoForkedError(ImportError):  # type: ignore[no-redef]
        """The Mojo kernels were loaded before this process was forked."""


if TYPE_CHECKING:
    from types import ModuleType

    import torch

__all__ = [
    "MojoForkedError",
    "MojoNotInstalledError",
    "cpu_kernels",
    "device_session",
    "gpu_kernels",
    "kernel_kind",
    "load_error",
    "mojo_kernels_available",
]

_MOJO_DIR = pathlib.Path(__file__).parent / "_mojo"
Kind = Literal["cpu", "gpu"]

_MODULE_NAMES: dict[Kind, str] = {
    "cpu": "fourier_slice_cpu",
    "gpu": "fourier_slice_gpu",
}

#: the kernels, or None where teamtomo-mojo-utils (and mojo) isn't installed
KERNELS = None if KernelLoader is None else KernelLoader(_MOJO_DIR, _MODULE_NAMES)

_NOT_INSTALLED = (
    "the Mojo kernels need the mojo and max packages, which are installed with "
    "this package on Linux (glibc >= 2.34) and Apple Silicon macOS"
)


def load_error(kind: Kind = "cpu") -> ImportError | None:
    """Why the ``kind`` kernels can't be used in this process, or None if they can."""
    if KERNELS is None:
        return MojoNotInstalledError(_NOT_INSTALLED)
    return KERNELS.load_error(kind)


def _kernels(kind: Kind) -> ModuleType:
    if KERNELS is None:
        raise MojoNotInstalledError(_NOT_INSTALLED)
    return KERNELS.kernels(kind)


def cpu_kernels() -> ModuleType:
    """Return the loaded ``fourier_slice_cpu`` module.

    Builds and loads it on the first call. Raises an ``ImportError`` that says
    why when the CPU kernels are unavailable.
    """
    return _kernels("cpu")


def gpu_kernels() -> ModuleType:
    """Return the loaded ``fourier_slice_gpu`` module.

    Builds and loads it on the first call. Raises an ``ImportError`` that says
    why when the GPU kernels are unavailable.
    """
    return _kernels("gpu")


def kernel_kind(device: str | torch.device) -> Kind:
    """The kernels a tensor on ``device`` runs on (cuda and mps share the GPU ones)."""
    import torch

    return "cpu" if torch.device(device).type == "cpu" else "gpu"


def mojo_kernels_available(device: str | torch.device = "cpu") -> bool:
    """Return True if the Mojo kernels for ``device`` compiled and loaded.

    The first call for the CPU, or for a GPU, triggers the (cached) compile.
    ``cuda`` and ``mps`` share the GPU kernels.
    """
    return load_error(kernel_kind(device)) is None


def device_session(device: torch.device) -> object:
    """Return the cached GPU ``DeviceSession`` for ``device``.

    One session (one Mojo ``DeviceContext``) per device index: the raw device
    addresses and the stream handle a GPU entry point receives are only valid
    in the context of the device the tensors live on, so a tensor on
    ``cuda:1`` must not be launched through device 0's context.
    """
    if KERNELS is None:
        raise MojoNotInstalledError(_NOT_INSTALLED)
    from ._device import device_index

    return KERNELS.device_session(device_index(device))


def warn_fallback(
    kind: Kind, error: ImportError, message: str, stacklevel: int
) -> None:
    """Warn ``message`` once per process and kernel kind; see ``KernelLoader``."""
    from ..backend import MojoFallbackWarning

    if KERNELS is not None:
        KERNELS.warn_fallback(
            kind, error, message, MojoFallbackWarning, stacklevel=stacklevel + 1
        )
