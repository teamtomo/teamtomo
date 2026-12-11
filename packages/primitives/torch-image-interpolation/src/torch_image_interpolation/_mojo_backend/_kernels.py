"""Loading of the Mojo extension modules, once per process and on first use.

Two extension modules are built from ``torch_image_interpolation/_mojo/``:

* ``image_interpolation_cpu`` -- the CPU kernels.
* ``image_interpolation_gpu`` -- the GPU kernels, plus the ``DeviceSession``
  holding a device's ``DeviceContext``.

Each is compiled, cached and loaded on its first use, not at import, by
``teamtomo_mojo_utils.KernelLoader`` (see ``teamtomo_mojo_utils.build`` for
where a build is cached and what it is keyed on). When a module can't be had --
the ``mojo`` package is not installed, the build fails, the built library can't
be loaded, the process was forked after it was loaded -- the error is kept, and
the ``auto`` backend uses torch instead. A warning says why, once per process
and module, unless ``mojo`` simply isn't installed (the normal state of
platforms without wheels).

teamtomo-mojo-utils is installed with this package where ``mojo`` is (Linux and
Apple Silicon macOS). Where it isn't, the kernels are reported as not installed.
"""

from __future__ import annotations

import pathlib
from typing import Literal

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


__all__ = [
    "MojoFallbackWarning",
    "MojoForkedError",
    "MojoNotInstalledError",
    "cpu_kernels",
    "device_session",
    "gpu_kernels",
    "kernels_available",
    "load_error",
]

_MOJO_DIR = pathlib.Path(__file__).resolve().parent.parent / "_mojo"
Kind = Literal["cpu", "gpu"]

_MODULE_NAMES: dict[Kind, str] = {
    "cpu": "image_interpolation_cpu",
    "gpu": "image_interpolation_gpu",
}

#: the kernels, or None where teamtomo-mojo-utils (and mojo) isn't installed
KERNELS = None if KernelLoader is None else KernelLoader(_MOJO_DIR, _MODULE_NAMES)

_NOT_INSTALLED = (
    "the Mojo kernels need the mojo and max packages, which are installed with "
    "this package on Linux (glibc >= 2.34) and Apple Silicon macOS"
)


class MojoFallbackWarning(RuntimeWarning):
    """The Mojo kernels are installed but unusable; the torch backend runs."""


def load_error(kind: Kind) -> ImportError | None:
    """Why the ``kind`` kernels can't be used in this process, if they can't."""
    if KERNELS is None:
        return MojoNotInstalledError(_NOT_INSTALLED)
    return KERNELS.load_error(kind)


def _kernels(kind: Kind) -> object:
    if KERNELS is None:
        raise MojoNotInstalledError(_NOT_INSTALLED)
    return KERNELS.kernels(kind)


def cpu_kernels() -> object:
    """The loaded ``image_interpolation_cpu`` module (compiles on first call)."""
    return _kernels("cpu")


def gpu_kernels() -> object:
    """The loaded ``image_interpolation_gpu`` module (compiles on first call)."""
    return _kernels("gpu")


def kernels_available(kind: Kind = "cpu") -> bool:
    """Return True if the ``kind`` Mojo kernels can be used in this process.

    The first call for each ``kind`` triggers the (cached) compile. When the
    kernels are installed but unusable, a :class:`MojoFallbackWarning` says why,
    once per process.
    """
    error = load_error(kind)
    if error is None:
        return True
    if KERNELS is not None:
        KERNELS.warn_fallback(
            kind,
            error,
            "torch-image-interpolation is using its torch backend, because the "
            f"Mojo {kind} kernels are unavailable: {error}",
            MojoFallbackWarning,
            stacklevel=2,
        )
    return False


def device_session(index: int = 0) -> object:
    """Cached GPU ``DeviceSession`` of device ``index`` (one ``DeviceContext``).

    One session per device index: the raw device addresses and the stream
    handle a GPU entry point receives are only valid in the context of the
    device the tensors live on, so a tensor on ``cuda:1`` must not be launched
    through device 0's context. Sessions are cached because a fresh
    ``DeviceContext`` per call leaks the underlying Metal command queue.
    """
    if KERNELS is None:
        raise MojoNotInstalledError(_NOT_INSTALLED)
    return KERNELS.device_session(index)
