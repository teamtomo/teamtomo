"""Loading of the Mojo extension modules, once per process and on first use.

Two extension modules are built from ``eerfile/_mojo/``:

* ``eer_cpu`` -- the CPU decoder.
* ``eer_gpu`` -- the GPU decoder, plus the ``DeviceSession``
  holding a device's ``DeviceContext``.

Each is compiled, cached and loaded on its first use, not at import, by
``teamtomo_mojo_utils.KernelLoader`` (see ``teamtomo_mojo_utils.build`` for
where a build is cached and what it is keyed on). When a module can't be had --
the ``mojo`` package is not installed, the build fails, the built library can't
be loaded, the process was forked after it was loaded -- the error is kept, and
the ``auto`` backend does without: the reference decoder (tifffile +
imagecodecs) replaces the CPU kernels, and decoding on the CPU and copying
replaces the GPU ones. A loud warning says why and how to fix it, once per
process and module (``teamtomo_mojo_utils.fallback``).
"""

from __future__ import annotations

import pathlib
from typing import Literal

from teamtomo_mojo_utils import (
    KernelLoader,
    MojoFallbackError,
    MojoFallbackWarning,
    MojoForkedError,
    MojoNotInstalledError,
)

__all__ = [
    "MojoFallbackError",
    "MojoFallbackWarning",
    "MojoForkedError",
    "MojoNotInstalledError",
    "cpu_kernels",
    "device_session",
    "gpu_kernels",
    "kernels_available",
    "load_error",
    "report_fallback",
]

_MOJO_DIR = pathlib.Path(__file__).resolve().parent.parent / "_mojo"
Kind = Literal["cpu", "gpu"]

_MODULE_NAMES: dict[Kind, str] = {
    "cpu": "eer_cpu",
    "gpu": "eer_gpu",
}

PACKAGE = "eerfile"
KERNELS = KernelLoader(_MOJO_DIR, _MODULE_NAMES, package=PACKAGE)

# what runs without each kind of kernels, for the warning
_INSTEAD: dict[Kind, str] = {
    "cpu": "its reference decoder (tifffile + imagecodecs)",
    "gpu": "its CPU decoder, then a copy to the GPU,",
}


def load_error(kind: Kind) -> ImportError | None:
    """Why the ``kind`` kernels can't be used in this process, if they can't."""
    return KERNELS.load_error(kind)


def _kernels(kind: Kind) -> object:
    return KERNELS.kernels(kind)


def cpu_kernels() -> object:
    """The loaded ``eer_cpu`` module (compiles on first call)."""
    return _kernels("cpu")


def gpu_kernels() -> object:
    """The loaded ``eer_gpu`` module (compiles on first call)."""
    return _kernels("gpu")


def kernels_available(kind: Kind = "cpu") -> bool:
    """Return True if the ``kind`` Mojo kernels can be used in this process.

    The first call for each ``kind`` triggers the (cached) compile. Says
    nothing: the dispatch warns when it falls back (:func:`report_fallback`).
    """
    return load_error(kind) is None


def report_fallback(kind: Kind) -> None:
    """Warn (once per process and kind) that the ``kind`` kernels aren't used.

    See ``teamtomo_mojo_utils.fallback.report_fallback``.
    """
    error = load_error(kind)
    if error is not None:
        KERNELS.report_fallback(kind, error, instead=_INSTEAD[kind])


def device_session(index: int = 0) -> object:
    """Cached GPU ``DeviceSession`` of device ``index`` (one ``DeviceContext``).

    One session per device index: the raw device addresses and the stream
    handle a GPU entry point receives are only valid in the context of the
    device the tensors live on, so a tensor on ``cuda:1`` must not be launched
    through device 0's context. Sessions are cached because a fresh
    ``DeviceContext`` per call leaks the underlying Metal command queue.
    """
    return KERNELS.device_session(index)
