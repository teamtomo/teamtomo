"""Lazy compilation + loading of the Mojo extension modules.

Two extension modules are built from ``torch_image_interpolation/_mojo/``:

* ``image_interpolation_cpu`` -- CPU kernels (``parallelize`` over samples).
* ``image_interpolation_gpu`` -- GPU kernels (one thread per sample) plus the
  ``DeviceSession`` holding a device's ``DeviceContext``.

They are separate on purpose: the GPU module needs a working GPU compiler
(e.g. Apple's Metal Toolchain), and a failure there must not take the CPU
acceleration down with it. Each module is compiled on its first use rather than
at package import, since this package is a low-level dependency of many others
and must import cleanly, and quickly, without Mojo. See :mod:`._mojo_build` for
where a build is cached and what it is keyed on.

When a module can't be had -- the ``mojo`` package is not installed, the build
fails, the built library can't be loaded -- the error is kept, and the ``auto``
backend uses torch instead. A warning says why, once per process, unless
``mojo`` simply isn't installed (the normal state of platforms without wheels).

A process forked after a module was loaded can't use it: the Mojo runtime's
worker threads don't exist in the child, and a kernel call would wait for them
forever. The module counts as unavailable there (:class:`MojoForkedError`). A
child forked *before* the first use loads its own runtime and is fine, as is
one started with the ``spawn`` or ``forkserver`` method.
"""

from __future__ import annotations

import os
import pathlib
import threading
import warnings
from typing import Literal

from ._mojo_build import MojoBuildError, MojoNotInstalledError, load_extension

_MOJO_DIR = pathlib.Path(__file__).resolve().parent.parent / "_mojo"
_MODULE_NAMES = {"cpu": "image_interpolation_cpu", "gpu": "image_interpolation_gpu"}

Kind = Literal["cpu", "gpu"]


class MojoForkedError(ImportError):
    """The Mojo kernels were loaded before this process was forked."""

    def __init__(self) -> None:
        super().__init__(
            "the Mojo kernels can't run in a process forked after they were "
            "loaded (the Mojo runtime's threads don't survive fork()). Start "
            "worker processes with the 'spawn' or 'forkserver' method, e.g. "
            "DataLoader(..., multiprocessing_context='spawn'), to use the "
            "kernels in them"
        )


class MojoFallbackWarning(RuntimeWarning):
    """The Mojo kernels are installed but unusable; the torch backend runs."""


_lock = threading.Lock()
# per kind: the module or the error that stopped it loading, and the process
# that loaded it
_state: dict[str, tuple[object, int]] = {}
_warned: set[tuple[str, int]] = set()


def _load(kind: Kind) -> object:
    """The ``kind`` kernels module, or the ImportError explaining its absence."""
    state = _state.get(kind)
    if state is None:
        with _lock:
            state = _state.get(kind)
            if state is None:
                result: object
                try:
                    result = load_extension(_MODULE_NAMES[kind], _MOJO_DIR)
                except ImportError as exc:
                    result = exc
                except Exception as exc:  # anything else the toolchain throws
                    result = MojoBuildError(
                        f"the Mojo {kind} kernels failed to build or load: {exc}"
                    )
                    result.__cause__ = exc
                state = _state[kind] = (result, os.getpid())
    result, pid = state
    if pid != os.getpid() and not isinstance(result, ImportError):
        return MojoForkedError()
    return result


def load_error(kind: Kind) -> ImportError | None:
    """Why the ``kind`` kernels can't be used in this process, if they can't."""
    result = _load(kind)
    return result if isinstance(result, ImportError) else None


def _kernels(kind: Kind) -> object:
    result = _load(kind)
    if isinstance(result, ImportError):
        raise result
    return result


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
    key = (kind, os.getpid())
    if not isinstance(error, MojoNotInstalledError) and key not in _warned:
        _warned.add(key)
        warnings.warn(
            "torch-image-interpolation is using its torch backend, because the "
            f"Mojo {kind} kernels are unavailable: {error}",
            MojoFallbackWarning,
            stacklevel=2,
        )
    return False


_sessions: dict[int, object] = {}


def device_session(index: int = 0) -> object:
    """Cached GPU ``DeviceSession`` of device ``index`` (one ``DeviceContext``).

    One session per device index: the raw device addresses and the stream
    handle a GPU entry point receives are only valid in the context of the
    device the tensors live on, so a tensor on ``cuda:1`` must not be launched
    through device 0's context. Sessions are cached because a fresh
    ``DeviceContext`` per call leaks the underlying Metal command queue.
    """
    session = _sessions.get(index)
    if session is None:
        session = gpu_kernels().DeviceSession(index)  # type: ignore[attr-defined]
        _sessions[index] = session
    return session
