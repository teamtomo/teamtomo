"""Loading of the Mojo extension module, once per process and on first use.

The Mojo kernels live in a single module (``_mojo/fourier_slice_kernels.mojo``).
:func:`kernels` compiles it, caches the build and loads it (see
:mod:`._mojo_build` for where the build is cached and what it is keyed on). The
first call does the work; an import of ``torch_fourier_slice`` does not.

When the kernels can't be had -- the ``mojo`` package is not installed, the
build fails, the built library can't be loaded -- the error is kept and raised
by every :func:`kernels` call as an ``ImportError`` that says what went wrong.
:func:`load_error` returns it, and :mod:`torch_fourier_slice.backend` falls back
to the torch reference on it.

A process forked after the kernels were loaded can't use them: the Mojo
runtime's worker threads don't exist in the child, and the first kernel call
would wait for them forever. :func:`kernels` raises :class:`MojoForkedError`
there instead. A child forked *before* the first use loads its own runtime and
is fine, as is one started with the ``spawn`` or ``forkserver`` method.
"""

from __future__ import annotations

import functools
import os
import pathlib
import threading
from typing import TYPE_CHECKING

from ._mojo_build import MojoBuildError, load_extension

if TYPE_CHECKING:
    from types import ModuleType

    import torch

_MOJO_DIR = pathlib.Path(__file__).parent / "_mojo"
_MODULE_NAME = "fourier_slice_kernels"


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


_lock = threading.Lock()
# the module or the error that stopped it loading, and the process that loaded it
_state: tuple[ModuleType | ImportError, int] | None = None


def _load() -> ModuleType | ImportError:
    """The kernels module, or the reason there is none (computed once)."""
    global _state
    if _state is None:
        with _lock:
            if _state is None:
                result: ModuleType | ImportError
                try:
                    result = load_extension(_MODULE_NAME, _MOJO_DIR)
                except ImportError as exc:
                    result = exc
                except Exception as exc:  # anything else the toolchain throws
                    result = MojoBuildError(
                        f"the Mojo kernels failed to build or load: {exc}"
                    )
                    result.__cause__ = exc
                _state = (result, os.getpid())
    result, pid = _state
    if pid != os.getpid() and not isinstance(result, ImportError):
        return MojoForkedError()
    return result


def load_error() -> ImportError | None:
    """Why the Mojo kernels can't be used in this process, or None if they can."""
    result = _load()
    return result if isinstance(result, ImportError) else None


def kernels() -> ModuleType:
    """Return the loaded Mojo ``fourier_slice_kernels`` module.

    Builds and loads it on the first call. Raises an ``ImportError`` that says
    why when the kernels are unavailable.
    """
    result = _load()
    if isinstance(result, ImportError):
        raise result
    return result


def mojo_kernels_available() -> bool:
    """Return True if the Mojo kernels compiled and loaded in this process.

    The first call builds (unless a build is cached) and loads them.
    """
    return load_error() is None


def gpu_kernels_available() -> bool:
    """Return True if the loaded kernels include the GPU entry points.

    They are left out of a build made where the compiler found no GPU to
    target.
    """
    return hasattr(kernels(), "DeviceSession")


def device_session(device: torch.device) -> object:
    """Return the cached GPU ``DeviceSession`` for ``device``.

    One session (one Mojo ``DeviceContext``) per device index: the raw device
    addresses and the stream handle a GPU entry point receives are only valid
    in the context of the device the tensors live on, so a tensor on
    ``cuda:1`` must not be launched through device 0's context.
    """
    from ._device import device_index

    return _device_session(device_index(device))


@functools.cache
def _device_session(index: int) -> object:
    """The process-wide ``DeviceSession`` of GPU ``index`` (created once).

    Sessions are cached because constructing a ``DeviceContext`` per call
    leaked Metal command queues and crashed long training loops after ~1000
    steps.
    """
    return kernels().DeviceSession(index)
