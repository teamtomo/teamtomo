"""Loading of the Mojo extension modules, once per process and on first use.

Two extension modules are built from ``_mojo/``:

* ``fourier_slice_cpu`` -- the CPU kernels (shared between worker threads).
* ``fourier_slice_gpu`` -- the GPU kernels (one thread per rfft pixel) plus the
  ``DeviceSession`` holding a device's ``DeviceContext``.

They are separate on purpose: the GPU module needs a working GPU compiler
(e.g. Apple's Metal Toolchain), and a failure there must not take the CPU
kernels down with it. :func:`cpu_kernels` and :func:`gpu_kernels` compile a
module, cache the build and load it (see :mod:`._mojo_build` for where the
build is cached and what it is keyed on). The first call does the work; an
import of ``torch_fourier_slice`` does not.

When a module can't be had -- the ``mojo`` package is not installed, the build
fails, the built library can't be loaded -- the error is kept and raised by
every call for that module as an ``ImportError`` that says what went wrong.
:func:`load_error` returns it, and :mod:`torch_fourier_slice.backend` falls back
to the torch reference on it.

A process forked after a module was loaded can't use it: the Mojo runtime's
worker threads don't exist in the child, and the first kernel call would wait
for them forever. The loader raises :class:`MojoForkedError` there instead. A
child forked *before* the first use loads its own runtime and is fine, as is
one started with the ``spawn`` or ``forkserver`` method.
"""

from __future__ import annotations

import functools
import os
import pathlib
import threading
from typing import TYPE_CHECKING, Literal

from ._mojo_build import MojoBuildError, load_extension

if TYPE_CHECKING:
    from types import ModuleType

    import torch

_MOJO_DIR = pathlib.Path(__file__).parent / "_mojo"
_MODULE_NAMES = {"cpu": "fourier_slice_cpu", "gpu": "fourier_slice_gpu"}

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


_lock = threading.Lock()
# per kind: the module or the error that stopped it loading, and the process
# that loaded it
_state: dict[str, tuple[ModuleType | ImportError, int]] = {}


def _load(kind: Kind) -> ModuleType | ImportError:
    """The ``kind`` kernels module, or the reason there is none (computed once)."""
    state = _state.get(kind)
    if state is None:
        with _lock:
            state = _state.get(kind)
            if state is None:
                result: ModuleType | ImportError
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


def load_error(kind: Kind = "cpu") -> ImportError | None:
    """Why the ``kind`` kernels can't be used in this process, or None if they can."""
    result = _load(kind)
    return result if isinstance(result, ImportError) else None


def _kernels(kind: Kind) -> ModuleType:
    result = _load(kind)
    if isinstance(result, ImportError):
        raise result
    return result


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
    from ._device import device_index

    return _device_session(device_index(device))


@functools.cache
def _device_session(index: int) -> object:
    """The process-wide ``DeviceSession`` of GPU ``index`` (created once).

    Sessions are cached because constructing a ``DeviceContext`` per call
    leaked Metal command queues and crashed long training loops after ~1000
    steps.
    """
    return gpu_kernels().DeviceSession(index)
