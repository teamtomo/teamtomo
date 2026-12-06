"""Loading and compilation of the Mojo extension module.

The Mojo kernels live in a single module (`_mojo/fourier_slice_kernels.mojo`)
exposed to Python via Mojo's documented ``mojo.importer`` hook: importing
``fourier_slice_kernels`` compiles it with ``mojo build --emit shared-lib``
(cached in ``_mojo/__mojocache__/``) and loads it.

The module is compiled + loaded once, on the first :func:`kernels` or
:func:`mojo_kernels_available` call; ``torch_fourier_slice`` makes that call when
it is imported. If the ``mojo`` package is missing or the build fails, the error
is stored and raised on use as an ``ImportError``: :func:`mojo_kernels_available`
reports the status, and ``torch_fourier_slice`` falls back to the torch
reference. The one exception is a stale cache (a cached build that can't be
loaded here, or one without GPU support where a GPU is present), which raises
instead, since a fallback would silently cost the Mojo kernels or the GPU.
"""

from __future__ import annotations

import functools
import pathlib
import sys
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

    import torch

_MOJO_DIR = pathlib.Path(__file__).parent / "_mojo"
_CACHE_DIR = _MOJO_DIR / "__mojocache__"


class _StaleKernelCacheError(RuntimeError):
    """The cached build can't serve this machine.

    It either can't be loaded at all (built in another Python environment), or
    lacks the GPU entry points a GPU on this machine needs. Not an
    ``ImportError`` on purpose: ``torch_fourier_slice`` falls back to the
    torch reference on those, and this one should be fixed instead.
    """


def _gpu_present() -> bool:
    import torch

    return torch.cuda.is_available() or torch.backends.mps.is_available()


def _import_kernels() -> ModuleType:
    """Build (or load the cached build of) the kernels.

    Each failure raises with a message that says how to fix it.
    """
    try:
        import mojo.importer  # noqa: F401  (installs the .mojo import hook)
    except ModuleNotFoundError as exc:
        raise ImportError(
            "the Mojo kernels need the mojo and max packages, which "
            "torch-fourier-slice installs on Linux and Apple Silicon macOS"
        ) from exc

    if str(_MOJO_DIR) not in sys.path:
        sys.path.insert(0, str(_MOJO_DIR))
    # Mojo's PythonModuleBuilder.add_type creates the bound type without a
    # __module__, which CPython >=3.12 flags with a DeprecationWarning at load.
    # Suppress it locally so it can't be escalated to an error (e.g. by a test
    # runner's warnings-as-errors filter) and abort the whole extension import.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*has no __module__ attribute",
            category=DeprecationWarning,
        )
        try:
            import fourier_slice_kernels
        except ImportError as exc:
            # A build links the Mojo runtime by its path in the Python environment
            # it was built in (.venv/lib/pythonX.Y/...), so a cached one fails to
            # load once that environment is gone or another Python uses the cache.
            if (
                exc.path
                and pathlib.Path(exc.path).resolve().parent == _CACHE_DIR.resolve()
            ):
                raise _StaleKernelCacheError(
                    "the cached Mojo kernels can't be loaded here (built in "
                    f"another Python environment?); delete {_CACHE_DIR} and "
                    "restart Python to rebuild them"
                ) from exc
            raise

    # A build without a GPU target has no GPU entry points (see PyInit in
    # fourier_slice_kernels.mojo). The importer caches builds by source hash
    # only, so one made on a machine without a GPU (e.g. a cluster login node
    # sharing this environment) can be loaded where a GPU is present.
    if not hasattr(fourier_slice_kernels, "DeviceSession") and _gpu_present():
        raise _StaleKernelCacheError(
            "the cached Mojo kernels were built on a machine without a GPU; "
            f"delete {_CACHE_DIR} and restart Python to rebuild them for this GPU"
        )
    return fourier_slice_kernels


@functools.cache
def _load() -> ModuleType | Exception:
    """The kernels module, or the error that stopped it loading (computed once)."""
    try:
        return _import_kernels()
    except (ImportError, _StaleKernelCacheError) as exc:
        return exc
    except Exception as exc:  # e.g. a RuntimeError from a broken mojo toolchain
        error = ImportError(f"the Mojo kernels failed to build or load: {exc}")
        error.__cause__ = exc
        return error


def kernels() -> ModuleType:
    """Return the loaded Mojo ``fourier_slice_kernels`` module."""
    module = _load()
    if isinstance(module, Exception):
        raise module
    return module


def mojo_kernels_available() -> bool:
    """Return True if the Mojo kernels compiled and loaded on this system."""
    return not isinstance(_load(), Exception)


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
