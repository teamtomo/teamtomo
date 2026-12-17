"""A package's Mojo kernel modules, loaded once per process and on first use.

A Mojo-backed package builds two extension modules from its Mojo sources: one
with the CPU kernels and one with the GPU kernels, plus the ``DeviceSession``
holding a device's ``DeviceContext`` (see ``teamtomo_device_session.mojo``).
`KernelLoader` compiles, caches and loads each on its first use, not at
import (see `teamtomo_mojo_utils.build` for where a build is cached and
what it is keyed on). The two are separate builds, so that a broken GPU
compiler leaves the CPU kernels usable, and a machine that never puts a tensor
on a GPU never builds the GPU module.

When a module can't be had -- the ``mojo`` package is not installed, the build
fails, the built library can't be loaded -- the error is kept and returned by
`KernelLoader.load_error`, so that the package can fall back to its torch
implementation. `KernelLoader.report_fallback` says so loudly, with the
cause and a fix, once per process, package and kind of kernels (see
`teamtomo_mojo_utils.fallback`).

A process forked after a module was loaded can't use it: the Mojo runtime's
worker threads don't exist in the child, and a kernel call would wait for them
forever. The module counts as unavailable there (`MojoForkedError`). A
child forked *before* the first use loads its own runtime and is fine, as is
one started with the ``spawn`` or ``forkserver`` method.
"""

from __future__ import annotations

import os
import pathlib
import threading
from typing import TYPE_CHECKING, Literal

from . import build, fallback
from .build import MOJO_INCLUDE_DIR, MojoBuildError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from types import ModuleType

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


class KernelLoader:
    """The CPU and GPU Mojo kernel modules of one package.

    Parameters
    ----------
    source_dir
        The directory holding the package's Mojo sources.
    module_names
        The root file (without ``.mojo``) of each kind of kernels, e.g.
        ``{"cpu": "fourier_slice_cpu", "gpu": "fourier_slice_gpu"}``. The GPU
        module must register ``DeviceSession`` (see `device_session`).
    include_dirs
        Directories the sources import Mojo modules from (``mojo build -I``).
        Defaults to `teamtomo_mojo_utils.build.MOJO_INCLUDE_DIR`, the
        Mojo sources of this package.
    package
        The distribution name of the package, e.g. ``"torch-fourier-slice"``,
        for the fallback warnings.
    """

    def __init__(
        self,
        source_dir: pathlib.Path,
        module_names: Mapping[Kind, str],
        include_dirs: Iterable[pathlib.Path] = (MOJO_INCLUDE_DIR,),
        *,
        package: str,
    ) -> None:
        self.package = package
        self.source_dir = pathlib.Path(source_dir)
        self.module_names = dict(module_names)
        self.include_dirs = tuple(include_dirs)
        self._lock = threading.Lock()
        # per kind: the module or the error that stopped it loading, and the
        # process that loaded it
        self._state: dict[str, tuple[ModuleType | ImportError, int]] = {}
        self._sessions: dict[int, object] = {}
        # separate from `_lock`, which creating a session's module may take
        self._sessions_lock = threading.Lock()

    def _load_extension(self, kind: Kind) -> ModuleType:
        return build.load_extension(
            self.module_names[kind], self.source_dir, self.include_dirs
        )

    def load(self, kind: Kind) -> ModuleType | ImportError:
        """The ``kind`` kernels module, or the reason there is none (computed once).

        Parameters
        ----------
        kind : {"cpu", "gpu"}
            Which kernels: the CPU or the GPU (CUDA and Metal) module.

        Returns
        -------
        ModuleType | ImportError
            The loaded module, or the error that stopped it building or
            loading (a `MojoForkedError` in a process forked after loading).
        """
        state = self._state.get(kind)
        if state is None:
            with self._lock:
                state = self._state.get(kind)
                if state is None:
                    result: ModuleType | ImportError
                    try:
                        result = self._load_extension(kind)
                    except ImportError as exc:
                        result = exc
                    except Exception as exc:  # anything else the toolchain throws
                        result = MojoBuildError(
                            f"the Mojo {kind} kernels failed to build or load: {exc}"
                        )
                        result.__cause__ = exc
                    state = self._state[kind] = (result, os.getpid())
        result, pid = state
        if pid != os.getpid() and not isinstance(result, ImportError):
            return MojoForkedError()
        return result

    def load_error(self, kind: Kind) -> ImportError | None:
        """Why the ``kind`` kernels can't be used in this process, or None.

        Parameters
        ----------
        kind : {"cpu", "gpu"}
            Which kernels: the CPU or the GPU (CUDA and Metal) module.

        Returns
        -------
        ImportError | None
            The error from `load`, or None if the kernels loaded.
        """
        result = self.load(kind)
        return result if isinstance(result, ImportError) else None

    def kernels(self, kind: Kind) -> ModuleType:
        """The loaded ``kind`` kernels module; raises the ``ImportError`` if none.

        Builds and loads it on the first call.

        Parameters
        ----------
        kind : {"cpu", "gpu"}
            Which kernels: the CPU or the GPU (CUDA and Metal) module.

        Returns
        -------
        ModuleType
            The kernels module.
        """
        result = self.load(kind)
        if isinstance(result, ImportError):
            raise result
        return result

    def device_session(self, index: int) -> object:
        """The process-wide GPU ``DeviceSession`` of device ``index``.

        One session (one Mojo ``DeviceContext``) per device index, created once:
        the raw device addresses and the stream handle a GPU entry point
        receives are only valid in the context of the device the tensors live
        on, so a tensor on ``cuda:1`` must not be launched through device 0's
        context. Sessions are cached because constructing a ``DeviceContext``
        per call leaked Metal command queues and crashed long training loops
        after ~1000 steps.

        Parameters
        ----------
        index : int
            Index of the GPU, as in ``torch.device("cuda", index)``.

        Returns
        -------
        object
            The GPU kernels module's ``DeviceSession`` for that device.
        """
        session = self._sessions.get(index)
        if session is None:
            with self._sessions_lock:
                session = self._sessions.get(index)
                if session is None:
                    session = self.kernels("gpu").DeviceSession(index)
                    self._sessions[index] = session
        return session

    def report_fallback(
        self,
        kind: Kind,
        error: ImportError,
        stacklevel: int | None = None,
        *,
        instead: str = fallback.TORCH_BACKEND,
    ) -> None:
        """Report that the package runs on torch because the ``kind`` kernels failed.

        A `teamtomo_mojo_utils.fallback.MojoFallbackWarning` naming the
        cause and a fix, once per process and ``kind``; see
        `teamtomo_mojo_utils.fallback.report_fallback` (which also covers
        ``TEAMTOMO_MOJO_QUIET`` and ``TEAMTOMO_MOJO_STRICT``, and where the
        warning points by default). An explicit ``stacklevel`` counts from the
        caller, as for `warnings.warn`. ``instead`` names what runs in
        place of the kernels, if not the package's pure-torch backend.

        Parameters
        ----------
        kind : {"cpu", "gpu"}
            Which kernels: the CPU or the GPU (CUDA and Metal) module.
        error : ImportError
            Why the kernels can't be used, e.g. from `load_error`.
        stacklevel : int | None
            Frame the warning points at, counted from the caller; by default
            the user's call.
        instead : str
            What runs in place of the kernels.
        """
        name = self.module_names.get(kind, "")
        fallback.report_fallback(
            self.package,
            kind,
            error,
            cache_dirs=build.cache_dirs(name, self.source_dir) if name else (),
            stacklevel=None if stacklevel is None else stacklevel + 1,
            instead=instead,
        )
