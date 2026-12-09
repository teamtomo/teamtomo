"""Select the implementation behind every function of the package.

Two backends compute the same results:

* ``"mojo"`` -- the Mojo kernels (multithreaded on the CPU, one thread per
  sample on a GPU). Installed with the package on Linux and Apple Silicon
  macOS, and built on first use.
* ``"torch"`` -- the same operations in plain torch. Always available, slower,
  and differentiable to any order.

The default, ``"auto"``, uses the Mojo kernels and falls back to torch when
they can't be used: they are not installed, they failed to build or load (a
warning says why, once), the process was forked after they were loaded, or an
input belongs to a ``torch.func`` transform or to forward-mode autodiff, which
the kernels don't support. ``"mojo"`` raises instead of falling back.

The initial setting comes from the ``TORCH_FOURIER_SLICE_BACKEND`` environment
variable.

>>> import torch_fourier_slice as tfs
>>> tfs.set_backend("torch")  # for the whole process
>>> with tfs.use_backend("mojo"):  # for this block, in this thread
...     ...

:mod:`torch_fourier_slice.reference` holds every function pinned to the torch
backend.
"""

from __future__ import annotations

import contextvars
import os
import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

import torch

from ._backend import _loader
from ._backend._mojo_build import MojoNotInstalledError

if TYPE_CHECKING:
    from collections.abc import Iterator

Backend = Literal["auto", "torch", "mojo"]
_VALID: tuple[str, ...] = ("auto", "torch", "mojo")
_ENV = "TORCH_FOURIER_SLICE_BACKEND"


def _validated(name: str, source: str) -> str:
    if name not in _VALID:
        raise ValueError(f"{source} must be one of {_VALID}, got {name!r}")
    return name


_default: str = _validated(os.environ.get(_ENV, "auto").lower(), _ENV)
# `use_backend` overrides the default per thread / async task
_override: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "torch_fourier_slice_backend", default=None
)


def get_backend() -> str:
    """Backend in effect here: ``"auto"``, ``"torch"`` or ``"mojo"``."""
    return _override.get() or _default


def set_backend(name: Backend) -> None:
    """Set the backend for the whole process.

    A surrounding :func:`use_backend` block still takes precedence.
    """
    global _default
    _default = _validated(name, "backend")


@contextmanager
def use_backend(name: Backend) -> Iterator[None]:
    """Select a backend within a ``with`` block.

    Applies to the current thread (or async task) only, so concurrent blocks
    don't disturb each other.
    """
    token = _override.set(_validated(name, "backend"))
    try:
        yield
    finally:
        _override.reset(token)


class MojoFallbackWarning(RuntimeWarning):
    """The Mojo kernels are installed but unusable; the torch backend runs."""


# (kernel kind, process) pairs that have been warned about
_warned: set[tuple[str, int]] = set()


def _warn_fallback(kind: _loader.Kind, error: ImportError) -> None:
    """Say once per process and kernel kind (CPU or GPU) why they aren't used.

    Not for a missing ``mojo`` package: that is the normal state of platforms
    without wheels for it.
    """
    key = (kind, os.getpid())
    if isinstance(error, MojoNotInstalledError) or key in _warned:
        return
    _warned.add(key)
    warnings.warn(
        "torch-fourier-slice is using its slower torch backend, because the "
        f"Mojo {kind} kernels are unavailable: {error}",
        MojoFallbackWarning,
        stacklevel=5,
    )


def _in_forward_ad(tensor: torch.Tensor) -> bool:
    forward_ad = torch.autograd.forward_ad
    if getattr(forward_ad, "_current_level", -1) < 0:
        return False
    return forward_ad.unpack_dual(tensor).tangent is not None


def _unusable_reason(tensors: tuple[torch.Tensor | None, ...]) -> str | None:
    """Why the Mojo kernels can't run this call, or None if they can."""
    on_gpu = False
    for tensor in tensors:
        if tensor is None:
            continue
        if torch._C._functorch.is_functorch_wrapped_tensor(tensor):
            return "the Mojo kernels don't support torch.func transforms"
        if _in_forward_ad(tensor):
            return "the Mojo kernels don't support forward-mode autodiff"
        device_type = tensor.device.type
        if device_type not in ("cpu", "cuda", "mps"):
            return f"the Mojo kernels don't support {device_type!r} tensors"
        on_gpu = on_gpu or device_type != "cpu"
    # CPU and GPU kernels are separate builds: a broken GPU compiler (e.g. no
    # Metal Toolchain) leaves the CPU kernels usable
    kind: _loader.Kind = "gpu" if on_gpu else "cpu"
    error = _loader.load_error(kind)
    if error is not None:
        _warn_fallback(kind, error)
        return f"the Mojo {kind} kernels are unavailable: {error}"
    return None


def use_mojo(*tensors: torch.Tensor | None) -> bool:
    """Decide whether a call with these tensor arguments runs on the Mojo kernels.

    Raises ``RuntimeError`` when the ``"mojo"`` backend is selected and can't
    serve the call.
    """
    backend = get_backend()
    if backend == "torch":
        return False
    reason = _unusable_reason(tensors)
    if reason is None:
        return True
    if backend == "mojo":
        raise RuntimeError(f"backend 'mojo' was requested, but {reason}")
    return False
