"""Select the implementation behind every function of the package.

Two backends compute the same results:

* ``"mojo"`` -- the Mojo kernels (multithreaded on the CPU, one thread per
  sample on a GPU). Installed with the package on Linux and Apple Silicon
  macOS, and built on first use.
* ``"reference"`` -- the same operations in plain torch. Always available,
  slower, and differentiable to any order.

The default, ``"auto"``, uses the Mojo kernels and falls back to the reference
backend when they can't be used, so every function keeps working: they are not
installed, they failed to build or load, the process was forked after they were
loaded, or an input belongs to a ``torch.func`` transform or to forward-mode
autodiff, which the kernels don't support. Each of these warns a
`MojoFallbackWarning` once per process, saying why and how to fix it
(``TEAMTOMO_MOJO_QUIET=1`` silences it, ``TEAMTOMO_MOJO_STRICT=1`` makes it an
error). ``"mojo"`` raises instead of falling back.

The initial setting comes from the ``TORCH_FOURIER_SLICE_BACKEND`` environment
variable.

>>> import torch_fourier_slice as tfs
>>> tfs.set_backend("reference")  # for the whole process
>>> with tfs.use_backend("mojo"):  # for this block, in this thread
...     ...

`torch_fourier_slice.reference` holds every function pinned to the
reference backend.

``"torch"``, the reference backend's name on ``main`` before the 0.7.0 release,
is still accepted (in `set_backend`, `use_backend` and the
environment variable) with a ``DeprecationWarning``.
"""

from __future__ import annotations

import contextvars
import os
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from teamtomo_mojo_utils import (
    MojoFallbackError,
    MojoFallbackWarning,
    MojoSlowCallWarning,
    report_slow_call,
)

from ._backend import _loader

if TYPE_CHECKING:
    from collections.abc import Iterator

Backend = Literal["auto", "reference", "mojo"]
_VALID: tuple[str, ...] = ("auto", "reference", "mojo")
# old names still accepted, with a DeprecationWarning: old -> new
_DEPRECATED: dict[str, str] = {"torch": "reference"}
_ENV = "TORCH_FOURIER_SLICE_BACKEND"


def _validated(name: str, source: str, stacklevel: int) -> str:
    """``name`` if valid, its new name if deprecated, else raise ``ValueError``.

    ``stacklevel`` counts from the caller of this function, as for
    `warnings.warn`.
    """
    if name in _DEPRECATED:
        new = _DEPRECATED[name]
        warnings.warn(
            f"{source} {name!r} is deprecated, use {new!r} (the same backend)",
            DeprecationWarning,
            stacklevel=stacklevel + 1,
        )
        return new
    if name not in _VALID:
        raise ValueError(f"{source} must be one of {_VALID}, got {name!r}")
    return name


# warns at import for a deprecated name, attributed to the importing module
_default: str = _validated(os.environ.get(_ENV, "auto").lower(), _ENV, stacklevel=2)
# `use_backend` overrides the default per thread / async task
_override: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "torch_fourier_slice_backend", default=None
)


def get_backend() -> str:
    """Backend in effect here: ``"auto"``, ``"reference"`` or ``"mojo"``."""
    return _override.get() or _default


def set_backend(name: Backend) -> None:
    """Set the backend for the whole process.

    A surrounding `use_backend` block still takes precedence.

    Parameters
    ----------
    name : {"auto", "reference", "mojo"}
        Backend to use: the Mojo kernels with a fallback to the reference
        backend (``"auto"``), the plain-torch ``"reference"`` backend, or the
        Mojo kernels only (``"mojo"``).
    """
    global _default
    _default = _validated(name, "backend", stacklevel=2)


@contextmanager
def use_backend(name: Backend) -> Iterator[None]:
    """Select a backend within a ``with`` block.

    Applies to the current thread (or async task) only, so concurrent blocks
    don't disturb each other.

    Parameters
    ----------
    name : {"auto", "reference", "mojo"}
        Backend to use: the Mojo kernels with a fallback to the reference
        backend (``"auto"``), the plain-torch ``"reference"`` backend, or the
        Mojo kernels only (``"mojo"``).
    """
    # from this generator, past contextlib's __enter__, to the `with` statement
    token = _override.set(_validated(name, "backend", stacklevel=3))
    try:
        yield
    finally:
        _override.reset(token)


__all__ = [
    "Backend",
    "MojoFallbackError",
    "MojoFallbackWarning",
    "MojoSlowCallWarning",
    "get_backend",
    "set_backend",
    "use_backend",
    "use_mojo",
]


@dataclass(frozen=True)
class _Unusable:
    """Why the Mojo kernels can't run a call."""

    reason: str
    # kernels that are unavailable, and why
    kind: _loader.Kind | None = None
    error: ImportError | None = None
    # a performance cliff the caller should hear about: the warning's key, the fix
    key: str | None = None
    fix: str = ""


def _in_forward_ad(tensor: torch.Tensor) -> bool:
    forward_ad = torch.autograd.forward_ad
    if getattr(forward_ad, "_current_level", -1) < 0:
        return False
    return forward_ad.unpack_dual(tensor).tangent is not None


def _unusable_reason(tensors: tuple[torch.Tensor | None, ...]) -> _Unusable | None:
    """Why the Mojo kernels can't run this call, or None if they can."""
    on_gpu = False
    for tensor in tensors:
        if tensor is None:
            continue
        if torch._C._functorch.is_functorch_wrapped_tensor(tensor):
            return _Unusable(
                "the Mojo kernels don't support torch.func transforms",
                key="torch.func",
                fix="Use torch.autograd (loss.backward(), torch.autograd.grad) "
                "instead of torch.func (grad, vmap, jvp, ...) to keep the kernels.",
            )
        if _in_forward_ad(tensor):
            return _Unusable(
                "the Mojo kernels don't support forward-mode autodiff",
                key="forward-ad",
                fix="Use reverse-mode autodiff (torch.autograd) to keep the kernels.",
            )
        device_type = tensor.device.type
        if device_type not in ("cpu", "cuda", "mps"):
            return _Unusable(f"the Mojo kernels don't support {device_type!r} tensors")
        on_gpu = on_gpu or device_type != "cpu"
    kind: _loader.Kind = "gpu" if on_gpu else "cpu"
    error = _loader.load_error(kind)
    if error is not None:
        return _Unusable(
            f"the Mojo {kind} kernels are unavailable: {error}", kind=kind, error=error
        )
    return None


def use_mojo(*tensors: torch.Tensor | None) -> bool:
    """Decide whether a call with these tensor arguments runs on the Mojo kernels.

    Raises ``RuntimeError`` when the ``"mojo"`` backend is selected and can't
    serve the call. The ``"auto"`` backend falls back to the reference backend,
    warning (once per reason) when that costs speed.
    """
    backend = get_backend()
    if backend == "reference":
        return False
    unusable = _unusable_reason(tensors)
    if unusable is None:
        return True
    if backend == "mojo":
        raise RuntimeError(f"backend 'mojo' was requested, but {unusable.reason}")
    if unusable.error is not None and unusable.kind is not None:
        _loader.report_fallback(unusable.kind, unusable.error)
    elif unusable.key is not None:
        report_slow_call(_loader.PACKAGE, unusable.key, unusable.reason, unusable.fix)
    return False
