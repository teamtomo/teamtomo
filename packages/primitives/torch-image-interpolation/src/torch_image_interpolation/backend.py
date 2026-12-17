"""Select the implementation behind the sampling / insertion functions.

Two backends exist:

* ``"reference"`` -- the pure-PyTorch reference implementation
  (``grid_sample`` / ``index_put_``); always available.
* ``"mojo"`` -- fused Mojo kernels (CPU: multithreaded; GPU: one thread per
  sample). Installed with the package on Linux and Apple Silicon macOS, and
  supports float32 / complex64 data.

The default, ``"auto"``, uses the Mojo kernels whenever they can serve the
call, and falls back to the reference backend otherwise, so every function
keeps working: for inputs they don't support, where they are not installed,
where they failed to build or load, and in a process forked after they were
loaded. A
``MojoFallbackWarning`` says why and how to fix it, once per process and
reason, whenever that costs speed (``TEAMTOMO_MOJO_QUIET=1`` silences it,
``TEAMTOMO_MOJO_STRICT=1`` makes it an error). The initial value can be
set with the ``TORCH_IMAGE_INTERPOLATION_BACKEND`` environment variable.

>>> import torch_image_interpolation as tii
>>> tii.set_backend("reference")  # the reference implementation, process-wide
>>> with tii.use_backend("mojo"):  # require the Mojo kernels, in this thread
...     ...

``"torch"``, the reference backend's name up to 0.6.0, is still accepted (in
`set_backend`, `use_backend` and the environment variable) with a
``DeprecationWarning``.
"""

from __future__ import annotations

import contextvars
import os
import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

Backend = Literal["auto", "reference", "mojo"]
_VALID: tuple[str, ...] = ("auto", "reference", "mojo")
# old names still accepted, with a DeprecationWarning: old -> new
_DEPRECATED: dict[str, str] = {"torch": "reference"}
_ENV = "TORCH_IMAGE_INTERPOLATION_BACKEND"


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
    "torch_image_interpolation_backend", default=None
)


def get_backend() -> str:
    """Backend in effect here: ``"auto"``, ``"reference"`` or ``"mojo"``."""
    return _override.get() or _default


def set_backend(name: Backend) -> None:
    """Set the backend for the whole process.

    ``"mojo"`` raises at call time if the kernels are unavailable or an input
    is unsupported, instead of falling back. A surrounding `use_backend`
    block still takes precedence.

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


def mojo_available(device: str | torch.device = "cpu") -> bool:
    """Return True if the Mojo kernels compile and load for ``device``.

    The first call for a device kind triggers the (cached) compile. ``cuda`` and
    ``mps`` share the GPU kernels.

    Parameters
    ----------
    device : str | torch.device
        Device whose kernels to check, e.g. ``"cpu"``, ``"cuda:0"`` or
        ``"mps"``.

    Returns
    -------
    bool
        Whether the kernels for ``device`` can be used.
    """
    from ._mojo_backend import kernels_available

    device_type = torch.device(device).type
    if device_type == "cpu":
        return kernels_available("cpu")
    return kernels_available("gpu")
