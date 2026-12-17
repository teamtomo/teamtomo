"""Select the decoder behind `eerfile.read`, `eerfile.render` etc.

Two decoders exist:

* ``"reference"`` -- ``tifffile`` + ``imagecodecs``: each frame is decoded to an
  image, then frames are summed with numpy. Always available, and the one
  eerfile 0.0.4 used.
* ``"mojo"`` -- the native Mojo decoder: decodes, renders and sums the frames
  in one fused, multithreaded pass on CPU, or on a CUDA / Apple GPU, writing
  the grouped output directly. Installed with the package on Linux and Apple
  Silicon macOS. Its output is bit-identical to the reference.

The default, ``"auto"``, uses the Mojo decoder whenever it can serve the call
and falls back to the reference decoder otherwise: where it is not installed,
where it failed to build or load, in a process forked after it was loaded, and
for files it does not read (frames stored in more than one strip). When the
kernels can't be used, a ``MojoFallbackWarning`` says why and how to fix it,
once per process (``TEAMTOMO_MOJO_QUIET=1`` silences it,
``TEAMTOMO_MOJO_STRICT=1`` makes it an error). The initial value
can be set with the ``EERFILE_BACKEND`` environment variable.

>>> import eerfile
>>> eerfile.set_backend("reference")  # process-wide
>>> with eerfile.use_backend("mojo"):  # require the Mojo decoder, in this thread
...     ...
"""

from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator

Backend = Literal["auto", "mojo", "reference"]
_VALID: tuple[str, ...] = ("auto", "mojo", "reference")
_ENV = "EERFILE_BACKEND"


def _validated(name: str, source: str) -> str:
    if name not in _VALID:
        raise ValueError(f"{source} must be one of {_VALID}, got {name!r}")
    return name


_default: str = _validated(os.environ.get(_ENV, "auto").lower(), _ENV)
# `use_backend` overrides the default per thread / async task
_override: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "eerfile_backend", default=None
)


def get_backend() -> str:
    """Backend in effect here: ``"auto"``, ``"mojo"`` or ``"reference"``."""
    return _override.get() or _default


def set_backend(name: Backend) -> None:
    """Set the backend for the whole process.

    ``"mojo"`` raises at call time if the Mojo decoder is unavailable or can't
    read the file, instead of falling back. A surrounding `use_backend`
    block still takes precedence.

    Parameters
    ----------
    name : {"auto", "reference", "mojo"}
        Backend to use: the Mojo decoder with a fallback to the reference
        decoder (``"auto"``), the ``"reference"`` decoder, or the Mojo decoder
        only (``"mojo"``).
    """
    global _default
    _default = _validated(name, "backend")


@contextmanager
def use_backend(name: Backend) -> Iterator[None]:
    """Select a backend within a ``with`` block (this thread / task only).

    Parameters
    ----------
    name : {"auto", "reference", "mojo"}
        Backend to use: the Mojo decoder with a fallback to the reference
        decoder (``"auto"``), the ``"reference"`` decoder, or the Mojo decoder
        only (``"mojo"``).
    """
    token = _override.set(_validated(name, "backend"))
    try:
        yield
    finally:
        _override.reset(token)


def resolve(name: str | None) -> str:
    """The backend a call uses: its own ``backend=`` argument, else the setting."""
    return get_backend() if name is None else _validated(name, "backend")


def mojo_available(device: str | torch.device = "cpu") -> bool:
    """Return True if the Mojo decoder compiles and loads for ``device``.

    The first call for a device kind triggers the (cached) compile. ``cuda``
    and ``mps`` share the GPU kernels.

    Parameters
    ----------
    device : str | torch.device
        Device whose decoder to check, e.g. ``"cpu"``, ``"cuda:0"`` or
        ``"mps"``.

    Returns
    -------
    bool
        Whether the Mojo decoder for ``device`` can be used.
    """
    from ._mojo_backend import kernels_available

    if torch.device(device).type == "cpu":
        return kernels_available("cpu")
    return kernels_available("gpu")
