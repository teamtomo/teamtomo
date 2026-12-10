"""Names removed in 0.7.0, kept so that old code is told what to use instead.

A missing name would give a bare ``ImportError: cannot import name ...`` at
import. These import, and raise with the replacement when they are called. The
removed modules (``slice_extraction``, ``slice_insertion``, ``experimental``)
raise at import. To be dropped in 0.8.0.
"""

from __future__ import annotations

from typing import Any, NoReturn

_CHANGELOG = 'See "Changed in 0.7.0" in the torch-fourier-slice README.'


class RemovedInTorchFourierSlice07Error(RuntimeError):
    """A function or module that torch-fourier-slice 0.7.0 removed was used."""


def removed_module(name: str) -> NoReturn:
    """Raise for the import of a module that 0.7.0 removed."""
    raise ImportError(
        f"torch_fourier_slice.{name} was removed in torch-fourier-slice 0.7.0: "
        f"import its functions from torch_fourier_slice instead. {_CHANGELOG}"
    )


def extract_central_slices_rfft_2d(*args: Any, **kwargs: Any) -> NoReturn:
    """Removed in 0.7.0: use :func:`extract_central_lines_rfft_2d`."""
    raise RemovedInTorchFourierSlice07Error(
        "extract_central_slices_rfft_2d was replaced by "
        "extract_central_lines_rfft_2d in torch-fourier-slice 0.7.0, which is "
        "posed by line directions instead of 2D rotation matrices and takes "
        f"the rfft with DC at the array origin. {_CHANGELOG}"
    )


def transform_slice_2d(*args: Any, **kwargs: Any) -> NoReturn:
    """Removed in 0.7.0: pass ``transform_matrix`` to the functions instead."""
    raise RemovedInTorchFourierSlice07Error(
        "transform_slice_2d was removed in torch-fourier-slice 0.7.0: pass "
        "transform_matrix=... to the extraction, insertion, projection or "
        f"backprojection function instead. {_CHANGELOG}"
    )


def transform_slice_2d_multichannel(*args: Any, **kwargs: Any) -> NoReturn:
    """Removed in 0.7.0: pass ``transform_matrix`` to the functions instead."""
    raise RemovedInTorchFourierSlice07Error(
        "transform_slice_2d_multichannel was removed in torch-fourier-slice "
        "0.7.0: pass transform_matrix=... to the multichannel extraction, "
        f"insertion, projection or backprojection function instead. {_CHANGELOG}"
    )
