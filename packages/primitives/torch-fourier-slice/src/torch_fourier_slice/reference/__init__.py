"""The torch_fourier_slice API pinned to its plain-torch backend.

The same functions as `torch_fourier_slice`, with the same signatures and
results, computed with torch ops instead of the Mojo kernels whatever backend
is selected. Gradients come from autograd rather than the dedicated backward
kernels, so they are available to any order and under ``torch.func``.

`torch_fourier_slice` falls back to this implementation when the Mojo
kernels can't be used (see `torch_fourier_slice.backend`). It is also the
reference the kernels are tested against.

The code itself is in ``_slice.py``, ``_line.py`` and ``_rfft.py``.
`gridding_correction` has no backend and is re-exported as it is, so it is
not in ``__all__``, which lists the pinned functions.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from .. import backproject as _backproject
from .. import extraction as _extraction
from .. import insertion as _insertion
from .. import project as _project
from .._gridding import gridding_correction as gridding_correction
from ..backend import use_backend

if TYPE_CHECKING:
    from collections.abc import Callable


def _reference_backend(function: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a public function so that it always runs on the reference backend."""

    @functools.wraps(function)
    def reference_function(*args: Any, **kwargs: Any) -> Any:
        with use_backend("reference"):
            return function(*args, **kwargs)

    reference_function.__module__ = __name__
    return reference_function


backproject_2d_to_3d = _reference_backend(_backproject.backproject_2d_to_3d)
backproject_2d_to_3d_multichannel = _reference_backend(
    _backproject.backproject_2d_to_3d_multichannel
)
extract_central_lines_rfft_2d = _reference_backend(
    _extraction.extract_central_lines_rfft_2d
)
extract_central_lines_rfft_2d_multichannel = _reference_backend(
    _extraction.extract_central_lines_rfft_2d_multichannel
)
extract_central_lines_rfft_3d = _reference_backend(
    _extraction.extract_central_lines_rfft_3d
)
extract_central_lines_rfft_3d_multichannel = _reference_backend(
    _extraction.extract_central_lines_rfft_3d_multichannel
)
extract_central_slices_rfft_3d = _reference_backend(
    _extraction.extract_central_slices_rfft_3d
)
extract_central_slices_rfft_3d_multichannel = _reference_backend(
    _extraction.extract_central_slices_rfft_3d_multichannel
)
insert_central_lines_rfft_2d = _reference_backend(
    _insertion.insert_central_lines_rfft_2d
)
insert_central_lines_rfft_2d_multichannel = _reference_backend(
    _insertion.insert_central_lines_rfft_2d_multichannel
)
insert_central_lines_rfft_3d = _reference_backend(
    _insertion.insert_central_lines_rfft_3d
)
insert_central_lines_rfft_3d_multichannel = _reference_backend(
    _insertion.insert_central_lines_rfft_3d_multichannel
)
insert_central_slices_rfft_3d = _reference_backend(
    _insertion.insert_central_slices_rfft_3d
)
insert_central_slices_rfft_3d_multichannel = _reference_backend(
    _insertion.insert_central_slices_rfft_3d_multichannel
)
project_2d_to_1d = _reference_backend(_project.project_2d_to_1d)
project_2d_to_1d_multichannel = _reference_backend(
    _project.project_2d_to_1d_multichannel
)
project_3d_to_2d = _reference_backend(_project.project_3d_to_2d)
project_3d_to_2d_multichannel = _reference_backend(
    _project.project_3d_to_2d_multichannel
)

__all__ = [
    "backproject_2d_to_3d",
    "backproject_2d_to_3d_multichannel",
    "extract_central_lines_rfft_2d",
    "extract_central_lines_rfft_2d_multichannel",
    "extract_central_lines_rfft_3d",
    "extract_central_lines_rfft_3d_multichannel",
    "extract_central_slices_rfft_3d",
    "extract_central_slices_rfft_3d_multichannel",
    "insert_central_lines_rfft_2d",
    "insert_central_lines_rfft_2d_multichannel",
    "insert_central_lines_rfft_3d",
    "insert_central_lines_rfft_3d_multichannel",
    "insert_central_slices_rfft_3d",
    "insert_central_slices_rfft_3d_multichannel",
    "project_2d_to_1d",
    "project_2d_to_1d_multichannel",
    "project_3d_to_2d",
    "project_3d_to_2d_multichannel",
]
