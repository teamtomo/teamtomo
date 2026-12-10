"""The torch_fourier_slice API pinned to its plain-torch backend.

The same functions as :mod:`torch_fourier_slice`, with the same signatures and
results, computed with torch ops instead of the Mojo kernels whatever backend
is selected. Gradients come from autograd rather than the dedicated backward
kernels, so they are available to any order and under ``torch.func``.

:mod:`torch_fourier_slice` falls back to this implementation when the Mojo
kernels can't be used (see :mod:`torch_fourier_slice.backend`). It is also the
reference the kernels are tested against.

The code itself is in ``_slice.py``, ``_line.py`` and ``_rfft.py``.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from .. import backproject as _backproject
from .. import extraction as _extraction
from .. import insertion as _insertion
from .. import project as _project
from ..backend import use_backend

if TYPE_CHECKING:
    from collections.abc import Callable


def _torch_backend(function: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a public function so that it always runs on the torch backend."""

    @functools.wraps(function)
    def reference_function(*args: Any, **kwargs: Any) -> Any:
        with use_backend("torch"):
            return function(*args, **kwargs)

    reference_function.__module__ = __name__
    return reference_function


backproject_2d_to_3d = _torch_backend(_backproject.backproject_2d_to_3d)
backproject_2d_to_3d_multichannel = _torch_backend(
    _backproject.backproject_2d_to_3d_multichannel
)
extract_central_lines_rfft_2d = _torch_backend(
    _extraction.extract_central_lines_rfft_2d
)
extract_central_lines_rfft_2d_multichannel = _torch_backend(
    _extraction.extract_central_lines_rfft_2d_multichannel
)
extract_central_lines_rfft_3d = _torch_backend(
    _extraction.extract_central_lines_rfft_3d
)
extract_central_lines_rfft_3d_multichannel = _torch_backend(
    _extraction.extract_central_lines_rfft_3d_multichannel
)
extract_central_slices_rfft_3d = _torch_backend(
    _extraction.extract_central_slices_rfft_3d
)
extract_central_slices_rfft_3d_multichannel = _torch_backend(
    _extraction.extract_central_slices_rfft_3d_multichannel
)
insert_central_lines_rfft_2d = _torch_backend(_insertion.insert_central_lines_rfft_2d)
insert_central_lines_rfft_2d_multichannel = _torch_backend(
    _insertion.insert_central_lines_rfft_2d_multichannel
)
insert_central_lines_rfft_3d = _torch_backend(_insertion.insert_central_lines_rfft_3d)
insert_central_lines_rfft_3d_multichannel = _torch_backend(
    _insertion.insert_central_lines_rfft_3d_multichannel
)
insert_central_slices_rfft_3d = _torch_backend(_insertion.insert_central_slices_rfft_3d)
insert_central_slices_rfft_3d_multichannel = _torch_backend(
    _insertion.insert_central_slices_rfft_3d_multichannel
)
project_2d_to_1d = _torch_backend(_project.project_2d_to_1d)
project_2d_to_1d_multichannel = _torch_backend(_project.project_2d_to_1d_multichannel)
project_3d_to_2d = _torch_backend(_project.project_3d_to_2d)
project_3d_to_2d_multichannel = _torch_backend(_project.project_3d_to_2d_multichannel)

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
