"""The torch_fourier_slice API in plain torch.

The same functions as :mod:`torch_fourier_slice`, with the same signatures and
results, computed with torch ops instead of the Mojo kernels. Gradients come from
autograd rather than the dedicated backward kernels.

:mod:`torch_fourier_slice` falls back to these functions when the Mojo kernels
can't be built or loaded. They are also the reference the kernels are tested
against.
"""

from .backproject import backproject_2d_to_3d, backproject_2d_to_3d_multichannel
from .extraction import (
    extract_central_lines_rfft_2d,
    extract_central_lines_rfft_2d_multichannel,
    extract_central_lines_rfft_3d,
    extract_central_lines_rfft_3d_multichannel,
    extract_central_slices_rfft_3d,
    extract_central_slices_rfft_3d_multichannel,
)
from .insertion import (
    insert_central_lines_rfft_2d,
    insert_central_lines_rfft_2d_multichannel,
    insert_central_lines_rfft_3d,
    insert_central_lines_rfft_3d_multichannel,
    insert_central_slices_rfft_3d,
    insert_central_slices_rfft_3d_multichannel,
)
from .project import (
    project_2d_to_1d,
    project_2d_to_1d_multichannel,
    project_3d_to_2d,
    project_3d_to_2d_multichannel,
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
