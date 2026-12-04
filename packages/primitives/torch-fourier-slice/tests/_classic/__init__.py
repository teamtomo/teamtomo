"""Frozen copy of the classic torch implementation, as a test oracle.

torch-fourier-slice's API before the Mojo kernels became the main backend:
fftshifted rfft layout, 2D lines posed by rotation matrices, and the standalone
``transform_slice_2d``. The tests compare the new
API with it, to show the switch changes only what the changelog lists. Not part
of the package.
"""

from .project import project_2d_to_1d, project_3d_to_2d, project_3d_to_2d_multichannel
from .slice_extraction import (
    extract_central_slices_rfft_2d,
    extract_central_slices_rfft_3d,
    extract_central_slices_rfft_3d_multichannel,
    transform_slice_2d,
    transform_slice_2d_multichannel,
)
from .slice_insertion import (
    insert_central_slices_rfft_3d,
    insert_central_slices_rfft_3d_multichannel,
)

__all__ = [
    "extract_central_slices_rfft_2d",
    "extract_central_slices_rfft_3d",
    "extract_central_slices_rfft_3d_multichannel",
    "insert_central_slices_rfft_3d",
    "insert_central_slices_rfft_3d_multichannel",
    "project_2d_to_1d",
    "project_3d_to_2d",
    "project_3d_to_2d_multichannel",
    "transform_slice_2d",
    "transform_slice_2d_multichannel",
]
