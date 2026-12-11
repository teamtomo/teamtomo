"""Viewing directions of poses.

A pose is a zyx rotation matrix ``R`` (acting on zyx column vectors), the
convention of ``torch_fourier_slice.project_3d_to_2d``: the particle image is a
projection along z of the volume actively rotated by ``R``. The direction in the
volume's own frame that is projected along is therefore
``R.T @ (1, 0, 0) == R[0, :]`` (zyx), the *viewing direction*.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = ["viewing_directions"]


def viewing_directions(rotation_matrices: ArrayLike) -> NDArray[np.float64]:
    """Viewing directions of poses, as zyx unit vectors in the volume's frame.

    For a pose ``R`` the image is a projection along z of the volume rotated by
    ``R``, so the direction projected along, in the frame of the unrotated volume,
    is ``R.T @ (1, 0, 0)``: the first row of ``R``.

    Parameters
    ----------
    rotation_matrices : ArrayLike
        ``(..., 3, 3)`` zyx rotation matrices.

    Returns
    -------
    NDArray[np.float64]
        ``(..., 3)`` zyx unit vectors.
    """
    rotation_matrices = np.asarray(rotation_matrices, dtype=np.float64)
    if rotation_matrices.shape[-2:] != (3, 3):
        raise ValueError(
            f"rotation_matrices must have shape (..., 3, 3), "
            f"got {rotation_matrices.shape}"
        )
    return np.ascontiguousarray(rotation_matrices[..., 0, :])
