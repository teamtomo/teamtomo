"""Read EER files into a numpy array."""

import os

import numpy as np
import torch
from tifffile import TiffFile

from . import backend as _backend


def read(
    filename: os.PathLike,
    *,
    super_resolution: int = 1,
    backend: str | None = None,
) -> np.ndarray:
    """
    Read all frames from an EER file.

    Parameters
    ----------
    filename: os.PathLike
        Path to the EER file
    super_resolution: int
        1 (default) renders each frame on the sensor pixels; 2 or 4 also use the
        sub-pixel position of each event (as ``tifffile``'s ``superres=1, 2``).
    backend: str
        ``"auto"``, ``"mojo"`` or ``"reference"`` (see :mod:`eerfile.backend`).

    Returns
    -------
    eer_frames: np.ndarray
        Array of all EER frames: bool, ``(n, h, w)`` (``(h, w)`` for a file with a
        single frame), as ``tifffile`` returns them.
    """
    if _backend.resolve(backend) == "reference":
        return _read_reference(filename, super_resolution)
    from ._render import render_groups

    frames = render_groups(
        filename,
        1,
        super_resolution=super_resolution,
        dtype=torch.uint8,
        backend=backend,
    ).numpy()
    frames = frames.view(np.bool_)
    return frames[0] if frames.shape[0] == 1 else frames


def _read_reference(filename: os.PathLike, super_resolution: int = 1) -> np.ndarray:
    if super_resolution == 1:
        with TiffFile(filename) as tiff:
            eer_frames = tiff.asarray()
        return eer_frames
    from ._render import superres_level

    with TiffFile(filename, superres=superres_level(super_resolution)) as tiff:
        return tiff.asarray()


def read_frames(
    filename: os.PathLike,
    start_frame: int,
    end_frame: int | None = None,
    *,
    super_resolution: int = 1,
    backend: str | None = None,
) -> np.ndarray:
    """
    Read a specific range of frames from an EER file.

    Parameters
    ----------
    filename: os.PathLike
        Path to the EER file
    start_frame: int
        Starting frame index (0-based)
    end_frame: Optional[int]
        Ending frame index (exclusive, 0-based). If None, reads to the end.
    super_resolution: int
        Super-resolution factor (1, 2 or 4), as for :func:`read`.
    backend: str
        ``"auto"``, ``"mojo"`` or ``"reference"`` (see :mod:`eerfile.backend`).

    Returns
    -------
    eer_frames: np.ndarray
        Array of EER frames for the specified range
    """
    if _backend.resolve(backend) == "reference":
        from ._render import superres_level

        level = superres_level(super_resolution)
        kwargs = {"superres": level} if level else {}
        with TiffFile(filename, **kwargs) as tiff:
            # series 0 holds the EER frames only: without it, keys index every
            # page, including an integrated image stored before the frames
            if end_frame is None:
                eer_frames = tiff.asarray(key=slice(start_frame, None), series=0)
            else:
                eer_frames = tiff.asarray(key=slice(start_frame, end_frame), series=0)
        return eer_frames
    from ._render import read_layout, render_frame_groups

    n = read_layout(filename).n_frames
    indices = range(n)[slice(start_frame, end_frame)]
    frames = render_frame_groups(
        filename,
        [[i] for i in indices],
        factor=super_resolution,
        dtype=torch.uint8,
        backend=backend,
    ).numpy()
    frames = frames.view(np.bool_)
    return frames[0] if frames.shape[0] == 1 else frames
