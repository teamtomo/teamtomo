"""Utility functions for etomo file processing and DataFrame conversion."""

import os
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .data_model.etomo_data import EtomoDataFile  # break circular import


def validate_directory(directory: str | Path) -> None:
    """Validate that a directory exists and is accessible.

    Parameters
    ----------
    directory : str or Path
        Path to the directory to validate

    Raises
    ------
    ValueError
        If directory doesn't exist or is not a directory
    """
    directory = Path(directory)
    if not directory.exists():
        raise ValueError(f"Directory does not exist: {directory}")
    if not directory.is_dir():
        raise ValueError(f"Path is not a directory: {directory}")


def read_tlt(file: os.PathLike) -> np.ndarray:
    """Read an IMOD tlt file into an (n, ) numpy array.

    Parameters
    ----------
    file : os.PathLike
        Path to the tlt file

    Returns
    -------
    np.ndarray
        Array of tilt angles
    """
    if not os.path.exists(file):
        raise FileNotFoundError(f"File not found: {file}")

    try:
        return np.loadtxt(fname=file, dtype=float).reshape(-1)
    except Exception as e:
        raise ValueError(f"Cannot parse file {file}: {e}") from e


def write_tlt(file: os.PathLike | str, angles: np.ndarray | Sequence[float]) -> None:
    """Write tilt angles to an IMOD tlt file.

    The angles are rounded to 2 decimals, as IMOD does. `.rawtlt` and `.xtilt`
    files have the same format.

    Parameters
    ----------
    file : os.PathLike or str
        Path of the file to write. An existing file is overwritten.
    angles : np.ndarray or sequence of float
        `(n, )` angles in degrees, one for each image of the tilt series.

    Raises
    ------
    ValueError
        If `angles` is not one-dimensional or has NaN or infinite values.
    """
    angles = np.asarray(angles, dtype=float)
    if angles.ndim != 1:
        raise ValueError(f"angles must have shape (n, ), got {angles.shape}")
    if not np.isfinite(angles).all():
        raise ValueError("angles has NaN or infinite values")
    np.savetxt(file, angles, fmt="%7.2f")


def safe_read_tlt(file: os.PathLike) -> np.ndarray | None:
    """Safely read an IMOD tlt file, returning None if it fails.

    Parameters
    ----------
    file : os.PathLike
        Path to the tlt file

    Returns
    -------
    np.ndarray | None
        Array of tilt angles, or None if file doesn't exist or can't be read.
    """
    try:
        return read_tlt(file)
    except (FileNotFoundError, ValueError) as e:
        warnings.warn(f"Skipping {file}: {e}", RuntimeWarning, stacklevel=2)
        return None


def read_xf(file: os.PathLike) -> np.ndarray:
    """Read an IMOD xf file into an (n, 6) numpy array.

    Parameters
    ----------
    file : os.PathLike
        Path to the xf file

    Returns
    -------
    np.ndarray
        Array of transformation parameters with shape (n, 6)
    """
    if not os.path.exists(file):
        raise FileNotFoundError(f"File not found: {file}")

    try:
        return np.loadtxt(fname=file, dtype=float).reshape(-1, 6)
    except Exception as e:
        raise ValueError(f"Cannot parse file {file}: {e}") from e


def write_xf(
    file: os.PathLike | str,
    xf: np.ndarray,
    yx: bool = False,
    idx_tilt: np.ndarray | Sequence[int] | None = None,
    n_images: int | None = None,
) -> None:
    """Write transforms to an IMOD xf file.

    The matrices are rounded to 7 decimals and the shifts to 3, as IMOD does.

    Parameters
    ----------
    file : os.PathLike or str
        Path of the file to write. An existing file is overwritten.
    xf : np.ndarray
        `(n, 2, 3)` matrices as returned by `df_to_xf` and `alignment_to_xf`, or
        `(n, 6)` rows as returned by `read_xf`.
    yx : bool, default False
        Whether `(n, 2, 3)` matrices act on yx coordinates rather than xy. The
        file is the same either way.
    idx_tilt : np.ndarray or sequence of int, optional
        0-based index in the tilt series of the image each transform is for. IMOD
        and RELION expect one line for each image, so the images without a
        transform (e.g. dark images left out by AreTomo) get the identity.
        By default, `xf` has the transforms of all images, in order.
    n_images : int, optional
        Number of images in the tilt series. Required with `idx_tilt`.

    Raises
    ------
    ValueError
        If `xf` has the wrong shape or has NaN or infinite values, or if
        `idx_tilt` and `n_images` don't match it.
    """
    xf = np.asarray(xf, dtype=float)
    if xf.ndim == 3 and xf.shape[1:] == (2, 3):
        if yx:
            xf = xf[:, ::-1, [1, 0, 2]]
        # [[A11, A12, DX], [A21, A22, DY]] -> A11 A12 A21 A22 DX DY
        xf = xf.reshape(-1, 6)[:, [0, 1, 3, 4, 2, 5]]
    elif xf.ndim != 2 or xf.shape[1] != 6:
        raise ValueError(f"xf must have shape (n, 2, 3) or (n, 6), got {xf.shape}")
    if not np.isfinite(xf).all():
        raise ValueError("xf has NaN or infinite values")

    if (idx_tilt is None) != (n_images is None):
        raise ValueError("idx_tilt and n_images must be given together")
    if idx_tilt is not None and n_images is not None:
        idx = np.asarray(idx_tilt, dtype=int)
        if idx.shape != (len(xf),):
            raise ValueError(f"idx_tilt has shape {idx.shape} for {len(xf)} transforms")
        if len(np.unique(idx)) != len(idx):
            raise ValueError("idx_tilt has duplicates")
        if len(idx) and (idx.min() < 0 or idx.max() >= n_images):
            raise ValueError(f"idx_tilt must be between 0 and {n_images - 1}")
        all_xf = np.tile([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], (n_images, 1))
        all_xf[idx] = xf
        xf = all_xf

    np.savetxt(file, xf, fmt="%12.7f" * 4 + "%12.3f" * 2)


def safe_read_xf(file: os.PathLike) -> np.ndarray | None:
    """Safely read an IMOD xf file, returning None if it fails.

    Parameters
    ----------
    file : os.PathLike
        Path to the xf file

    Returns
    -------
    np.ndarray | None
        Array of transformation parameters, or None if file doesn't exist or can't be
        read.
    """
    try:
        return read_xf(file)
    except (FileNotFoundError, ValueError) as e:
        warnings.warn(f"Skipping {file}: {e}", RuntimeWarning, stacklevel=2)
        return None


def etomo_to_dataframe(etomo_data: "EtomoDataFile") -> pd.DataFrame:
    """Convert EtomoDataFile to a pandas DataFrame.

    Parameters
    ----------
    etomo_data : EtomoDataFile
        Parsed etomo alignment data

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - image_path: Path to the specific image in tilt series (e.g., TS_001.st[0])
        - idx_tilt: Index of the tilt image (0-based)
        - tilt_axis_angle: Tilt axis rotation angle
        - rawtlt: Raw tilt angle (degrees)
        - tlt: Processed/corrected tilt angle (degrees)
        - xtilt: per-view x-axis tilt from .xtilt file
        - xaxistilt: global x-axis tilt from tilt.com XAXISTILT (degrees)
        - xf_a11, xf_a12, xf_a21, xf_a22, xf_dx, xf_dy: xf transformation matrix
          elements
        - excluded: Boolean indicating if view was excluded
    """
    n_images = etomo_data.n_images
    basename = etomo_data.basename
    ext = etomo_data.tilt_series_extension

    df = pd.DataFrame(
        {
            "image_path": [f"{basename}.{ext}[{i}]" for i in range(n_images)],
            "idx_tilt": range(n_images),
            "tilt_axis_angle": etomo_data.tilt_axis_angle,
            "rawtlt": _pad_array(etomo_data.rawtlt, n_images),
            "tlt": _pad_array(etomo_data.tlt, n_images),
            "xtilt": _pad_array(etomo_data.xtilt, n_images),
            "xaxistilt": etomo_data.xaxistilt,
            "xf_a11": _pad_transform(etomo_data.xf, n_images, 0),
            "xf_a12": _pad_transform(etomo_data.xf, n_images, 1),
            "xf_a21": _pad_transform(etomo_data.xf, n_images, 2),
            "xf_a22": _pad_transform(etomo_data.xf, n_images, 3),
            "xf_dx": _pad_transform(etomo_data.xf, n_images, 4),
            "xf_dy": _pad_transform(etomo_data.xf, n_images, 5),
            "excluded": [
                i in etomo_data.excluded_views for i in range(1, n_images + 1)
            ],
        }
    )

    return df


def _pad_array(data: np.ndarray | None, n_images: int) -> list:
    """Pad array to n_images length with NaN.

    Parameters
    ----------
    data : np.ndarray | None
        Array to pad, or None
    n_images : int
        Target length

    Returns
    -------
    list
        Padded list of length n_images
    """
    if data is None:
        return [np.nan] * n_images

    result = [np.nan] * n_images
    for i, val in enumerate(data[:n_images]):
        result[i] = float(val)
    return result


def _pad_transform(data: np.ndarray | None, n_images: int, col: int) -> list:
    """Pad transform column to n_images length with NaN.

    Parameters
    ----------
    data : np.ndarray | None
        Transform array with shape (n, 6), or None
    n_images : int
        Target length
    col : int
        Column index to extract (0-5)

    Returns
    -------
    list
        Padded list of length n_images
    """
    if data is None:
        return [np.nan] * n_images

    result = [np.nan] * n_images
    for i, row in enumerate(data[:n_images]):
        result[i] = float(row[col])
    return result
