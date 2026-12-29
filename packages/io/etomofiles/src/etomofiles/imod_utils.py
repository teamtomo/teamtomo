"""IMOD utility functions for working with transformation matrices and file parsing."""

import os
from pathlib import Path
from typing import TypedDict

import mrcfile
import numpy as np
import pandas as pd

from .utils import read_xf


class EdfMetadata(TypedDict):
    """Structure for parsed .edf file metadata."""

    basename: str
    tilt_series_extension: str
    tilt_axis_angle: float | None
    excluded_views: set[int]
    n_images: int


def parse_edf(directory: Path) -> EdfMetadata:
    """Parse IMOD .edf file and extract alignment metadata.

    Parameters
    ----------
    directory : Path
        Directory containing the .edf file and tilt series

    Returns
    -------
    EdfMetadata
        Dictionary containing:
        - basename: Tilt series name
        - tilt_series_extension: File extension (e.g., 'st', 'mrc')
        - tilt_axis_angle: Tilt axis rotation angle (degrees)
        - excluded_views: Set of view indices (1-indexed) to exclude
        - n_images: Total number of images in the tilt series

    Raises
    ------
    FileNotFoundError
        If no .edf file found or tilt series file not found
    ValueError
        If required fields missing or cannot determine image count
    """
    # Find .edf file
    edf_files = list(directory.glob("*.edf"))
    if not edf_files:
        raise FileNotFoundError("No .edf file found")

    edf_file = edf_files[0]

    # Read .edf file
    try:
        with open(edf_file, encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError:
        # Try with latin-1 encoding as fallback
        with open(edf_file, encoding="latin-1") as f:
            content = f.read()

    # Parse .edf content
    basename = None
    tilt_series_extension = None
    tilt_axis_angle = None
    excluded_views: set[int] = set()

    for line in content.splitlines():
        line = line.strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if key == "Setup.DatasetName":
            basename = value
        elif key == "Setup.RawImageStackExt":
            tilt_series_extension = value
        elif key == "Setup.ImageRotationA":
            try:
                tilt_axis_angle = float(value) if value else None
            except ValueError:
                tilt_axis_angle = None
        elif key == "Setup.AxisA.ExcludeProjections":
            if value:
                for part in value.split(","):
                    part = part.strip()
                    if "-" in part:
                        start, end = map(int, part.split("-"))
                        excluded_views.update(range(start, end + 1))
                    elif part.isdigit():
                        excluded_views.add(int(part))

    # Validate required fields
    if not basename:
        raise ValueError("Setup.DatasetName not found in .edf file")
    if not tilt_series_extension:
        raise ValueError("Setup.RawImageStackExt not found in .edf file")

    # Get number of images from MRC header
    ts_file = directory / f"{basename}.{tilt_series_extension}"
    if not ts_file.exists():
        raise FileNotFoundError(f"Tilt series file not found: {ts_file}")

    try:
        with mrcfile.open(ts_file, header_only=True) as mrc:
            n_images = int(mrc.header.nz)
    except Exception as err:
        raise ValueError("Cannot determine number of images from stack") from err

    return EdfMetadata(
        basename=basename,
        tilt_series_extension=tilt_series_extension,
        tilt_axis_angle=tilt_axis_angle,
        excluded_views=excluded_views,
        n_images=n_images,
    )


def parse_tilt_com(directory: Path) -> float | None:
    """Parse XAXISTILT from tilt.com in the etomo directory.

    Parameters
    ----------
    directory : Path
        Etomo directory (same location as the .edf file).

    Returns
    -------
    float | None
        XAXISTILT in degrees, or None if tilt.com is absent or the keyword is not set.
    """
    tilt_com = directory / "tilt.com"
    if not tilt_com.exists():
        return None
    for line in tilt_com.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].upper() == "XAXISTILT":
            try:
                return float(parts[1])
            except ValueError:
                return None
    return None


def df_to_xf(
    data: pd.DataFrame | np.ndarray | os.PathLike,
    yx: bool = False,
) -> np.ndarray:
    """Output xf as numpy array (ntilt, 2, 3).

    Parameters
    ----------
    data : pd.DataFrame, np.ndarray, or PathLike
        Transformation data:
        - DataFrame: Must have columns xf_a11, xf_a12, xf_a21, xf_a22, xf_dx, xf_dy
        - Path: Path to .xf file to read
    yx : bool, default False
        Matrix row ordering:
        - False: [[A11, A12, DX], [A21, A22, DY]] (xy convention)
        - True:  [[A22, A21, DY], [A12, A11, DX]] (yx convention)

    Returns
    -------
    np.ndarray
        Transformation matrices with shape (n_tilts, 2, 3)

    Notes
    -----
    The transformation applies as:
        X' = A11 * X + A12 * Y + DX
        Y' = A21 * X + A22 * Y + DY
    """
    if isinstance(data, pd.DataFrame):
        xf_cols = ["xf_a11", "xf_a12", "xf_a21", "xf_a22", "xf_dx", "xf_dy"]
        if not all(col in data.columns for col in xf_cols):
            raise ValueError(f"DataFrame must contain columns: {xf_cols}")
        xf_data = data[xf_cols].values

    elif isinstance(data, str | Path | os.PathLike):
        # Read from file
        xf_data = read_xf(Path(data))

    else:
        raise TypeError(f"data must be DataFrame or path, got {type(data)}")

    if xf_data is None or len(xf_data) == 0:
        return np.empty((0, 2, 3), dtype=np.float64)

    if xf_data.ndim != 2 or xf_data.shape[1] != 6:
        raise ValueError(f"Transform data must have shape (n, 6), got {xf_data.shape}")

    n_tilts = len(xf_data)

    if yx:
        # yx: [[A22, A21, DY], [A12, A11, DX]]
        # Rearrange columns: [A22, A21, DY, A12, A11, DX]
        reordered = xf_data[:, [3, 2, 5, 1, 0, 4]]

    else:
        # xy [[A11, A12, DX], [A21, A22, DY]]
        # Rearrange columns: [A11, A12, DX, A21, A22, DY]
        reordered = xf_data[:, [0, 1, 4, 2, 3, 5]]

    # Reshape to (n, 2, 3)
    return reordered.reshape(n_tilts, 2, 3)


def alignment_to_xf(
    rotation: float | np.ndarray, shifts: np.ndarray, yx: bool = False
) -> np.ndarray:
    """Make xf matrices from in-plane rotations and shifts.

    The matrices align the images: they move the point at `shifts` to the centre
    of the image and rotate the tilt axis onto the y axis.

    Parameters
    ----------
    rotation : float or np.ndarray
        Angle of the tilt axis in degrees, counterclockwise from the y axis (x to
        the right, y up) as in IMOD: one for all images or `(n, )`.
    shifts : np.ndarray
        `(n, 2)` position in each raw image of the point that is moved to the
        centre, in pixels from the centre of the image. These are `TX` and `TY` in
        AreTomo `.aln` files, and `TiltSeries.sample_translations` of
        `torch-cryo-image-models` divided by the pixel spacing (with `yx=True`).
    yx : bool, default False
        Order of the coordinates of `shifts` and of the matrices:
        - False: [[A11, A12, DX], [A21, A22, DY]] (xy convention)
        - True:  [[A22, A21, DY], [A12, A11, DX]] (yx convention)

    Returns
    -------
    np.ndarray
        Transformation matrices with shape `(n, 2, 3)`, in the order set by `yx`.
    """
    shifts = np.asarray(shifts, dtype=float)
    if shifts.ndim != 2 or shifts.shape[1] != 2:
        raise ValueError(f"shifts must have shape (n, 2), got {shifts.shape}")
    theta = np.deg2rad(np.broadcast_to(rotation, len(shifts)).astype(float))
    cos, sin = np.cos(theta), np.sin(theta)
    # A12 and A21 have opposite signs, so swapping x and y negates the sine
    sin = -sin if yx else sin
    matrices = np.stack([cos, sin, -sin, cos], axis=-1).reshape(-1, 2, 2)
    translations = -np.einsum("nij,nj->ni", matrices, shifts)
    return np.concatenate([matrices, translations[..., None]], axis=-1)


def xf_to_alignment(xf: np.ndarray, yx: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Get in-plane rotations and shifts from xf matrices.

    This is the inverse of `alignment_to_xf`. An `.xf` file can also have a change
    of magnification or a stretch. These are not returned: the rotation is then
    the one closest to the matrix. The shifts are exact in all cases.

    Parameters
    ----------
    xf : np.ndarray
        Transformation matrices with shape `(n, 2, 3)`, as returned by `df_to_xf`.
    yx : bool, default False
        Whether the matrices, and so the returned shifts, are in yx order.

    Returns
    -------
    rotation : np.ndarray
        `(n, )` angles of the tilt axis in degrees, from -180 to 180.
    shifts : np.ndarray
        `(n, 2)` shifts in pixels. See `alignment_to_xf` for both conventions.
    """
    xf = np.asarray(xf, dtype=float)
    if xf.ndim != 3 or xf.shape[1:] != (2, 3):
        raise ValueError(f"xf must have shape (n, 2, 3), got {xf.shape}")
    matrices, translations = xf[..., :2], xf[..., 2:]
    sin = matrices[:, 0, 1] - matrices[:, 1, 0]
    cos = matrices[:, 0, 0] + matrices[:, 1, 1]
    rotation = np.rad2deg(np.arctan2(-sin if yx else sin, cos))
    shifts = -np.linalg.solve(matrices, translations)[..., 0]
    return rotation, shifts
