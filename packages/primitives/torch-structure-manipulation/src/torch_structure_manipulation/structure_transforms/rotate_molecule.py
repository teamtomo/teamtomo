"""Functions for rotating molecular structures."""

import numpy as np
import pandas as pd
import torch

from .utils import df_to_atomxyz, df_to_atomzyx


def apply_rotation(
    df: pd.DataFrame,
    rotation_matrix: np.ndarray | torch.Tensor,
    center_point: tuple[float, float, float] | None = None,
    zyx: bool = True,
) -> pd.DataFrame:
    """Apply a rotation matrix to the structure.

    Parameters
    ----------
    df : pd.DataFrame
        Structure DataFrame with coordinate columns. Columns depend on zyx parameter:
        - If zyx=True: DataFrame must have z, y, x columns
        - If zyx=False: DataFrame must have x, y, z columns
    rotation_matrix : np.ndarray | torch.Tensor
        3x3 rotation matrix that left-multiplies column vectors in the same order
        as the coordinates: zyx if zyx=True (the default), xyz if zyx=False.
    center_point : tuple[float, float, float] | None
        Point to rotate around. Order depends on zyx parameter:
        - If zyx=True: (z, y, x) order
        - If zyx=False: (x, y, z) order
        If None, rotates around origin
    zyx : bool, default=True
        If True, coordinates and the rotation matrix are in (z, y, x) order. If
        False, in (x, y, z) order.

    Returns
    -------
    pd.DataFrame
        DataFrame with rotated coordinates in the same format as input
    """
    if zyx:
        coords = df_to_atomzyx(df)
        rotated_coords = apply_rotation_to_coords(
            coords, rotation_matrix, center_point, zyx=True
        )
        df = df.copy()
        df[["z", "y", "x"]] = rotated_coords.cpu().numpy()
    else:
        coords = df_to_atomxyz(df)
        rotated_coords = apply_rotation_to_coords(
            coords, rotation_matrix, center_point, zyx=False
        )
        df = df.copy()
        df[["x", "y", "z"]] = rotated_coords.cpu().numpy()
    return df


def apply_rotation_to_coords(
    coordinates: torch.Tensor,
    rotation_matrix: np.ndarray | torch.Tensor,
    center_point: tuple[float, float, float] | None = None,
    zyx: bool = True,
) -> torch.Tensor:
    """Apply a rotation matrix to coordinate tensor.

    Parameters
    ----------
    coordinates : torch.Tensor
        Tensor of shape (n_atoms, 3) containing coordinates in (z, y, x) order,
        or (x, y, z) if zyx=False
    rotation_matrix : np.ndarray | torch.Tensor
        3x3 rotation matrix that left-multiplies column vectors in the same order
        as the coordinates: zyx if zyx=True (the default), xyz if zyx=False.
    center_point : tuple[float, float, float] | None
        Point to rotate around. Order depends on zyx parameter:
        - If zyx=True: (z, y, x) order
        - If zyx=False: (x, y, z) order
        If None, rotates around origin
    zyx : bool, default=True
        If True, coordinates, center and matrix are in (z, y, x) order. If False,
        in (x, y, z) order.

    Returns
    -------
    torch.Tensor
        Rotated coordinate tensor in the same order as input
    """
    # Convert to torch tensor if needed
    if isinstance(rotation_matrix, np.ndarray):
        rotation_matrix = torch.from_numpy(rotation_matrix).float()

    # Ensure rotation_matrix is on same device as coordinates
    rotation_matrix = rotation_matrix.to(coordinates.device)

    # Center coordinates if specified
    if center_point is not None:
        center = torch.tensor(
            center_point, dtype=torch.float32, device=coordinates.device
        )
        coordinates = coordinates - center

    # the matrix is in the same order as the coordinates (zyx or xyz)
    rotated_coords = torch.matmul(coordinates, rotation_matrix.T)

    # Translate back if centered
    if center_point is not None:
        rotated_coords = rotated_coords + center

    return rotated_coords
