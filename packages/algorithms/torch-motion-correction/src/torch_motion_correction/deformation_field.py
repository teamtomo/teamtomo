"""Helper class for representing and evaluating deformation fields.

Terminology disambiguation
--------------------------
- A "field" refers to the `DeformationField` class or an instance of it. These represent
  motion (deformation) parameterizations.
- A "grid" refers to the underlying cubic spline grid (e.g. `CubicCatmullRomGrid3d`)
  that parameterizes the deformation field. These objects perform the actual
  interpolation and evaluation of shifts at coordinates.
- Variables "data" refer to the raw tensor data of shape (2, nt, nh, nw). Both the
    `DeformationField` and the underlying grid classes wrap this tensor data.
"""

from pathlib import Path
from typing import Optional

import einops
import h5py
import pandas as pd
import torch
import torch.nn.functional as F
from torch_cubic_spline_grids import (
    CubicBSplineGrid1d,
    CubicBSplineGrid3d,
    CubicCatmullRomGrid1d,
    CubicCatmullRomGrid3d,
)


def _subtract_mean_shift(data: torch.Tensor) -> torch.Tensor:
    """Remove the mean y shift and the mean x shift from (2, nt, nh, nw) data."""
    return data - torch.mean(data, dim=(1, 2, 3), keepdim=True)


def _spline_basis_1d(
    n_knots: int, positions: torch.Tensor, grid_type: str
) -> torch.Tensor:
    """Return the (m, n_knots) matrix mapping 1D control points to spline values.

    Row i holds the weight of each control point in the spline's value at normalized
    position ``positions[i]``, edge extrapolation included.
    """
    if len(positions) == 0:  # the grids don't take an empty batch
        return positions.new_zeros((0, n_knots))
    grid_class = (
        CubicCatmullRomGrid1d if grid_type == "catmull_rom" else CubicBSplineGrid1d
    )
    identity = torch.eye(n_knots, dtype=positions.dtype, device=positions.device)
    grid = grid_class.from_grid_data(identity).to(positions.device)
    with torch.no_grad():
        return grid(positions[:, None])


def _fit_control_points(
    values: torch.Tensor,
    positions: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    grid_type: str,
) -> torch.Tensor:
    """Return control points whose spline passes through values on a grid of points.

    Parameters
    ----------
    values : torch.Tensor
        (2, mt, mh, mw) shifts at the grid of points given by ``positions``.
    positions : tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Normalized (t, y, x) positions of the points along each axis, each in [0, 1].
    grid_type : str
        "catmull_rom" or "bspline".

    Returns
    -------
    torch.Tensor
        (2, mt, mh, mw) control points, least-squares if a system is singular.
    """
    inverses = [
        torch.linalg.pinv(_spline_basis_1d(len(p), p.to(values), grid_type))
        for p in positions
    ]
    return torch.einsum("ti,hj,wk,cijk->cthw", *inverses, values)


def _knot_values_from_samples_1d(
    n_knots: int, positions: torch.Tensor, n_fit: int | None = None
) -> torch.Tensor:
    """Return the (n_knots, m) matrix taking values at m positions to knot values.

    The knots are evenly spaced over [0, 1], and the m sorted, evenly spaced positions
    lie inside it. Between the outermost positions, the knot values are those of a
    Catmull-Rom spline fitted to the values by least squares, with ``n_fit`` control
    points evenly spaced from the first position to the last. With m of them, the
    default, it passes through the values; with fewer, it averages out their noise.
    Beyond the outermost positions, the spline goes on in a straight line with the
    slope of a least-squares line through all the values, so the noise in the
    outermost values is not extrapolated.
    """
    m = len(positions)
    if m == 1:
        return positions.new_ones((n_knots, 1))
    n_fit = m if n_fit is None else min(max(n_fit, 2), m)
    # Small matrices: build them on the CPU, where every linalg routine exists
    positions = positions.detach().cpu().float()
    knots = torch.linspace(0, 1, n_knots)
    first, last = positions[0], positions[-1]
    inside = knots.clamp(first, last)
    fit = torch.linalg.pinv(
        _spline_basis_1d(n_fit, (positions - first) / (last - first), "catmull_rom")
    )
    spline = _spline_basis_1d(n_fit, (inside - first) / (last - first), "catmull_rom")
    centered = positions - positions.mean()
    slope = centered / centered.square().sum()  # weights of the values in the slope
    return spline @ fit + (knots - inside)[:, None] * slope[None, :]


def _control_points_from_samples(
    values: torch.Tensor,
    positions: tuple[torch.Tensor, torch.Tensor],
    n_fit: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Return Catmull-Rom control points spanning [0, 1] from values sampled inside it.

    Parameters
    ----------
    values : torch.Tensor
        (2, t, mh, mw) shifts at each control point in time, on the grid of points
        given by ``positions``.
    positions : tuple[torch.Tensor, torch.Tensor]
        Normalized, sorted and evenly spaced (y, x) positions of the points along
        each axis, each in [0, 1].
    n_fit : tuple[int, int], optional
        (y, x) number of control points of the spline fitted to the values between
        the outermost points, from 2 to (mh, mw). The default, (mh, mw), passes it
        through the values.

    Returns
    -------
    torch.Tensor
        (2, t, mh, mw) control points. See ``_knot_values_from_samples_1d`` for how
        they follow the values along y and along x.
    """
    n_fit_yx = (None, None) if n_fit is None else n_fit
    y, x = (
        _knot_values_from_samples_1d(len(p), p, n).to(values)
        for p, n in zip(positions, n_fit_yx, strict=True)
    )
    return torch.einsum("hj,wk,ctjk->cthw", y, x, values)


class DeformationField:
    """A spatio-temporal deformation field represented by cubic spline grids.

    Wraps the tensor data along with the grid type and shift units into a convenient
    class. Functional methods are also included for convenience for initializing,
    evaluating, and resampling deformation fields.

    Parameters
    ----------
    data : torch.Tensor
        Deformation field tensor with shape (2, nt, nh, nw) where the first dimension
        corresponds to (y, x) shifts in Angstroms, nt is the number of timepoints,
        and (nh, nw) is the spatial grid resolution.
    grid_type : str
        Interpolation type for the deformation field. One of "catmull_rom" or
        "bspline". Default is "catmull_rom".
    """

    data: torch.Tensor
    grid_type: str
    _grid: CubicCatmullRomGrid3d | CubicBSplineGrid3d

    def __init__(
        self,
        data: torch.Tensor,
        grid_type: str = "catmull_rom",
    ):
        """Initialize deformation field object from tesnor data and grid type.

        Note
        ----
        Deformation field will exist on the same device as the input data tensor. This
        also means the underlying CubicSplineGrid will exist on the same device.
        """
        device = data.device
        self.data = data
        self.grid_type = grid_type

        # CubicSplineGrid.data is a property backed by an nn.Parameter. Passing a
        # Parameter to from_grid_data triggers nn.Module.__setattr__ which tries to
        # register_parameter('data', ...) and conflicts with the property descriptor.
        # We pass a plain tensor (shared storage) to avoid this conflict.
        grid_data = data.data if isinstance(data, torch.nn.Parameter) else data

        if grid_type == "catmull_rom":
            self._grid = CubicCatmullRomGrid3d.from_grid_data(grid_data)
        elif grid_type == "bspline":
            self._grid = CubicBSplineGrid3d.from_grid_data(grid_data)
        else:
            raise ValueError(
                f"Unsupported grid type: {grid_type!r}. "
                "Must be 'catmull_rom' or 'bspline'."
            )
        # from_grid_data registers the interpolation_matrix buffer on CPU (it's a
        # module-level constant). Moving the grid here ensures the buffer follows
        # the data's device when constructed from a non-CPU tensor.
        self._grid = self._grid.to(device)

    # --- Convenience methods for evaluation --------------

    def __call__(self, tyx: torch.Tensor) -> torch.Tensor:
        """Evaluate at normalized (t, y, x) coordinates, preserving gradients."""
        return self._grid(tyx)

    def parameters(self):
        """Return optimizable parameters of the underlying spline grid."""
        return self._grid.parameters()

    @property
    def resolution(self) -> tuple[int, int, int]:
        """Return the resolution of the deformation field as (nt, nh, nw)."""
        _, nt, nh, nw = self.data.shape
        return (nt, nh, nw)

    @property
    def shape(self) -> torch.Size:
        """Return the shape of the deformation field tensor."""
        return self.data.shape

    @property
    def device(self) -> torch.device:
        """Return the device of the deformation field tensor."""
        return self.data.device

    def to(self, device: torch.device | str) -> "DeformationField":
        """Return the deformation field on the specified device.

        Returns ``self`` when already there, so gradients still reach the original
        field's parameters. Otherwise returns a copy, which has its own parameters.

        Parameters
        ----------
        device : torch.device or str
            Target device, e.g. `"cpu"` or `"cuda:0"`.

        Returns
        -------
        DeformationField
            The field on `device`, with the same `grid_type`.
        """
        # Resolve e.g. "cuda" to "cuda:0" before comparing
        if torch.empty(0, device=device).device == self.device:
            return self
        return DeformationField(
            data=self.data.to(device),
            grid_type=self.grid_type,
        )

    def evaluate_at_t(self, t: float, grid_shape: tuple[int, int]) -> torch.Tensor:
        """Evaluate the deformation field at a single timepoint for a spatial grid.

        Parameters
        ----------
        t : float
            Normalized timepoint in [0, 1] at which to evaluate the field.
        grid_shape : tuple[int, int]
            Spatial grid shape as (height, width).

        Returns
        -------
        torch.Tensor
            (2, height, width) tensor of (y, x) shifts in Angstroms.
        """
        h, w = grid_shape
        y = torch.linspace(0, 1, steps=h, device=self.device)
        x = torch.linspace(0, 1, steps=w, device=self.device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        yx_grid = einops.rearrange([yy, xx], "yx h w -> (h w) yx")
        tyx_grid = F.pad(yx_grid, (1, 0), value=t)  # (h*w, 3)
        shifts = self(tyx_grid)  # (h*w, 2)
        return einops.rearrange(shifts, "(h w) yx -> yx h w", h=h, w=w)

    # --- Creating or modifying deformation fields --------------

    def resample(
        self,
        target_resolution: tuple[int, int, int],
        grid_type: str | None = None,
    ) -> "DeformationField":
        """Return a new DeformationField resampled to a target resolution.

        The new field passes through this field's values at its own control points, so
        resampling to the same resolution reproduces the field for either grid type.

        Parameters
        ----------
        target_resolution : tuple[int, int, int]
            Target resolution as (nt, nh, nw).
        grid_type: str | None
            Grid type of the new field. Defaults to this field's grid type.

        Returns
        -------
        DeformationField
            New field resampled to the target resolution.
        """
        grid_type = grid_type if grid_type is not None else self.grid_type
        positions = tuple(
            torch.linspace(0, 1, steps=n, device=self.device) for n in target_resolution
        )
        tt, yy, xx = torch.meshgrid(*positions, indexing="ij")
        tyx = einops.rearrange([tt, yy, xx], "tyx nt nh nw -> nt nh nw tyx")
        values = einops.rearrange(self(tyx), "nt nh nw yx -> yx nt nh nw")
        if grid_type == "catmull_rom":
            # Catmull-Rom control points are the values at the knots
            new_data = values
        else:
            new_data = _fit_control_points(values, positions, grid_type)
        return DeformationField(data=new_data, grid_type=grid_type)

    @classmethod
    def from_frame_shifts(
        cls,
        shifts: torch.Tensor,
        pixel_spacing: float,
        device: torch.device | None = None,
        grid_type: str = "catmull_rom",
    ) -> "DeformationField":
        """Initialize a deformation field from per-frame whole-image shifts.

        Parameters
        ----------
        shifts : torch.Tensor
            (nt, 2) tensor of (y, x) shifts for each frame in pixels.
        pixel_spacing : float
            Pixel spacing in Angstroms to convert shifts to Angstroms.
        device : torch.device | None
            Device for the output tensor. Defaults to the device of `shifts`.
        grid_type : str
            Grid type. One of "catmull_rom" or "bspline". Default is "catmull_rom".

        Returns
        -------
        DeformationField
            Deformation field with shape (2, nt, 1, 1).
        """
        if device is None:
            device = shifts.device
        data = einops.rearrange(shifts * pixel_spacing, "t c -> c t 1 1").to(device)
        if grid_type != "catmull_rom":
            # The shifts are the field's values at the frames, not its control points
            frames = torch.linspace(0, 1, steps=data.shape[1], device=device)
            single = torch.zeros(1, device=device)
            data = _fit_control_points(data, (frames, single, single), grid_type)
        return cls(data=data, grid_type=grid_type)

    @classmethod
    def from_initial_field(
        cls,
        resolution: tuple[int, int, int],
        initial_field: Optional["DeformationField"],
        grid_type: str,
        device: torch.device,
    ) -> tuple["DeformationField", "DeformationField"]:
        """Create a new optimizable field and a frozen base field.

        The new (optimizable) field starts at zero shifts. The base field holds the
        (resampled) shifts from `initial_field`, or zeros if `initial_field` is
        None.

        Parameters
        ----------
        resolution : tuple[int, int, int]
            (nt, nh, nw) control-point resolution for both fields.
        initial_field : DeformationField or None
            Existing field to use as the frozen base. When None the base field
            starts at zero shifts.
        grid_type : str
            "catmull_rom" or "bspline".
        device : torch.device
            Device to place both fields on.

        Returns
        -------
        new_field : DeformationField
            Zero-initialised, optimisable field. Pass `.parameters()` to an
            optimizer.
        base_field : DeformationField
            Frozen field holding the initial (resampled) shifts.
        """
        if grid_type not in ("catmull_rom", "bspline"):
            raise ValueError(
                f"Unsupported grid type: {grid_type!r}. "
                "Must be 'catmull_rom' or 'bspline'."
            )
        grid_class = (
            CubicCatmullRomGrid3d if grid_type == "catmull_rom" else CubicBSplineGrid3d
        )

        new_raw_grid = grid_class(resolution=resolution, n_channels=2).to(device)
        new_field = cls(data=next(new_raw_grid.parameters()), grid_type=grid_type)
        new_field._grid = new_raw_grid

        if initial_field is None:
            base_data = torch.zeros(size=(2, *resolution), device=device)
        else:
            # The base is frozen, so it should carry no autograd history
            with torch.no_grad():
                resampled = initial_field.resample(resolution, grid_type=grid_type)
                base_data = _subtract_mean_shift(resampled.data.to(device))
        base_raw_grid = grid_class.from_grid_data(base_data).to(device)
        base_field = cls(data=base_data, grid_type=grid_type)
        base_field._grid = base_raw_grid

        return new_field, base_field

    # --- Input/Output methods --------------

    def to_csv(self, output_path: str | Path) -> None:
        """Write the deformation field to a CSV file.

        Parameters
        ----------
        output_path : str or Path
            Destination CSV path. Parent directories are created if needed.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = self.data.detach().cpu()
        _, t, h, w = data.shape
        t_idx, h_idx, w_idx = torch.meshgrid(
            torch.arange(t), torch.arange(h), torch.arange(w), indexing="ij"
        )
        df = pd.DataFrame(
            {
                "t": t_idx.flatten().numpy(),
                "h": h_idx.flatten().numpy(),
                "w": w_idx.flatten().numpy(),
                "y_shift": data[0].flatten().numpy(),
                "x_shift": data[1].flatten().numpy(),
            }
        )
        df.to_csv(output_path, index=False)

    def to_hdf5(self, output_path: str | Path) -> None:
        """Write the deformation field to an HDF5 file.

        Note
        ----
        HDF5 file format has the following structure:
        - Root group
            - data (dataset): shape (2, nt, nh, nw), dtype float32
            - Attributes:
                - grid_type: string, either "catmull_rom" or "bspline"
                - shift_units: string, "angstroms"

        Parameters
        ----------
        output_path : str or Path
            Destination HDF5 path. Parent directories are created if needed.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = self.data.detach().cpu().numpy()
        with h5py.File(output_path, "w") as f:
            f.create_dataset("data", data=data)
            f["data"].attrs["grid_type"] = self.grid_type
            f["data"].attrs["shift_units"] = "angstroms"

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        device: torch.device | None = None,
        grid_type: str = "catmull_rom",
    ) -> "DeformationField":
        """Load a DeformationField from a CSV file written by `to_csv`.

        Parameters
        ----------
        csv_path : str or Path
            Path to the input CSV file.
        device : torch.device, optional
            Device for the output tensor.
        grid_type : str
            Interpolation type. Default is 'catmull_rom'.

        Returns
        -------
        DeformationField
        """
        df = pd.read_csv(csv_path)

        unique_t = sorted(df["t"].unique())
        unique_h = sorted(df["h"].unique())
        unique_w = sorted(df["w"].unique())
        t_to_idx = {v: i for i, v in enumerate(unique_t)}
        h_to_idx = {v: i for i, v in enumerate(unique_h)}
        w_to_idx = {v: i for i, v in enumerate(unique_w)}

        t, h, w = len(unique_t), len(unique_h), len(unique_w)
        data = torch.zeros((2, t, h, w), dtype=torch.float32)
        t_idxs = df["t"].map(t_to_idx).to_numpy()
        h_idxs = df["h"].map(h_to_idx).to_numpy()
        w_idxs = df["w"].map(w_to_idx).to_numpy()
        data[0, t_idxs, h_idxs, w_idxs] = torch.tensor(
            df["y_shift"].to_numpy(), dtype=torch.float32
        )
        data[1, t_idxs, h_idxs, w_idxs] = torch.tensor(
            df["x_shift"].to_numpy(), dtype=torch.float32
        )
        if device is not None:
            data = data.to(device)
        return cls(data=data, grid_type=grid_type)

    @classmethod
    def from_hdf5(
        cls,
        hdf5_path: str | Path,
        device: torch.device | None = None,
    ) -> "DeformationField":
        """Load a DeformationField from an HDF5 file written by `to_hdf5`.

        Parameters
        ----------
        hdf5_path : str or Path
            Path to the input HDF5 file.
        device : torch.device, optional
            Device for the output tensor.

        Returns
        -------
        DeformationField
        """
        with h5py.File(hdf5_path, "r") as f:
            data = torch.tensor(f["data"][:], dtype=torch.float32)
            grid_type = f["data"].attrs["grid_type"]
        if device is not None:
            data = data.to(device)
        return cls(data=data, grid_type=grid_type)
