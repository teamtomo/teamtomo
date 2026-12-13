"""Refine peak positions by fitting Gaussian models around initial coordinates."""

from typing import Any, Literal, Union

import numpy as np
import pandas as pd
import torch
from torch_subpixel_crop import subpixel_crop_2d, subpixel_crop_3d

# Reading the loss back to the host stalls a GPU, so the stopping criterion is only
# read every few steps there. The fitted values do not depend on this number.
_GPU_STEPS_PER_CONVERGENCE_CHECK = 25


def _as_peak_parameter(
    value: Any, num_peaks: int, device: torch.device
) -> torch.Tensor:
    """Expand a scalar or per-peak parameter to `(num_peaks,)` on `device`."""
    value = torch.as_tensor(value)
    if device.type == "mps" and value.dtype == torch.float64:
        value = value.float()  # no float64 on MPS
    return value.to(device).expand(num_peaks)


def _gaussian_basis(params: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """
    Evaluate 1D Gaussian profiles and their derivatives along each axis.

    Parameters
    ----------
    params : torch.Tensor
        `(n, 1 + 2 * ndim)` array of [amplitude, *centers, *sigmas], with centers
        and sigmas in the order of the box axes.
    coords : torch.Tensor
        `(boxsize, )` array of coordinates along each box axis.

    Returns
    -------
    torch.Tensor
        `(n, ndim, 3, boxsize)` array. The third dimension is the profile, its
        derivative w.r.t. the center and its derivative w.r.t. sigma.
    """
    ndim = params.shape[-1] // 2
    centers = params[:, 1 : 1 + ndim, None]
    sigmas = params[:, 1 + ndim :, None]
    scaled = (coords - centers) / sigmas
    profiles = torch.exp(-0.5 * scaled * scaled)
    d_center = profiles * scaled / sigmas
    d_sigma = d_center * scaled
    return torch.stack([profiles, d_center, d_sigma], dim=2)


def _gaussian_boxes(amplitudes: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Evaluate Gaussians in their boxes as outer products of 1D profiles."""
    n, ndim, _, boxsize = basis.shape
    boxes = amplitudes
    for axis in range(ndim):
        profile = basis[:, axis, 0].view(n, *[1] * axis, boxsize)
        boxes = boxes[..., None] * profile
    return boxes


def _fit_gaussians(
    boxes: torch.Tensor,
    params: torch.Tensor,
    max_iterations: int,
    learning_rate: float,
    tolerance: float,
    steps_per_check: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fit one axis-aligned Gaussian per box by minimising the mean squared error.

    All boxes are fitted together with Adam, until the mean squared error over all
    boxes is below `tolerance`. The Gaussians are separable, so the gradients are
    contractions of the residual with 1D profiles.

    Parameters
    ----------
    boxes : torch.Tensor
        `(n, boxsize, boxsize)` or `(n, boxsize, boxsize, boxsize)` array of data.
    params : torch.Tensor
        `(n, 1 + 2 * ndim)` array of initial [amplitude, *centers, *sigmas], with
        centers (relative to `boxsize // 2`) and sigmas in the order of the box axes.
    max_iterations : int
        Maximum number of optimization iterations.
    learning_rate : float
        Learning rate for the optimizer.
    tolerance : float
        Mean squared error below which the optimization stops.
    steps_per_check : int, optional
        Number of steps between checks of the stopping criterion on the host. Does
        not change the result. Default is 1 on the CPU and 25 on other devices.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The fitted parameters, and the fitted Gaussians evaluated in the boxes.
    """
    n, boxsize = boxes.shape[:2]
    ndim = boxes.ndim - 1
    device = boxes.device
    if steps_per_check is None:
        steps_per_check = (
            1 if device.type == "cpu" else _GPU_STEPS_PER_CONVERGENCE_CHECK
        )
    params_dtype = params.dtype
    dtype = torch.promote_types(params.dtype, boxes.dtype)
    boxes = boxes.to(dtype)
    params = params.to(dtype, copy=True)
    coords = torch.arange(boxsize, dtype=dtype, device=device) - boxsize // 2

    # Positions of the gradients in the flattened (3, ) * ndim array of contractions
    # of the residual with the basis: exactly one axis uses a derivative
    strides = [3 ** (ndim - 1 - axis) for axis in range(ndim)]
    gradient_idx = torch.tensor([0, *strides, *[2 * s for s in strides]], device=device)

    optimizer = torch.optim.Adam([params], lr=learning_rate)
    for step in range(max_iterations):
        basis = _gaussian_basis(params, coords)
        residual = _gaussian_boxes(params[:, 0], basis) - boxes
        converged = (residual * residual).mean() < tolerance
        if step % steps_per_check == 0 and converged.item():
            break

        # Contract the first box axis and move the result last, once per axis
        contracted = residual
        for axis in range(ndim):
            contracted = contracted.reshape(n, boxsize, -1)
            contracted = (basis[:, axis] @ contracted).mT
        gradient = contracted.reshape(n, 3**ndim).index_select(1, gradient_idx)
        gradient[:, 1:] *= params[:, :1]
        params.grad = gradient * (2 / boxes.numel())

        previous = params.clone()
        optimizer.step()
        # Ensure positive values for amplitude and sigma
        params[:, 0].clamp_(min=0)
        params[:, 1 + ndim :].clamp_(min=0.001)
        # Once converged, stay there until the host next checks
        params.copy_(torch.where(converged, previous, params))

    fitted_boxes = _gaussian_boxes(params[:, 0], _gaussian_basis(params, coords))
    return params.detach().to(params_dtype), fitted_boxes


def _refine_peaks_2d_torch(
    image: torch.Tensor,
    peak_data: torch.Tensor,
    boxsize: int,
    max_iterations: int,
    learning_rate: float,
    tolerance: float,
) -> torch.Tensor:
    """
    Internal function to refine the positions of peaks in a 2D tensor.

    Returns
    -------
    torch.Tensor
        A tensor of shape (n, 5) containing the fitted parameters for each peak.
        Each row contains [amplitude, y, x, sigma_y, sigma_x].
    """
    if len(peak_data) == 0:
        # nothing to fit, and cropping zero boxes fails on MPS
        return peak_data

    # Crop regions around peaks
    coords = peak_data[:, 1:3]
    boxes = subpixel_crop_2d(image, coords, boxsize).detach()

    # Fit offsets from the box centers
    fitted, _ = _fit_gaussians(
        boxes=boxes,
        params=torch.cat(
            [peak_data[:, :1], torch.zeros_like(coords), peak_data[:, 3:]],
            dim=1,
        ).detach(),
        max_iterations=max_iterations,
        learning_rate=learning_rate,
        tolerance=tolerance,
    )
    fitted_params = torch.cat(
        [fitted[:, :1], fitted[:, 1:3] + coords, fitted[:, 3:]], dim=1
    )

    return fitted_params


def refine_peaks_2d(
    image: Any,
    peak_coords: Union[torch.Tensor, np.ndarray, pd.DataFrame],
    boxsize: int,
    max_iterations: int = 1000,
    learning_rate: float = 0.01,
    tolerance: float = 1e-6,
    amplitude: Union[torch.Tensor, float] = 1.0,
    sigma_x: Union[torch.Tensor, float] = 1.0,
    sigma_y: Union[torch.Tensor, float] = 1.0,
    return_as: Literal["torch", "numpy", "dataframe"] = "torch",
) -> torch.Tensor:
    """
    Refine the positions of peaks in a 2D image by fitting 2D Gaussian functions.

    Parameters
    ----------
    image : Any
        A 2D tensor-like object (e.g., torch.Tensor, numpy.ndarray)
        containing the image data.
    peak_coords : torch.Tensor, np.ndarray, or pd.DataFrame
        A tensor-like object of shape (n, 2) containing the initial peak
        coordinates (y, x).
    boxsize : int
        Size of the region to crop around each peak.
    max_iterations : int, optional
        Maximum number of optimization iterations. Default is 1000.
    learning_rate : float, optional
        Learning rate for the optimizer. Default is 0.01.
    tolerance : float, optional
        Convergence tolerance for the optimization. Default is 1e-6.
    amplitude : Union[torch.Tensor, float], optional
        Initial amplitude of the Gaussian. Default is 1.0.
    sigma_x : Union[torch.Tensor, float], optional
        Initial standard deviation in the x direction. Default is 1.0.
    sigma_y : Union[torch.Tensor, float], optional
        Initial standard deviation in the y direction. Default is 1.0.
    return_as : str, optional
        The format of the output. Default is "torch".
        Other options are "numpy" and "dataframe".

    Returns
    -------
    torch.Tensor
        A tensor of shape (n, 5) containing the fitted parameters for each peak.
        Each row contains [amplitude, y, x, sigma_y, sigma_x].
    """
    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image)
    if isinstance(peak_coords, pd.DataFrame):
        amplitude = peak_coords["height"].to_numpy()
        peak_coords = peak_coords[["y", "x"]].to_numpy()
    peak_coords = torch.as_tensor(peak_coords)

    # One column per parameter, on the device of the image
    columns = [amplitude, *peak_coords.unbind(dim=1), sigma_y, sigma_x]
    initial_peak_data = torch.stack(
        [_as_peak_parameter(c, len(peak_coords), image.device) for c in columns],
        dim=-1,
    )

    refined_peak_data = _refine_peaks_2d_torch(
        image=image,
        peak_data=initial_peak_data,
        boxsize=boxsize,
        max_iterations=max_iterations,
        learning_rate=learning_rate,
        tolerance=tolerance,
    )

    if return_as == "torch":
        return refined_peak_data
    elif return_as == "numpy":
        return refined_peak_data.detach().cpu().numpy()
    elif return_as == "dataframe":
        return pd.DataFrame(
            refined_peak_data.detach().cpu().numpy(),
            columns=["amplitude", "y", "x", "sigma_y", "sigma_x"],
        )
    else:
        raise ValueError(f"Invalid return_as value: {return_as}")


def _refine_peaks_3d_torch(
    volume: torch.Tensor,
    peak_data: torch.Tensor,
    boxsize: int,
    max_iterations: int,
    learning_rate: float,
    tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Internal function to refine the positions of peaks in a 3D tensor.

    Parameters
    ----------
    volume : torch.Tensor
        A 3D tensor containing the volume data.
    peak_data : torch.Tensor
        A tensor of shape (n, 7) containing the initial peak parameters.
        Each row contains [amplitude, z, y, x, sigma_z, sigma_y, sigma_x].
    boxsize : int
        Size of the region to crop around each peak.
    max_iterations : int
        Maximum number of optimization iterations.
    learning_rate : float
        Learning rate for the optimizer.
    tolerance : float
        Convergence tolerance for the optimization.

    Returns
    -------
    torch.Tensor
        A tensor of shape (n, 7) containing the refined parameters for each peak.
        Each row contains [amplitude, z, y, x, sigma_z, sigma_y, sigma_x].
    torch.Tensor
        The cropped boxes.
    torch.Tensor
        The fitted Gaussians evaluated in the boxes.
    """
    if len(peak_data) == 0:
        # nothing to fit, and cropping zero boxes fails on MPS
        boxes = volume.new_zeros((0, *[boxsize] * 3))
        return peak_data, boxes, boxes

    # Crop regions around peaks
    coords = peak_data[:, 1:4]
    boxes = subpixel_crop_3d(volume, coords, boxsize).detach()

    # Fit offsets from the box centers
    fitted, fitted_boxes = _fit_gaussians(
        boxes=boxes,
        params=torch.cat(
            [peak_data[:, :1], torch.zeros_like(coords), peak_data[:, 4:]],
            dim=1,
        ).detach(),
        max_iterations=max_iterations,
        learning_rate=learning_rate,
        tolerance=tolerance,
    )
    fitted_params = torch.cat(
        [fitted[:, :1], fitted[:, 1:4] + coords, fitted[:, 4:]], dim=1
    )

    return fitted_params, boxes, fitted_boxes


def refine_peaks_3d(
    volume: Any,
    peak_coords: Union[torch.Tensor, np.ndarray, pd.DataFrame],
    boxsize: int,
    max_iterations: int = 1000,
    learning_rate: float = 0.01,
    tolerance: float = 1e-6,
    amplitude: Union[torch.Tensor, float] = 1.0,
    sigma_x: Union[torch.Tensor, float] = 1.0,
    sigma_y: Union[torch.Tensor, float] = 1.0,
    sigma_z: Union[torch.Tensor, float] = 1.0,
    return_as: Literal["torch", "numpy", "dataframe"] = "torch",
) -> torch.Tensor:
    """
    Refine the positions of peaks in a 3D volume by fitting 3D Gaussian functions.

    Parameters
    ----------
    volume : Any
        A 3D tensor-like object (e.g., torch.Tensor, numpy.ndarray)
        containing the volume data.
    peak_coords : torch.Tensor, np.ndarray, or pd.DataFrame
        A tensor-like object of shape (n, 3) containing the initial peak
        coordinates (z, y, x).
    boxsize : int
        Size of the region to crop around each peak.
    max_iterations : int, optional
        Maximum number of optimization iterations. Default is 1000.
    learning_rate : float, optional
        Learning rate for the optimizer. Default is 0.01.
    tolerance : float, optional
        Convergence tolerance for the optimization. Default is 1e-6.
    amplitude : Union[torch.Tensor, float], optional
        Initial amplitude of the Gaussian. Default is 1.0.
    sigma_x : Union[torch.Tensor, float], optional
        Initial standard deviation in the x direction. Default is 1.0.
    sigma_y : Union[torch.Tensor, float], optional
        Initial standard deviation in the y direction. Default is 1.0.
    sigma_z : Union[torch.Tensor, float], optional
        Initial standard deviation in the z direction. Default is 1.0.
    return_as : str, optional
        The format of the output. Default is "torch".
        Other options are "numpy" and "dataframe".

    Returns
    -------
    torch.Tensor
        A tensor of shape (n, 7) containing the fitted parameters for each peak.
        Each row contains [amplitude, z, y, x, sigma_z, sigma_y, sigma_x].
    """
    if not isinstance(volume, torch.Tensor):
        volume = torch.as_tensor(volume)
    if isinstance(peak_coords, pd.DataFrame):
        amplitude = peak_coords["height"].to_numpy()
        peak_coords = peak_coords[["z", "y", "x"]].to_numpy()
    peak_coords = torch.as_tensor(peak_coords)

    # One column per parameter, on the device of the volume
    columns = [amplitude, *peak_coords.unbind(dim=1), sigma_z, sigma_y, sigma_x]
    initial_peak_data = torch.stack(
        [_as_peak_parameter(c, len(peak_coords), volume.device) for c in columns],
        dim=-1,
    )

    refined_peak_data, boxes, output = _refine_peaks_3d_torch(
        volume=volume,
        peak_data=initial_peak_data,
        boxsize=boxsize,
        max_iterations=max_iterations,
        learning_rate=learning_rate,
        tolerance=tolerance,
    )

    if return_as == "torch":
        return refined_peak_data
    elif return_as == "numpy":
        return refined_peak_data.detach().cpu().numpy()
    elif return_as == "dataframe":
        return pd.DataFrame(
            refined_peak_data.detach().cpu().numpy(),
            columns=["amplitude", "z", "y", "x", "sigma_z", "sigma_y", "sigma_x"],
        )
    elif return_as == "diagnostic":
        # Return the boxes and output for diagnostic purposes
        return {
            "refined_peaks": pd.DataFrame(
                refined_peak_data.detach().cpu().numpy(),
                columns=["amplitude", "z", "y", "x", "sigma_z", "sigma_y", "sigma_x"],
            ),
            "boxes": boxes,
            "output": output,
        }
    else:
        raise ValueError(f"Invalid return_as value: {return_as}")
