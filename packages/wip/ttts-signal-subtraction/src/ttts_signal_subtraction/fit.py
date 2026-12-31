"""Fit a 3D density model to tilt images and subtract its projections."""

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch_cryo_image_models import TiltSeries

from ttts_signal_subtraction.project import project_voxels, voxel_projection_matrices
from ttts_signal_subtraction.transfer import (
    apply_transfer,
    fit_transfer,
    lowpass_filter,
    radial_shells,
)


def refine_model(
    model: Callable[[], torch.Tensor],
    voxels: torch.Tensor,
    volume_shape: tuple[int, int, int],
    tilt_series: TiltSeries,
    images: torch.Tensor,
    pixel_spacing: float,
    param_groups: Iterable[dict[str, Any]],
    n_iterations: int = 300,
    tilts_per_iteration: int = 8,
    n_shells: int = 64,
    resolution: float | None = 20.0,
    on_step: Callable[[int, float], None] | None = None,
) -> None:
    """Refine a density model against the tilt images, in place.

    Each step projects the model into a random subset of tilts, fits the
    per-tilt, per-shell transfer T in closed form (`fit_transfer`) and takes
    an Adam step on the relative residual |I - T P|^2, low-passed to
    `resolution`. T absorbs CTF, dose filtering and scale, so the model only
    has to describe the shape of the density.

    Parameters
    ----------
    model: Callable[[], torch.Tensor]
        Returns the `(n,)` density at `voxels`, differentiable in the
        parameters of `param_groups`.
    voxels: torch.Tensor
        `(n, 3)` zyx voxel indices of the density, in a volume of
        `volume_shape` at `pixel_spacing`.
    volume_shape: tuple[int, int, int]
        Shape of the model volume, centred on the tilt series' rotation
        centre.
    tilt_series: TiltSeries
        Alignment of the tilt series (global alignment only is used).
    images: torch.Tensor
        `(t, h, w)` preprocessed tilt images at `pixel_spacing`.
    pixel_spacing: float
        Pixel spacing of images and model, in Angstroms.
    param_groups: Iterable[dict[str, Any]]
        Adam parameter groups, each with its own `lr`.
    n_iterations: int
        Refinement steps.
    tilts_per_iteration: int
        Tilts projected per step.
    n_shells: int
        Radial shells of the transfer function.
    resolution: float | None
        The residual is measured only up to 1 / resolution, in Angstroms.
        None fits all frequencies.
    on_step: Callable[[int, float], None] | None
        Called after each step with the step index and the residual.
    """
    matrices = voxel_projection_matrices(tilt_series, volume_shape, pixel_spacing)
    images_rfft = torch.fft.rfft2(images)
    shells = radial_shells(images.shape[-2:], n_shells, images.device)
    weight = lowpass_filter(
        images.shape[-2:], pixel_spacing, resolution, images.device
    ).square()
    optimiser = torch.optim.Adam(list(param_groups))
    for i in range(n_iterations):
        tilts = torch.randperm(len(images))[:tilts_per_iteration].to(images.device)
        projections_rfft = torch.fft.rfft2(
            project_voxels(model(), voxels, matrices[tilts], images.shape[-2:])
        )
        transfer = fit_transfer(
            images_rfft[tilts], projections_rfft.detach(), shells, n_shells
        )
        residual = images_rfft[tilts] - apply_transfer(
            projections_rfft, transfer, shells
        )
        loss = (residual.abs().square() * weight).mean() / (
            images_rfft[tilts].abs().square() * weight
        ).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if on_step is not None:
            on_step(i, loss.item())


@torch.no_grad()
def subtract_model(
    density: torch.Tensor,
    voxels: torch.Tensor,
    volume_shape: tuple[int, int, int],
    tilt_series: TiltSeries,
    images: torch.Tensor,
    pixel_spacing: float,
    n_shells: int = 64,
    resolution: float | None = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project a density model, fit it to each tilt and subtract it.

    Parameters
    ----------
    density: torch.Tensor
        `(n,)` model density at `voxels`.
    voxels: torch.Tensor
        `(n, 3)` zyx voxel indices, in a volume of `volume_shape` at
        `pixel_spacing`.
    volume_shape: tuple[int, int, int]
        Shape of the model volume.
    tilt_series: TiltSeries
        Alignment of the tilt series.
    images: torch.Tensor
        `(t, h, w)` preprocessed tilt images at `pixel_spacing`.
    pixel_spacing: float
        Pixel spacing of images and model, in Angstroms.
    n_shells: int
        Radial shells of the per-tilt transfer; 1 fits a single scale.
    resolution: float | None
        Low-pass cutoff of the subtracted images, in Angstroms. None
        subtracts all frequencies.

    Returns
    -------
    subtracted, fitted, transfer: tuple[torch.Tensor, ...]
        `(t, h, w)` images minus the fitted model, `(t, h, w)` fitted model
        images and `(t, n_shells)` transfer per tilt.
    """
    matrices = voxel_projection_matrices(tilt_series, volume_shape, pixel_spacing)
    projections_rfft = torch.fft.rfft2(
        project_voxels(density, voxels, matrices, images.shape[-2:])
    )
    shells = radial_shells(images.shape[-2:], n_shells, images.device)
    transfer = fit_transfer(torch.fft.rfft2(images), projections_rfft, shells, n_shells)
    lowpass = lowpass_filter(
        images.shape[-2:], pixel_spacing, resolution, images.device
    )
    fitted = torch.fft.irfft2(
        apply_transfer(projections_rfft, transfer, shells) * lowpass,
        s=images.shape[-2:],
    )
    return images - fitted, fitted, transfer
