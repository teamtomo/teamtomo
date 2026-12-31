"""Model membranes in 3D and subtract their projections from tilt images."""

import time

import torch
from torch_cryo_image_models import TiltSeries
from ttts_signal_subtraction import refine_model, subtract_model

from ttts_membrane_subtraction.geometry import membrane_geometry, upsample_geometry
from ttts_membrane_subtraction.model import MembraneModel


def model_membranes(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    tomogram: torch.Tensor,
    probabilities: torch.Tensor,
    pixel_spacing: float,
    n_iterations: int = 300,
    tilts_per_iteration: int = 8,
    n_shells: int = 64,
    band_halfwidth: float = 7.0,
    sigma: float = 2.5,
    grid_spacing: float = 12.0,
    bin_width: float = 5.0,
    learning_rate: float = 0.05,
    displacement_learning_rate: float = 0.5,
    signed: bool = True,
    volume_pixel_spacing: float | None = None,
    resolution: float | None = 20.0,
    verbose: bool = True,
) -> MembraneModel:
    """Build a 3D membrane model and refine it against the tilt images.

    1. Geometry from the segmentation: band voxels, midsurface offset and
       normal, one membrane per connected component (`membrane_geometry`).
    2. Initial profile per membrane: tomogram density binned by distance.
    3. Refinement in tilt-image space: Adam on profiles, a smooth midsurface
       displacement and a smooth amplitude. Each step projects the model into
       a random subset of tilts, fits the per-tilt radial transfer in closed
       form, and minimises the residual |I - T P|^2.

    Parameters
    ----------
    tilt_series: TiltSeries
        Alignment of the tilt series (global alignment only is used).
    images: torch.Tensor
        `(t, h, w)` preprocessed tilt images at `pixel_spacing`.
    tomogram: torch.Tensor
        `(d, h, w)` tomogram at `volume_pixel_spacing`, reconstructed from
        the tilt series.
    probabilities: torch.Tensor
        `(d, h, w)` membrane probabilities for `tomogram`.
    pixel_spacing: float
        Pixel spacing of `images`, in Angstroms. The model is built on a grid
        with this spacing.
    n_iterations: int
        Refinement steps; 0 keeps the tomogram profiles.
    tilts_per_iteration: int
        Tilts projected per refinement step.
    n_shells: int
        Radial shells of the transfer function.
    band_halfwidth: float
        Half width of the modelled band around each midsurface, in tomogram
        voxels.
    sigma: float
        Smoothing of the probabilities for the geometry, in tomogram voxels.
    grid_spacing: float
        Control point spacing of displacement and amplitude grids, in
        tomogram voxels.
    bin_width: float
        Width of the profile bins, in Angstroms.
    learning_rate: float
        Adam learning rate of the amplitude; the profiles use 0.2 times it.
    displacement_learning_rate: float
        Adam learning rate of the midsurface displacement, in Angstroms, so a
        step moves the surface equally far at any pixel spacing.
    signed: bool
        Signed (asymmetric) profiles, along normals oriented consistently
        over each membrane; outward for closed membranes.
    volume_pixel_spacing: float | None
        Pixel spacing of `tomogram` and `probabilities`, an integer multiple
        of `pixel_spacing` (default: equal to it). If coarser, the geometry
        found on the tomogram grid is upsampled to the image pixel spacing
        (`upsample_geometry`).
    resolution: float | None
        Low-pass cutoff of the fit, in Angstroms: the residual is measured
        only up to 1 / resolution, where the membrane signal is above the
        noise. None fits all frequencies.
    verbose: bool
        Print progress.

    Returns
    -------
    model: MembraneModel
    """
    start = time.perf_counter()
    factor = 1
    if volume_pixel_spacing is not None:
        factor = round(volume_pixel_spacing / pixel_spacing)
        if abs(factor * pixel_spacing - volume_pixel_spacing) > 1e-3 * pixel_spacing:
            raise ValueError("volume_pixel_spacing must be a multiple of pixel_spacing")
    geometry = membrane_geometry(
        probabilities,
        sigma=sigma,
        band_halfwidth=band_halfwidth + (1 if factor > 1 else 0),
        orient=signed,
    )
    if factor > 1:
        geometry = upsample_geometry(geometry, factor, band_halfwidth)
    model = MembraneModel(
        geometry,
        factor * band_halfwidth,
        bin_width=bin_width / pixel_spacing,
        grid_spacing=factor * grid_spacing,
        signed=signed,
        field_step=factor,
    )
    model.init_profiles_from_volume(tomogram, factor=factor)
    model.profiles.data /= model.profiles.data.std()
    if verbose:
        print(
            f"{geometry.n_membranes} membranes, {len(geometry.voxels)} band voxels "
            f"({time.perf_counter() - start:.1f} s)"
        )

    def report(i: int, loss: float) -> None:
        if verbose and (i % 10 == 0 or i == n_iterations - 1):
            print(f"step {i:4d}  relative residual {loss:.5f}")

    # profiles move 5x slower: Adam's normalised steps otherwise let the weakly
    # constrained bins in the taper drift on noise
    refine_model(
        model,
        geometry.voxels,
        geometry.shape,
        tilt_series,
        images,
        pixel_spacing,
        [
            {"params": [model.profiles], "lr": 0.2 * learning_rate},
            {
                "params": model.displacement.parameters(),
                "lr": displacement_learning_rate / pixel_spacing,  # voxels
            },
            {"params": model.amplitude.parameters(), "lr": learning_rate},
        ],
        n_iterations=n_iterations,
        tilts_per_iteration=tilts_per_iteration,
        n_shells=n_shells,
        resolution=resolution,
        on_step=report,
    )
    if verbose:
        print(f"modelled membranes in {time.perf_counter() - start:.1f} s")
    return model


@torch.no_grad()
def subtract_membranes(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    model: MembraneModel,
    pixel_spacing: float,
    n_shells: int = 64,
    resolution: float | None = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project the model, fit it to each tilt and subtract it.

    Parameters
    ----------
    tilt_series: TiltSeries
        Alignment of the tilt series.
    images: torch.Tensor
        `(t, h, w)` preprocessed tilt images at `pixel_spacing`.
    model: MembraneModel
        Membrane model from `model_membranes`.
    pixel_spacing: float
        Pixel spacing of images and model, in Angstroms.
    n_shells: int
        Radial shells of the per-tilt transfer; 1 fits a single scale.
    resolution: float | None
        Low-pass cutoff of the subtracted membrane images, in Angstroms, as
        in `model_membranes`. None subtracts all frequencies.

    Returns
    -------
    subtracted, membranes, transfer: tuple[torch.Tensor, ...]
        `(t, h, w)` images minus membranes, `(t, h, w)` fitted membrane
        images and `(t, n_shells)` transfer per tilt.
    """
    g = model.geometry
    return subtract_model(
        model(),
        g.voxels,
        g.shape,
        tilt_series,
        images,
        pixel_spacing,
        n_shells,
        resolution,
    )
