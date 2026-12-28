"""Level the sample of a tilt series by changing its `stage2tomo`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch_fourier_rescale import fourier_rescale_2d
from torch_reconstruct_tomogram import reconstruct_tomogram
from torch_segment_tomogram import predict_probabilities
from torch_tilt_series import load_tilt_series_images

from ttts_level_sample._slab import SampleSlab, fit_sample_slab, refine_sample_slab

if TYPE_CHECKING:
    from torch_tilt_series import TiltSeries

_NETWORK_SLICE_SPACING = 10.0  # Å between z slices
_VOID_THRESHOLD = 0.5


@dataclass(frozen=True)
class LevelledSample:
    """Result of `level_sample`.

    Attributes
    ----------
    tilt_series: TiltSeries
        Copy of the input tilt series with `stage2tomo` replaced by the one
        below. Every other parameter is the input's.
    stage2tomo: torch.Tensor
        `(4, 4)` homogeneous zyxw transform from stage space to the levelled
        tomogram space, `levelling @ input.stage2tomo`.
    levelling: torch.Tensor
        `(4, 4)` homogeneous zyxw transform from the input's tomogram space to
        the levelled one: a rotation about the tomogram centre, then a shift
        along z. Apply it to coordinates picked in a tomogram of the input.
    slab: SampleSlab
        The sample in the input's tomogram space: its normal and tilt, its
        offset from the tomogram centre, and its thickness.
    sample_mask: torch.Tensor
        `(d, h, w)` boolean segmentation of the sample, in the input's tomogram
        space, on the CPU.
    pixel_spacing: float
        Voxel size of `sample_mask` in Å.
    """

    tilt_series: TiltSeries
    stage2tomo: torch.Tensor
    levelling: torch.Tensor
    slab: SampleSlab
    sample_mask: torch.Tensor
    pixel_spacing: float


def level_sample(
    tilt_series: TiltSeries,
    images: torch.Tensor | None = None,
    *,
    depth: float = 3000.0,
    pixel_spacing: float = 20.0,
    device: torch.device | str | None = None,
) -> LevelledSample:
    """Make the sample flat and centred in z in the reconstruction.

    Reconstructs a binned tomogram, segments the sample in it, fits a flat slab
    to the segmentation, refines the slab against the contrast of the tomogram,
    and composes the transform that levels the slab onto
    `stage2tomo`. Nothing else in the tilt series changes: detector positions
    of the same piece of sample are the same before and after.

    Parameters
    ----------
    tilt_series: TiltSeries
        An aligned tilt series. It is not modified.
    images: torch.Tensor | None
        `(n_tilts, h, w)` tilt images at `tilt_series.pixel_spacing`, matching
        `tilt_series.tilt_angles`. Loaded from `tilt_series.image_path` if None.
    depth: float
        Depth in Å of the tomogram the sample is searched in. It should hold the
        sample, tilted and off-centre as it is, with some empty space around it.
        Much deeper is worse: the network normalizes by the whole tomogram, so
        with mostly empty space it misses much of the sample.
    pixel_spacing: float
        Voxel size in Å of that tomogram.
    device: torch.device | str | None
        Device to reconstruct and segment on. Defaults to CUDA, then MPS, then
        the CPU.

    Returns
    -------
    levelled: LevelledSample
        The new `stage2tomo`, a copy of the tilt series that has it, and the
        fitted slab.
    """
    device = _default_device() if device is None else torch.device(device)
    if images is None:
        images = load_tilt_series_images(tilt_series, device="cpu")
    tomogram = _reconstruct(tilt_series, images, depth, pixel_spacing, device)
    sample_mask = segment_sample(tomogram, pixel_spacing, device=device)
    slab = fit_sample_slab(sample_mask, pixel_spacing)
    slab = refine_sample_slab(tomogram, pixel_spacing, slab)

    levelling = levelling_transform(slab)
    levelled = tilt_series.copy()
    levelled.stage2tomo = levelling.to(levelled.stage2tomo) @ levelled.stage2tomo
    return LevelledSample(
        tilt_series=levelled,
        stage2tomo=levelled.stage2tomo.clone(),
        levelling=levelling,
        slab=slab,
        sample_mask=sample_mask.cpu(),
        pixel_spacing=pixel_spacing,
    )


def segment_sample(
    tomogram: torch.Tensor,
    pixel_spacing: float,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Mask the sample in a tomogram: every voxel that is not void.

    Uses the `void` network of torch-segment-tomogram (easymode, by Mart
    So-Last), which finds the regions outside the sample. The network works best
    with slices 10 Å apart, so coarser tomograms are interpolated in z first.
    Finer ones keep their slices.

    Parameters
    ----------
    tomogram: torch.Tensor
        `(d, h, w)` tomogram.
    pixel_spacing: float
        Voxel size in Å.
    device: torch.device | str | None
        Device to run the network on. Defaults to CUDA, then MPS, then the CPU.

    Returns
    -------
    sample_mask: torch.Tensor
        `(d, h, w)` boolean mask, on the tomogram's device.
    """
    d = tomogram.shape[0]
    n_slices = max(d, round(d * pixel_spacing / _NETWORK_SLICE_SPACING))
    slices = _resize_z(tomogram.float(), n_slices)
    void = predict_probabilities(
        slices, pixel_spacing, "void", z_spacing=None, device=device
    )
    return _resize_z(void, d) < _VOID_THRESHOLD


def levelling_transform(slab: SampleSlab) -> torch.Tensor:
    """Transform that makes a slab flat and centred at z = 0.

    The smallest rotation about the tomogram centre that takes the slab normal
    to z, followed by a shift along z only.

    Parameters
    ----------
    slab: SampleSlab
        A slab in tomogram space, e.g. from `fit_sample_slab`.

    Returns
    -------
    levelling: torch.Tensor
        `(4, 4)` homogeneous zyxw transform from the tomogram space the slab was
        fitted in to the levelled one, in Å.
    """
    normal = slab.normal_zyx.double().cpu()
    normal = normal / torch.linalg.norm(normal)
    z_axis = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    between = normal + z_axis
    levelling = torch.eye(4, dtype=torch.float64)
    # Rodrigues rotation in the plane of the normal and z, without any angles
    levelling[:3, :3] += 2 * torch.outer(z_axis, normal)
    levelling[:3, :3] -= torch.outer(between, between) / (1 + normal[0])
    levelling[0, 3] = -slab.offset
    return levelling.float()


def _resize_z(volume: torch.Tensor, n_slices: int) -> torch.Tensor:
    """Linear interpolation of a `(d, h, w)` volume along z."""
    if n_slices == volume.shape[0]:
        return volume
    size = (n_slices, *volume.shape[1:])
    return F.interpolate(volume[None, None], size=size, mode="trilinear")[0, 0]


def _reconstruct(
    tilt_series: TiltSeries,
    images: torch.Tensor,
    depth: float,
    pixel_spacing: float,
    device: torch.device,
) -> torch.Tensor:
    """Tomogram of the whole field of view at `pixel_spacing`, on `device`."""
    if pixel_spacing < tilt_series.pixel_spacing:
        raise ValueError(
            f"pixel_spacing ({pixel_spacing} Å) is finer than that of the images "
            f"({tilt_series.pixel_spacing} Å)"
        )
    # Fourier cropped before reconstruction, one full-size image on the device at a time
    binned = []
    for image in images:
        rescaled, spacing = fourier_rescale_2d(
            image.to(device).float(),
            source_spacing=tilt_series.pixel_spacing,
            target_spacing=pixel_spacing,
        )
        binned.append(rescaled)
    binned_series = tilt_series.copy()
    binned_series.to(device)
    binned_series.pixel_spacing = sum(spacing) / 2
    # square, so that the field of view fits whatever the tilt axis angle
    width = max(binned[0].shape)
    return reconstruct_tomogram(
        binned_series,
        volume_shape=(round(depth / pixel_spacing), width, width),
        sidelength=64,
        batch_size=4,
        output_pixel_spacing=pixel_spacing,
        images=torch.stack(binned),
    )


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
