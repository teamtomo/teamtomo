"""Public prediction API."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from torch_segment_tomogram._features import (
    FEATURES,
    FeatureInfo,
    complement_of,
    get_feature,
)
from torch_segment_tomogram._inference import run_network
from torch_segment_tomogram._resize import resize

if TYPE_CHECKING:
    from collections.abc import Sequence


def list_features() -> dict[str, FeatureInfo]:
    """All segmentable features, with the network, citation and docs of each.

    Returns
    -------
    features: dict[str, FeatureInfo]
        Feature name -> information about the feature and its network.
    """
    return dict(FEATURES)


def predict_probabilities(
    tomogram: torch.Tensor,
    pixel_spacing: float,
    feature: str,
    *,
    device: str | torch.device | None = None,
    tta: int = 2,
    tile_size: int | Sequence[int] | None = None,
    tile_overlap: int | None = None,
    batch_size: int = 1,
) -> torch.Tensor:
    """Predict per-voxel probabilities of a feature in a tomogram.

    The tomogram is resampled to the network's pixel spacing, segmented, and
    the result resampled back, so the output matches the input voxel for voxel.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram.
    pixel_spacing: float
        Isotropic pixel spacing of the tomogram in Å.
    feature: str
        Feature to segment; see :func:`list_features`.
    device: str | torch.device | None
        Device to run the network on; ``None`` picks CUDA, then MPS, then CPU.
    tta: int
        Test-time augmentation passes (easymode's default is 2): up to 8 for
        sv2 networks, 16 for sv3 networks.
    tile_size: int | Sequence[int] | None
        Tile size: an XY size for sv2-3d networks (default 512) or a
        ``(d, h, w)`` size for sv3 networks (default ``(160, 256, 256)``, or
        ``(96, 192, 192)`` on MPS).
        Ignored by 2.5D networks. Smaller tiles need less memory.
    tile_overlap: int | None
        Discarded border of each tile (default 64 for sv2, 32 for sv3).
    batch_size: int
        Tiles (or slices, for 2.5D networks) per network call.

    Returns
    -------
    probabilities: torch.Tensor
        ``(d, h, w)`` float32 probabilities in [0, 1], on the input's device.
    """
    _, spec = get_feature(feature)
    complement = complement_of(feature) is not None
    volume = tomogram
    nz = tomogram.shape[0] if tomogram.ndim == 3 else 0
    # Ais resamples 2.5D inputs in XY only. For "sample", z is resampled too, so
    # the network sees cubic voxels at its pixel spacing (see the README).
    nz_iso = max(1, round(nz * pixel_spacing / spec.pixel_spacing))
    resample_z = (
        complement
        and spec.pipeline == "2.5d"
        and tomogram.ndim == 3
        and abs(nz_iso - nz) > 0.05 * nz
    )
    if resample_z:
        if tomogram.dtype == torch.int8:
            volume = tomogram.view(torch.uint8)  # as Ais reads int8 data
        volume = _resize_z(volume.float(), nz_iso)
    probabilities = run_network(
        spec,
        volume,
        pixel_spacing,
        tta=tta,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        batch_size=batch_size,
        device=device,
    )
    if resample_z:
        probabilities = _resize_z(probabilities, nz)
    if complement:
        probabilities = 1.0 - probabilities
    return probabilities


def _resize_z(volume: torch.Tensor, nz: int) -> torch.Tensor:
    """Linearly resample a (d, h, w) volume to ``nz`` slices (anti-aliased)."""
    moved = volume.permute(1, 2, 0)
    return resize(moved, (nz,), order=1, anti_aliasing=True).permute(2, 0, 1)


def predict_mask(
    tomogram: torch.Tensor,
    pixel_spacing: float,
    feature: str,
    *,
    threshold: float | None = None,
    device: str | torch.device | None = None,
    tta: int = 2,
    tile_size: int | Sequence[int] | None = None,
    tile_overlap: int | None = None,
    batch_size: int = 1,
) -> torch.Tensor:
    """Predict a binary mask of a feature in a tomogram.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram.
    pixel_spacing: float
        Isotropic pixel spacing of the tomogram in Å.
    feature: str
        Feature to segment; see :func:`list_features`.
    threshold: float | None
        Voxels with probability strictly above this are in the mask. ``None``
        uses the feature's ``default_threshold``.
    device: str | torch.device | None
        Device to run the network on; ``None`` picks CUDA, then MPS, then CPU.
    tta, tile_size, tile_overlap, batch_size
        See :func:`predict_probabilities`.

    Returns
    -------
    mask: torch.Tensor
        ``(d, h, w)`` boolean mask, on the input's device.
    """
    info, _ = get_feature(feature)
    probabilities = predict_probabilities(
        tomogram,
        pixel_spacing,
        feature,
        tta=tta,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        batch_size=batch_size,
        device=device,
    )
    return probabilities > (info.default_threshold if threshold is None else threshold)
