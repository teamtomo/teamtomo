"""Public prediction API."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch_segment_tomogram._features import (
    FEATURES,
    FeatureInfo,
    complement_of,
    get_feature,
)
from torch_segment_tomogram._inference import run_network

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

#: Spacing between slices of easymode's training data, in Å. It is the same for
#: every network: only XY was binned for the networks at 20, 30 and 50 Å/px.
TRAINING_Z_SPACING = 10.0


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
    z_spacing: float | None = TRAINING_Z_SPACING,
) -> torch.Tensor:
    """Predict per-voxel probabilities of a feature in a tomogram.

    The tomogram is resampled to the network's pixel spacing, segmented, and
    the result resampled back, so the output matches the input voxel for voxel.
    XY goes to the network's own pixel spacing; for sv2 networks, z coarser than
    ``z_spacing`` (10 Å, the slice spacing of easymode's training data) goes to it.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram.
    pixel_spacing: float
        Isotropic pixel spacing of the tomogram in Å.
    feature: str
        Feature to segment; see `list_features`.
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
    z_spacing: float | None
        Spacing in Å that coarser z is resampled to (and back from) for sv2
        networks; finer slices are left alone. easymode and Ais (as of December
        2026) resample in XY only. ``None`` leaves z as it is, as they do;
        several networks then fail on tomograms binned well past 10 Å/px. It
        does not apply to sv3 networks, which always resample all three axes to
        10 Å, or to the membrane-complex networks, which cut their own slabs.

    Returns
    -------
    probabilities: torch.Tensor
        ``(d, h, w)`` float32 probabilities in [0, 1], on the input's device.
    """
    _, spec = get_feature(feature)
    if z_spacing is not None and not z_spacing > 0:
        raise ValueError(f"z_spacing must be positive, got {z_spacing}")
    probabilities = run_network(
        spec,
        tomogram,
        pixel_spacing,
        tta=tta,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        batch_size=batch_size,
        device=device,
        z_spacing=z_spacing,
    )
    if complement_of(feature) is not None:
        probabilities = 1.0 - probabilities
    return probabilities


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
    z_spacing: float | None = TRAINING_Z_SPACING,
) -> torch.Tensor:
    """Predict a binary mask of a feature in a tomogram.

    Parameters
    ----------
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram.
    pixel_spacing: float
        Isotropic pixel spacing of the tomogram in Å.
    feature: str
        Feature to segment; see `list_features`.
    threshold: float | None
        Voxels with probability strictly above this are in the mask. ``None``
        uses the feature's ``default_threshold``.
    device: str | torch.device | None
        Device to run the network on; ``None`` picks CUDA, then MPS, then CPU.
    tta, tile_size, tile_overlap, batch_size, z_spacing
        See `predict_probabilities`.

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
        z_spacing=z_spacing,
    )
    return probabilities > (info.default_threshold if threshold is None else threshold)
