"""Public API: list features, predict probabilities and masks."""

from __future__ import annotations

from typing import Any

import torch

from torch_segment_micrograph._features import _PREDICT, FEATURES, FeatureInfo


def list_features() -> dict[str, FeatureInfo]:
    """The features that can be segmented, keyed by name."""
    return dict(FEATURES)


def predict_probabilities(
    image: torch.Tensor,
    pixel_spacing: float,
    feature: str,
    *,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Predict per-pixel probabilities of a feature in micrographs.

    Parameters
    ----------
    image : torch.Tensor
        `(..., h, w)` micrograph(s) or tilt image(s).
    pixel_spacing : float
        Isotropic pixel spacing in Å/px.
    feature : str
        Name of the feature to segment, a key of `list_features()`.
    device : torch.device | str | None
        Device to run the network on. Defaults to CUDA, then MPS, then CPU.
    **kwargs : Any
        Passed through to the network's prediction function.

    Returns
    -------
    probabilities : torch.Tensor
        `(..., h, w)` float32 probabilities in [0, 1], on the device of `image`.
    """
    _check_feature(feature)
    image = torch.as_tensor(image)
    probabilities = _PREDICT[feature](
        image, pixel_spacing=pixel_spacing, device=device, **kwargs
    )
    return probabilities.to(device=image.device, dtype=torch.float32)


def predict_mask(
    image: torch.Tensor,
    pixel_spacing: float,
    feature: str,
    *,
    threshold: float | None = None,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Predict a binary mask of a feature in micrographs.

    Parameters
    ----------
    image : torch.Tensor
        `(..., h, w)` micrograph(s) or tilt image(s).
    pixel_spacing : float
        Isotropic pixel spacing in Å/px.
    feature : str
        Name of the feature to segment, a key of `list_features()`.
    threshold : float | None
        Pixels with probability strictly greater than this are masked.
        Defaults to the feature's `default_threshold`.
    device : torch.device | str | None
        Device to run the network on. Defaults to CUDA, then MPS, then CPU.
    **kwargs : Any
        Passed through to the network's prediction function.

    Returns
    -------
    mask : torch.Tensor
        `(..., h, w)` boolean mask, on the device of `image`.
    """
    _check_feature(feature)
    if threshold is None:
        threshold = FEATURES[feature].default_threshold
    probabilities = predict_probabilities(
        image, pixel_spacing, feature, device=device, **kwargs
    )
    return probabilities > threshold


def _check_feature(feature: str) -> None:
    if feature not in FEATURES:
        raise ValueError(
            f"Unknown feature {feature!r}. "
            f"Available features: {', '.join(sorted(FEATURES))}"
        )
