"""Deprecated wrappers around `torch-segment-micrograph`."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import torch
import torch_segment_micrograph

if TYPE_CHECKING:
    import os


def predict_fiducial_mask(
    image: torch.Tensor,
    pixel_spacing: float,
    probability_threshold: float,
    model_checkpoint_file: str | os.PathLike[str] | None = None,
) -> torch.Tensor:
    """Predict fiducial masks for a batch of arbitrarily sized images.

    Deprecated: use `torch_segment_micrograph.predict_mask()`.

    Parameters
    ----------
    image : torch.Tensor
        `(..., h, w)` image(s).
    pixel_spacing : float
        Isotropic pixel spacing in Angstroms per pixel.
    probability_threshold : float
        Pixels with a fiducial probability above this value are masked.
    model_checkpoint_file : str | os.PathLike[str] | None
        Model checkpoint file to load. Defaults to the pretrained model.

    Returns
    -------
    mask : torch.Tensor
        `(..., h, w)` boolean mask, on the CPU.
    """
    _warn_deprecated("predict_fiducial_mask", "predict_mask")
    return torch_segment_micrograph.predict_mask(
        torch.as_tensor(image),
        pixel_spacing,
        "fiducial",
        threshold=probability_threshold,
        model_checkpoint_file=model_checkpoint_file,
    ).cpu()


def predict_fiducial_probabilities(
    image: torch.Tensor,
    pixel_spacing: float,
    model_checkpoint_file: str | os.PathLike[str] | None = None,
) -> torch.Tensor:
    """Predict fiducial probabilities for a set of images.

    Deprecated: use `torch_segment_micrograph.predict_probabilities()`.

    Parameters
    ----------
    image : torch.Tensor
        `(..., h, w)` image(s).
    pixel_spacing : float
        Isotropic pixel spacing in Angstroms per pixel.
    model_checkpoint_file : str | os.PathLike[str] | None
        Model checkpoint file to load. Defaults to the pretrained model.

    Returns
    -------
    probabilities : torch.Tensor
        `(..., h, w)` probability of each pixel belonging to a fiducial, on the CPU.
    """
    _warn_deprecated("predict_fiducial_probabilities", "predict_probabilities")
    return torch_segment_micrograph.predict_probabilities(
        torch.as_tensor(image),
        pixel_spacing,
        "fiducial",
        model_checkpoint_file=model_checkpoint_file,
    ).cpu()


def _warn_deprecated(old: str, new: str) -> None:
    warnings.warn(
        f"torch-segment-fiducials-2d is deprecated: replace {old}(...) with "
        f"torch_segment_micrograph.{new}(image, pixel_spacing, 'fiducial') from "
        "torch-segment-micrograph.",
        DeprecationWarning,
        stacklevel=3,
    )
