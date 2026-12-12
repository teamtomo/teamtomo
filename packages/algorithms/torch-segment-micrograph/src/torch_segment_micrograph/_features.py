"""Curated mapping from feature name to the network used to segment it.

Each feature maps to the network we currently consider best for the job. Swapping
in a better network means changing this mapping. The networks themselves live in
private modules of this package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from torch_segment_micrograph._fiducial import (
    NETWORK_PIXEL_SPACING,
    predict_fiducial_probabilities,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch


@dataclass(frozen=True)
class FeatureInfo:
    """Description of a segmentable feature and the network behind it.

    Attributes
    ----------
    name : str
        Feature name passed to `predict_probabilities()`.
    description : str
        What the feature is.
    model : str
        The network used to segment it.
    pixel_spacing : float
        Pixel spacing (Å/px) the network runs at; inputs are rescaled to it.
    default_threshold : float
        Probability threshold `predict_mask()` uses by default.
    citation : str
        What to cite when using the network.
    url : str
        Where the network comes from.
    """

    name: str
    description: str
    model: str
    pixel_spacing: float
    default_threshold: float
    citation: str
    url: str


FEATURES: dict[str, FeatureInfo] = {
    "fiducial": FeatureInfo(
        name="fiducial",
        description="Gold fiducial markers",
        model="ResidualUNet18 (fidder)",
        pixel_spacing=NETWORK_PIXEL_SPACING,
        default_threshold=0.5,
        citation="Burt, A. & Michalak, D. (2025). Pre-trained weights for fidder, "
        "a fiducial segmentation CNN in PyTorch. Zenodo. "
        "https://doi.org/10.5281/zenodo.15831134",
        url="https://doi.org/10.5281/zenodo.15831134",
    ),
}

_PREDICT: dict[str, Callable[..., torch.Tensor]] = {
    "fiducial": predict_fiducial_probabilities,
}
