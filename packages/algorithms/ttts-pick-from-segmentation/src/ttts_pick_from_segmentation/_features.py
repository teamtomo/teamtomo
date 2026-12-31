"""Which picker suits each feature that torch-segment-tomogram segments.

To change how a feature is picked, change the table here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from ._blobs import pick_blobs
from ._filaments import pick_filaments
from ._peaks import pick_peaks
from ._surfaces import pick_surface
from ._vesicles import pick_vesicles

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from torch_cryo_image_models import TiltSeries

    from ._picks import Picks


@dataclass(frozen=True)
class Picker:
    """How a feature is picked.

    Attributes
    ----------
    kind : str
        - "blob": centres of compact particles, also where they touch.
        - "peak": the highest peaks, for a network that marks centres, not shapes.
        - "surface": even points on a sheet, with its normal.
        - "shell": even points on whole closed shells, such as virus-like particles,
          with the outward normal. It bridges what the missing wedge hides.
        - "filament": even points along traced filaments, with their direction.
        - "region": not made of particles. Use it as a mask.
    options : dict
        In Angstroms. "surface", "shell" and "filament" need `distance` between picks.

        - "blob": `diameter`; `min_distance`, `min_filled` (0 to 1).
        - "peak": `min_distance`; `min_probability` (0 to 1), `max_picks`.
        - "surface": `height` along the normal, `seed`, `smoothing`, `threshold` (0 to
          1), `min_area` (square Angstroms).
        - "shell": those of "surface", `radii` (smallest, largest), `min_coverage` (0 to
          1), `tolerance`.
        - "filament": `diameter`, `min_length`, `max_gap`, `min_filled` (0 to 1),
          `max_bend` (degrees), `voxels_per_diameter`.
    """

    kind: Literal["blob", "peak", "surface", "shell", "filament", "region"]
    options: dict[str, Any] = field(default_factory=dict)


def _blob(diameter: float) -> Picker:
    return Picker("blob", {"diameter": diameter})


def _peak(min_distance: float) -> Picker:
    return Picker("peak", {"min_distance": min_distance})


def _filament(diameter: float, distance: float, **options: float) -> Picker:
    return Picker("filament", {"diameter": diameter, "distance": distance, **options})


PICKERS: dict[str, Picker] = {
    "ferritin": _blob(120),
    "tric": _blob(170),
    "proteasome": _blob(150),
    "prohibitin": _blob(200),
    "atp_synthase": _blob(120),
    "ribosome": _blob(200),
    "vault": _blob(450),
    "cytoplasmic_granule": _blob(600),
    "mitochondrial_granule": _blob(400),
    "npc": _blob(1000),
    "flagellar_motor": _peak(100),
    "type_iv_pilus_machine": _peak(100),
    "type_iv_secretion_system": _peak(100),
    "membrane": Picker("surface", {"distance": 100}),
    "nuclear_envelope": Picker("surface", {"distance": 300, "smoothing": 90}),
    "microtubule": _filament(180, 82),  # a tubulin dimer rises 82 Angstroms
    "mip": _filament(120, 82),
    "actin": _filament(60, 55),  # two subunits rise 55 Angstroms
    "intermediate_filament": _filament(100, 100),
    "hfimpdh": _filament(110, 110),
    "chromatin": Picker("region"),
    "cytoplasm": Picker("region"),
    "ice_particle": Picker("region"),
    "lipid_droplet": Picker("region"),
    "mitochondrion": Picker("region"),
    "nucleus": Picker("region"),
    "sample": Picker("region"),
    "void": Picker("region"),
}
"""The picker of every feature. Sizes are of the segmented particle, in Angstroms."""

_FUNCTIONS: dict[str, Callable[..., Picks]] = {
    "blob": pick_blobs,
    "peak": pick_peaks,
    "surface": pick_surface,
    "shell": pick_vesicles,
    "filament": pick_filaments,
}


def pick_from_segmentation(
    segmentation: torch.Tensor,
    tilt_series: TiltSeries,
    pixel_spacing: float,
    feature: str | Picker,
    **options: Any,
) -> Picks:
    """Pick particles from the segmentation of a tomogram, with their orientations.

    Parameters
    ----------
    segmentation : torch.Tensor
        `(d, h, w)` probabilities or mask, such as from
        `torch_segment_tomogram.predict_probabilities`, of a tomogram that was
        reconstructed from `tilt_series`.
    tilt_series : TiltSeries
        Its `stage2tomo` says how the tomogram lies on the specimen. It is not changed.
    pixel_spacing : float
        Angstroms per voxel of the segmentation. The `pixel_spacing` of the tilt series
        is that of its images.
    feature : str | Picker
        Name of the feature that was segmented, to use its settings in `PICKERS`, or a
        `Picker` for anything else.
    **options
        Replace or add to the settings, see `Picker`.

    Returns
    -------
    Picks
        In the tomogram space of `tilt_series`.
    """
    if isinstance(feature, Picker):
        picker = feature
    elif feature in PICKERS:
        picker = PICKERS[feature]
    else:
        raise ValueError(
            f"unknown feature {feature!r}; valid features: {', '.join(PICKERS)}"
        )
    if picker.kind == "region":
        raise ValueError(
            f"{feature} is a region without particles -> use its segmentation as a "
            "mask for other picks"
        )
    settings = picker.options | options
    picks = _FUNCTIONS[picker.kind](segmentation, pixel_spacing, **settings)
    return replace(picks, stage2tomo=tilt_series.stage2tomo.detach().cpu().clone())
