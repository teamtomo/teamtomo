"""Curated mapping from each segmentable feature to the network that segments it.

To change which network segments a feature, change the table here.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch_segment_tomogram._registry import (
    MEMBRANE_COMPLEX_HF_REPOSITORY,
    ModelSpec,
    get_model_spec,
)


@dataclass(frozen=True)
class FeatureInfo:
    """A segmentable feature and the network behind it.

    Attributes
    ----------
    name: str
        Feature name, e.g. ``"ribosome"``.
    description: str
        What the network segments.
    model: str
        The network used, e.g. ``"easymode ribosome sv3-3d"``.
    pixel_spacing: float
        Pixel spacing (Å) the network runs at; inputs are resampled to it.
    default_threshold: float
        Probability threshold used by ``predict_mask`` when none is given.
    citation: str
        What to cite when using this feature.
    url: str
        Documentation of the network.
    """

    name: str
    description: str
    model: str
    pixel_spacing: float
    default_threshold: float
    citation: str
    url: str


_EASYMODE_DOCS = "https://mgflast.github.io/easymode/models/{}/"
_MEMBRANE_COMPLEX_DOCS = f"https://huggingface.co/{MEMBRANE_COMPLEX_HF_REPOSITORY}"

# feature: (description, easymode variant, docs page); the variants are easymode's
# defaults at the pinned weights revision
_FEATURES: dict[str, tuple[str, str, str]] = {
    "actin": ("Actin filaments (a 60 Å tube along each filament)", "sv2-3d", "actin"),
    "atp_synthase": (
        "ATP synthase in the inner mitochondrial membrane",
        "sv2-3d",
        "atp_synthase",
    ),
    "chromatin": ("Chromatin", "sv2-3d", "chromatin"),
    "cytoplasm": ("Cytoplasm (runs at 50 Å/px)", "sv2-2.5d", "cytoplasm"),
    "cytoplasmic_granule": (
        "Dense, roughly spherical cytoplasmic granules",
        "sv2-3d",
        "cytoplasmic_granule",
    ),
    "ferritin": ("(Apo)ferritin particles (experimental)", "sv2-3d", "ferritin"),
    "hfimpdh": ("Human IMPDH filaments", "sv2-3d", "impdh"),
    "ice_particle": (
        "Ice contamination particles on the sample surfaces",
        "sv2-3d",
        "ice_particle",
    ),
    "intermediate_filament": (
        "Intermediate filaments (~10 nm)",
        "sv2-3d",
        "intermediate_filament",
    ),
    "lipid_droplet": ("Lipid droplets", "sv2-2.5d", "lipid_droplet"),
    "membrane": ("Lipid membranes", "sv2-3d", "membrane"),
    "microtubule": (
        "Microtubules (a 180 Å tube covering the lumen)",
        "sv3-3d",
        "microtubule",
    ),
    "mip": ("Microtubule inner proteins (densities in the lumen)", "sv2-3d", "mip"),
    "mitochondrial_granule": (
        "Dense granules in mitochondria",
        "sv2-3d",
        "mitochondrial_granule",
    ),
    "mitochondrion": ("Mitochondria (runs at 50 Å/px)", "sv2-2.5d", "mitochondrion"),
    "npc": ("Nuclear pore complexes (runs at 30 Å/px)", "sv2-2.5d", "npc"),
    "nuclear_envelope": (
        "Nuclear envelope (runs at 30 Å/px)",
        "sv2-2.5d",
        "nuclear_envelope",
    ),
    "nucleus": ("Nucleus (runs at 50 Å/px)", "sv2-2.5d", "nucleus"),
    "prohibitin": ("Prohibitin complexes", "sv2-3d", "prohibitin"),
    "proteasome": ("Proteasomes (experimental)", "sv2-3d", "proteasome"),
    "ribosome": ("Ribosomes", "sv3-3d", "ribosome"),
    "tric": ("TRiC/CCT chaperonin (170 Å spheres)", "sv3-3d", "tric"),
    "vault": ("Vault particles", "sv2-3d", "vault"),
    "void": (
        "Regions outside the sample or with poor data (lamella boundaries)",
        "sv2-2.5d",
        "void",
    ),
    # Membrane-embedded complexes of bacteria. Not easymode networks: the
    # probability peaks at the centre of each complex (see ``_centre``).
    "flagellar_motor": (
        "Bacterial flagellar motors (a peak at the centre of each)",
        "centre-2.5d",
        "",
    ),
    "type_iv_pilus_machine": (
        "Type IV pilus machines (a peak at the centre of each)",
        "centre-2.5d",
        "",
    ),
    "type_iv_secretion_system": (
        "Type IV secretion systems (a peak at the centre of each)",
        "centre-2.5d",
        "",
    ),
}


def _feature_info(name: str) -> FeatureInfo:
    description, variant, docs = _FEATURES[name]
    spec = get_model_spec(name, variant)
    easymode = spec.pipeline != "centre"
    return FeatureInfo(
        name=name,
        description=description,
        model=f"{'easymode ' * easymode}{name} {variant} ({spec.architecture})",
        pixel_spacing=spec.pixel_spacing,
        default_threshold=spec.threshold,
        citation=spec.citation,
        url=_EASYMODE_DOCS.format(docs) if easymode else _MEMBRANE_COMPLEX_DOCS,
    )


# feature: (description, the feature it is the complement of)
_COMPLEMENTS: dict[str, tuple[str, str]] = {
    "sample": (
        "The sample (lamella or cell): every voxel easymode's void network does "
        "not mark as void, i.e. 1 - p(void)",
        "void",
    ),
}


def _complement_info(name: str) -> FeatureInfo:
    description, of = _COMPLEMENTS[name]
    base = _feature_info(of)
    return FeatureInfo(
        name=name,
        description=description,
        model=f"1 - {base.model}",
        pixel_spacing=base.pixel_spacing,
        default_threshold=1.0 - base.default_threshold,
        citation=base.citation,
        url=base.url,
    )


FEATURES: dict[str, FeatureInfo] = {
    **{name: _feature_info(name) for name in _FEATURES},
    **{name: _complement_info(name) for name in _COMPLEMENTS},
}
"""Every feature ``torch-segment-tomogram`` can segment."""


def complement_of(feature: str) -> str | None:
    """The feature whose probabilities ``feature`` is one minus, if any."""
    return _COMPLEMENTS[feature][1] if feature in _COMPLEMENTS else None


def get_feature(feature: str) -> tuple[FeatureInfo, ModelSpec]:
    """Look up a feature and its network; ``ValueError`` lists the valid names."""
    if feature not in FEATURES:
        raise ValueError(
            f"unknown feature {feature!r}; valid features: {', '.join(FEATURES)}"
        )
    base = complement_of(feature) or feature
    return FEATURES[feature], get_model_spec(base, _FEATURES[base][1])
