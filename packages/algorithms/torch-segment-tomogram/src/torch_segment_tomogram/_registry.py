"""Registry of the easymode segmentation networks this package can run.

Generated from ``registry.json`` in the Hugging Face repository
`mgflast/easymode-v2 <https://huggingface.co/mgflast/easymode-v2>`_ at a pinned
revision. Weights are not re-hosted: they are fetched at runtime from that
repository, at that revision, and checked against the sha256 that Hugging Face
records for each file (its Git LFS object id). The model card gives their
licence as GPL-3.0.

The networks and their weights are the work of Mart G. F. So-Last and colleagues
(easymode, https://github.com/mgflast/easymode); please cite them if you use
these models (see :data:`EASYMODE_CITATION`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

HF_REPOSITORY = "mgflast/easymode-v2"
HF_REVISION = "709480cd98f050e5e978da7b98064dcfd3a7a32a"
HF_BASE_URL = f"https://huggingface.co/{HF_REPOSITORY}/resolve/{HF_REVISION}/"

EASYMODE_CITATION = (
    "So-Last, Hale, Burt & Allegretti (2026). easymode: general pretrained "
    "networks for cellular cryo-ET. bioRxiv. "
    "https://doi.org/10.64898/2026.05.19.726344"
)
AIS_CITATION = (
    "Last et al. (2024). Ais: streamlining segmentation of cryo-electron "
    "tomography datasets. eLife. https://doi.org/10.7554/eLife.98552"
)

Architecture = Literal["ezm-3d", "ezm-2d", "unet-groupnorm"]
Status = Literal["validated", "useful", "experimental"]


@dataclass(frozen=True)
class ModelSpec:
    """One easymode network (a feature at one variant) and how to run it.

    Attributes
    ----------
    feature: str
        Feature name, as easymode names it (e.g. ``"ribosome"``).
    variant: str
        easymode's variant tag (``"sv2-3d"``, ``"sv2-2.5d"`` or ``"sv3-3d"``).
    filename: str
        Path of the weight file in the Hugging Face repository.
    sha256: str
        sha256 of the weight file (the Hugging Face LFS object id).
    size: int
        Size of the weight file in bytes.
    architecture: Architecture
        ``"ezm-3d"`` (3D slab U-Net), ``"ezm-2d"`` (2.5D U-Net, 16 slices in,
        one slice out) or ``"unet-groupnorm"`` (easymode's
        ``unet-membrain-groupnorm`` 3D residual U-Net).
    pixel_spacing: float
        Pixel spacing (Å) the network runs at. sv2 models resample XY only.
    status: Status
        easymode's validation badge: ``"validated"`` (by subtomogram averaging
        or equivalent), ``"useful"`` or ``"experimental"``.
    timestamp: str
        easymode's timestamp for this weight file.
    threshold: float
        easymode's default probability threshold.
    """

    feature: str
    variant: str
    filename: str
    sha256: str
    size: int
    architecture: Architecture
    pixel_spacing: float
    status: Status
    timestamp: str
    threshold: float = 0.5

    @property
    def pipeline(self) -> Literal["slab", "2.5d", "tiled-3d"]:
        """Inference scheme: Ais slab (ezm-3d), Ais 2.5D (ezm-2d) or easymode 3D."""
        return {"ezm-3d": "slab", "ezm-2d": "2.5d", "unet-groupnorm": "tiled-3d"}[
            self.architecture  # type: ignore[return-value]
        ]

    @property
    def url(self) -> str:
        """Download URL of the weight file at the pinned revision."""
        return HF_BASE_URL + self.filename

    @property
    def citation(self) -> str:
        """What to cite when using this network."""
        if self.architecture == "unet-groupnorm":
            return EASYMODE_CITATION
        # sv2 models were trained and are run with Ais
        return f"{EASYMODE_CITATION}\n{AIS_CITATION}"


def _spec(*args: object) -> ModelSpec:
    return ModelSpec(*args)  # type: ignore[arg-type]


_SPECS = [
    _spec(
        "actin",
        "sv2-3d",
        "models/actin_sv2-3d.scnm",
        "691283ee09f6598172e79f7b5326bf8c6404bc1b7005fa3ab57148aaf49972d9",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104242",
    ),
    _spec(
        "atp_synthase",
        "sv2-3d",
        "models/atp_synthase_sv2-3d.scnm",
        "c4127ea2d634ae5acaf0b1e3f6883b6320fbd880e4ee5499c59527f31832cb31",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104244",
    ),
    _spec(
        "chromatin",
        "sv2-3d",
        "models/chromatin_sv2-3d.scnm",
        "2b48e67714d9b14f0263bf6c1d12a1c633fb78fe6f79a79fbde7ab7f26fdbc30",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104243",
    ),
    _spec(
        "cytoplasm",
        "sv2-2.5d",
        "models/cytoplasm_sv2-2.5d.scnm",
        "6e5110d6d4f4d49d01a7f2c1144258cd3c88739d08017f4758a7f8141b32ac2f",
        174807040,
        "ezm-2d",
        50.0,
        "validated",
        "20260916133718",
    ),
    _spec(
        "cytoplasmic_granule",
        "sv2-3d",
        "models/cytoplasmic_granule_sv2-3d.scnm",
        "b9d33e1cf88447636ab973473398573bcd2dd678c069d5ab6d0794dd71fb71f1",
        78479360,
        "ezm-3d",
        20.0,
        "validated",
        "20260915155941",
    ),
    _spec(
        "ferritin",
        "sv2-3d",
        "models/ferritin_sv2-3d.scnm",
        "1667d46f16cdfc12325610c9e01f3652050153dd992cf5d2a0fce95294eb88cf",
        78479360,
        "ezm-3d",
        10.0,
        "experimental",
        "20260915104246",
    ),
    _spec(
        "hfimpdh",
        "sv2-3d",
        "models/hfimpdh_sv2-3d.scnm",
        "5a7ba72ec42c9c1e8561aab0fa1539de448d5b3016cc154f89a452555e6563df",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104242",
    ),
    _spec(
        "ice_particle",
        "sv2-3d",
        "models/ice_particle_sv2-3d.scnm",
        "6222f92b929ba219d7ffc2245b6a63ae04bfd854112a18ca988115685045f61e",
        78479360,
        "ezm-3d",
        20.0,
        "validated",
        "20260915112910",
    ),
    _spec(
        "intermediate_filament",
        "sv2-3d",
        "models/intermediate_filament_sv2-3d.scnm",
        "f49be4012a4c18e60962634cfa257957caa54e4fed92167057d93506c444ca97",
        78479360,
        "ezm-3d",
        10.0,
        "useful",
        "20260915104246",
    ),
    _spec(
        "lipid_droplet",
        "sv2-2.5d",
        "models/lipid_droplet_sv2-2.5d.scnm",
        "e9891a7979c9033af84a5465e932ddfd8f1d0906b5a1df0386ba5aa93f6902d5",
        174807040,
        "ezm-2d",
        30.0,
        "useful",
        "20260916114443",
    ),
    _spec(
        "membrane",
        "sv2-3d",
        "models/membrane_sv2-3d.scnm",
        "acd55fee71c892e4d0dc72e9e29736440cdd48e51b139cdce52b6c82c7215b0c",
        78479360,
        "ezm-3d",
        10.0,
        "useful",
        "20260915104248",
    ),
    _spec(
        "microtubule",
        "sv2-3d",
        "models/microtubule_sv2-3d.scnm",
        "5ea9452348bee0a4ae8b7f6bdd4e287465914f2ea0da5fdbffadda10b2cf9d8c",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104239",
    ),
    _spec(
        "microtubule",
        "sv3-3d",
        "models/microtubule_sv3-3d.h5",
        "2926792b7e560b7c8e88ff57a5a92c1d93ab0bc3c5320eccc13bb4d66109764a",
        515770304,
        "unet-groupnorm",
        10.0,
        "validated",
        "20260916223602",
    ),
    _spec(
        "mip",
        "sv2-3d",
        "models/mip_sv2-3d.scnm",
        "8649be3b2b8ff143637359a29f0fbf52d59afa33d25f988e5a0c6676465bc687",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104242",
    ),
    _spec(
        "mitochondrial_granule",
        "sv2-3d",
        "models/mitochondrial_granule_sv2-3d.scnm",
        "a47fa6a880a7725bc9f491912db308bbae1f16765b4f2f6d56901b8963ff15a2",
        78479360,
        "ezm-3d",
        20.0,
        "validated",
        "20260915141435",
    ),
    _spec(
        "mitochondrion",
        "sv2-2.5d",
        "models/mitochondrion_sv2-2.5d.scnm",
        "015b8e47e258af88e6fc144de90585da1093580d54e224526aedd6c84e36e43e",
        174807040,
        "ezm-2d",
        50.0,
        "validated",
        "20260916134013",
    ),
    _spec(
        "npc",
        "sv2-2.5d",
        "models/npc_sv2-2.5d.scnm",
        "f9d613d8112c9ed33d3da2d6357426d9c097192071de0a143926c6780ad6647c",
        174929920,
        "ezm-2d",
        30.0,
        "validated",
        "20261128152329",
    ),
    _spec(
        "nuclear_envelope",
        "sv2-2.5d",
        "models/nuclear_envelope_sv2-2.5d.scnm",
        "e3609bd23164daeb1ba7781f0339a46a5cf03bf7de713a2e969bb1f7720f2360",
        174807040,
        "ezm-2d",
        30.0,
        "validated",
        "20260916142420",
    ),
    _spec(
        "nucleus",
        "sv2-2.5d",
        "models/nucleus_sv2-2.5d.scnm",
        "273bcd3e29114cbd7cf2e39897cd0f2d3b906b4691d37f9682f5f8df5b7dc8c6",
        174807040,
        "ezm-2d",
        50.0,
        "validated",
        "20260916121803",
    ),
    _spec(
        "prohibitin",
        "sv2-3d",
        "models/prohibitin_sv2-3d.scnm",
        "081bd4b0f3aacc4664cff24dd87c1537ca9816d97448af4877a2dfdb5e8a4104",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104245",
    ),
    _spec(
        "proteasome",
        "sv2-3d",
        "models/proteasome_sv2-3d.scnm",
        "feb8df1554fde30dc61ae702f018f8b852495cc1fb73bd89b1f2d984d731ce8e",
        78479360,
        "ezm-3d",
        10.0,
        "experimental",
        "20260915104246",
    ),
    _spec(
        "ribosome",
        "sv2-3d",
        "models/ribosome_sv2-3d.scnm",
        "7490d22aa741bf63710a4b4053b4147eba2bab35e09e90875d6bb4345d086d36",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104238",
    ),
    _spec(
        "ribosome",
        "sv3-3d",
        "models/ribosome_sv3-3d.h5",
        "2a26ff6823d5efbebe5ba708420baaa6c05c839f0a670380718b3c89171f4417",
        515770304,
        "unet-groupnorm",
        10.0,
        "validated",
        "20260919123658",
    ),
    _spec(
        "tric",
        "sv2-3d",
        "models/tric_sv2-3d.scnm",
        "c6d9ce961f40a2601f3d1fc9205050ae6afe97a6be6e20aff00d00dc4af233be",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104241",
    ),
    _spec(
        "tric",
        "sv3-3d",
        "models/tric_sv3-3d.h5",
        "eed8dcf9b39c79f805bbe493df205522f1b0bcef7232b584b5de6651c9ed96ad",
        515770304,
        "unet-groupnorm",
        10.0,
        "validated",
        "20260916192332",
    ),
    _spec(
        "vault",
        "sv2-3d",
        "models/vault_sv2-3d.scnm",
        "c5cd076fea214e5275ec714a98a9f6ddd8b96e62831dc2a46c5331fd3017c2e2",
        78479360,
        "ezm-3d",
        10.0,
        "validated",
        "20260915104240",
    ),
    _spec(
        "void",
        "sv2-2.5d",
        "models/void_sv2-2.5d.scnm",
        "905d154f1a384a06540aec49c483f2828c868b0e6f13756c84b12bbc0c8ed3ec",
        174807040,
        "ezm-2d",
        30.0,
        "validated",
        "20260916162601",
    ),
]

MODELS: dict[tuple[str, str], ModelSpec] = {(s.feature, s.variant): s for s in _SPECS}
"""All networks, keyed by ``(feature, variant)``."""


def get_model_spec(feature: str, variant: str) -> ModelSpec:
    """Look up a network by feature and variant.

    Parameters
    ----------
    feature: str
        easymode feature name, e.g. ``"ribosome"``.
    variant: str
        Variant tag, e.g. ``"sv2-3d"``.

    Returns
    -------
    spec: ModelSpec
        The network's registry entry.
    """
    if (feature, variant) not in MODELS:
        raise ValueError(f"no easymode network for {feature!r} {variant!r}")
    return MODELS[(feature, variant)]
