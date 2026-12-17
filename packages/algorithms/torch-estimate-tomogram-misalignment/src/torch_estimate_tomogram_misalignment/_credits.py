"""Who made the network and the weights, and what to cite."""

from __future__ import annotations

from dataclasses import dataclass

from torch_estimate_tomogram_misalignment._registry import (
    EASYMODE_CITATION,
    EASYMODE_DOCS_URL,
    EASYMODE_URL,
    HF_REPOSITORY,
    HF_REVISION,
    MISSALIGNMENT_CITATION,
    MISSALIGNMENT_URL,
    WEIGHTS_LICENSE,
)


@dataclass(frozen=True)
class Credits:
    """Provenance of the pretrained misalignment networks.

    Attributes
    ----------
    source: str
        Where the pretrained weights come from (``"easymode"``).
    architecture: str
        The network architecture and where it is defined.
    weights_url: str
        Hugging Face location of the weights, at the pinned revision.
    weights_revision: str
        The pinned Hugging Face commit.
    weights_license: str
        Licence of the weights, as stated by their author.
    urls: tuple[str, ...]
        Project pages: MissAlignment, easymode and its docs.
    citation: str
        What to cite: MissAlignment first (it defines the method and the
        network), then easymode (which pretrained the weights), as the
        easymode docs ask.
    """

    source: str
    architecture: str
    weights_url: str
    weights_revision: str
    weights_license: str
    urls: tuple[str, ...]
    citation: str


CREDITS = Credits(
    source="easymode",
    architecture=f"MissAlignment Compact3DConvNet ({MISSALIGNMENT_URL})",
    weights_url=f"https://huggingface.co/{HF_REPOSITORY}/tree/{HF_REVISION}/missalignment",
    weights_revision=HF_REVISION,
    weights_license=WEIGHTS_LICENSE,
    urls=(MISSALIGNMENT_URL, EASYMODE_URL, EASYMODE_DOCS_URL),
    citation=f"{MISSALIGNMENT_CITATION}\n{EASYMODE_CITATION}",
)
"""Credits for the pretrained networks used by this package."""
