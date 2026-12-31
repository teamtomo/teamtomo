"""Download network weights from Hugging Face with pooch (pinned revision + sha256).

Files are cached in ``pooch.os_cache("torch-segment-tomogram")``; set the
``TORCH_SEGMENT_TOMOGRAM_CACHE`` environment variable to use another directory.
"""

from __future__ import annotations

from pathlib import Path

import pooch

from torch_segment_tomogram._registry import HF_BASE_URL, MODELS, ModelSpec

CACHE_ENV_VAR = "TORCH_SEGMENT_TOMOGRAM_CACHE"

_POOCH = pooch.create(
    path=pooch.os_cache("torch-segment-tomogram"),
    base_url=HF_BASE_URL,
    registry={s.filename: f"sha256:{s.sha256}" for s in MODELS.values()},
    # networks that are not in easymode's repository
    urls={s.filename: s.url for s in MODELS.values() if s.base_url != HF_BASE_URL},
    env=CACHE_ENV_VAR,
)


def fetch_weights(spec: ModelSpec) -> Path:
    """Return the local path of a network's weight file, downloading it if needed.

    Parameters
    ----------
    spec: ModelSpec
        Registry entry of the network.

    Returns
    -------
    path: Path
        Path to the verified weight file.
    """
    return Path(_POOCH.fetch(spec.filename))
