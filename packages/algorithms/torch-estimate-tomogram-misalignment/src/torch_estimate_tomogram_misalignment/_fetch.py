"""Download the pretrained weights from Hugging Face with pooch.

The archive is fetched at a pinned revision and verified against its sha256.
Files are cached in ``pooch.os_cache("torch-estimate-tomogram-misalignment")``;
set the ``TORCH_ESTIMATE_TOMOGRAM_MISALIGNMENT_CACHE`` environment variable to
use another directory.
"""

from __future__ import annotations

from pathlib import Path

import pooch

from torch_estimate_tomogram_misalignment._registry import (
    ARCHIVE_FILENAME,
    ARCHIVE_SHA256,
    HF_BASE_URL,
)

CACHE_ENV_VAR = "TORCH_ESTIMATE_TOMOGRAM_MISALIGNMENT_CACHE"

_POOCH = pooch.create(
    path=pooch.os_cache("torch-estimate-tomogram-misalignment"),
    base_url=HF_BASE_URL,
    registry={ARCHIVE_FILENAME: f"sha256:{ARCHIVE_SHA256}"},
    env=CACHE_ENV_VAR,
)


def fetch_weights() -> Path:
    """Return the local path of the weights archive, downloading it if needed.

    Returns
    -------
    path: Path
        Path to the verified ``easymode_missalignment.zip``.
    """
    return Path(_POOCH.fetch(ARCHIVE_FILENAME))
