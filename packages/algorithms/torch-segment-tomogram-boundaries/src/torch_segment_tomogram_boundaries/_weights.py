"""Fetch and load the released slab U-Net checkpoint.

The checkpoint is the one published by Pranav N. M. Shah on Zenodo
(https://doi.org/10.5281/zenodo.17344782). It is not re-hosted: pooch downloads
it on first use, checks its sha256 and caches it in
``pooch.os_cache("torch-segment-tomogram-boundaries")``; set the
``TORCH_SEGMENT_TOMOGRAM_BOUNDARIES_CACHE`` environment variable to use another
directory. It is read with ``torch.load(weights_only=True)``, so no code is
unpickled and neither Lightning nor MONAI is needed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pooch
import torch

from torch_segment_tomogram_boundaries._unet import SlabUNet

CACHE_ENV_VAR = "TORCH_SEGMENT_TOMOGRAM_BOUNDARIES_CACHE"
CHECKPOINT_NAME = "tomo_slab.ckpt"
CHECKPOINT_SHA256 = "d3bf10379a4ae804384d35aa427cfd124082bf17f9271267da725e766d69d2e9"
ZENODO_DOI = "10.5281/zenodo.17344782"

#: Network configuration of the released checkpoint.
MODEL_CONFIG: dict[str, object] = {
    "in_channels": 1,
    "out_channels": 1,
    "channels": (48, 96, 192, 384),
    "strides": (2, 2, 2),
    "num_res_units": 2,
    "dropout": 0.1,
}
#: Volume shape (d, h, w) the checkpoint was trained at, if it does not say.
DEFAULT_TARGET_SHAPE = (256, 512, 512)

_POOCH = pooch.create(
    path=pooch.os_cache("torch-segment-tomogram-boundaries"),
    base_url=f"doi:{ZENODO_DOI}",
    registry={CHECKPOINT_NAME: f"sha256:{CHECKPOINT_SHA256}"},
    env=CACHE_ENV_VAR,
)


def fetch_checkpoint() -> Path:
    """Return the local path of the released checkpoint, downloading it if needed.

    Returns
    -------
    path: Path
        Path to the verified checkpoint file.
    """
    return Path(_POOCH.fetch(CHECKPOINT_NAME))


def load_slab_unet(
    checkpoint: str | Path | None = None,
) -> tuple[SlabUNet, tuple[int, int, int]]:
    """Build the U-Net in eval mode from a Lightning checkpoint.

    Parameters
    ----------
    checkpoint: str | Path | None
        Checkpoint file. ``None`` fetches the released one.

    Returns
    -------
    model: SlabUNet
        The network on the CPU, in eval mode.
    target_shape: tuple[int, int, int]
        Shape (d, h, w) every tomogram is resampled to before inference.
    """
    path = fetch_checkpoint() if checkpoint is None else Path(checkpoint)
    return _load(str(path))


@lru_cache(maxsize=2)
def _load(path: str) -> tuple[SlabUNet, tuple[int, int, int]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = {
        k.removeprefix("model."): v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.")
    }
    model = SlabUNet(**MODEL_CONFIG)  # type: ignore[arg-type]
    model.load_state_dict(state, strict=True)
    model.eval()
    shape = (ckpt.get("hyper_parameters") or {}).get("target_shape")
    target = tuple(int(n) for n in shape) if shape else DEFAULT_TARGET_SHAPE
    if len(target) != 3:
        raise ValueError(f"checkpoint target_shape must have 3 entries, got {target}")
    return model, (target[0], target[1], target[2])
