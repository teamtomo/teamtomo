"""Load the pretrained checkpoints without unpickling arbitrary objects.

The archive holds PyTorch Lightning checkpoints (``iter<k>/model.ckpt``). Each
is read from the zip as bytes, checked against its pinned sha256 and opened
with ``torch.load(weights_only=True)``, which only rebuilds tensors and plain
containers. Only the network's ``state_dict`` entries are used; their names
are mapped onto :class:`MisalignmentScorer` and every expected tensor must be
present with the expected shape.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from typing import TYPE_CHECKING

import torch

from torch_estimate_tomogram_misalignment._registry import (
    ARCHIVE_ROOT,
    CHECKPOINT_SHA256,
)
from torch_estimate_tomogram_misalignment.model import MisalignmentScorer

if TYPE_CHECKING:
    from pathlib import Path

# Lightning saves the wrapped network as ``net`` (``net._orig_mod`` when it was
# torch.compile'd); inside it, ``conv`` is an nn.Sequential of
# (Conv3d, GroupNorm, SiLU) x 6 + pooling and ``features`` is
# (Linear, LayerNorm, SiLU).
_PREFIX = re.compile(r"^net\.(_orig_mod\.)?")
_CONV = re.compile(r"^conv\.(\d+)\.(weight|bias)$")
_FEATURES = {"features.0": "fc", "features.1": "fc_norm"}


def _rename(key: str) -> str:
    """Map a MissAlignment ``Compact3DConvNet`` key onto MisalignmentScorer."""
    if m := _CONV.match(key):
        index, param = int(m.group(1)), m.group(2)
        block, position = divmod(index, 3)
        if position == 2:
            raise KeyError(f"unexpected parameter {key!r} (an activation)")
        return f"blocks.{block}.{('conv', 'norm')[position]}.{param}"
    module, _, param = key.rpartition(".")
    return f"{_FEATURES.get(module, module)}.{param}"


def checkpoint_state_dict(checkpoint: dict) -> dict[str, torch.Tensor]:
    """Convert a MissAlignment Lightning checkpoint to a MisalignmentScorer state.

    Parameters
    ----------
    checkpoint: dict
        The checkpoint as returned by ``torch.load(weights_only=True)``.

    Returns
    -------
    state_dict: dict[str, torch.Tensor]
        Tensors keyed by :class:`MisalignmentScorer` parameter names.
    """
    state = {}
    for key, value in checkpoint["state_dict"].items():
        if _PREFIX.match(key):
            state[_rename(_PREFIX.sub("", key))] = value
    expected = MisalignmentScorer().state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(
            "checkpoint does not match the Compact3DConvNet architecture: "
            f"missing {missing}, unexpected {unexpected}"
        )
    for key, value in state.items():
        if value.shape != expected[key].shape:
            raise ValueError(
                f"{key}: checkpoint shape {tuple(value.shape)} != "
                f"expected {tuple(expected[key].shape)}"
            )
    return state


def read_checkpoint(archive: str | Path, iteration: int) -> dict:
    """Read and verify one checkpoint from the weights archive.

    Parameters
    ----------
    archive: str | Path
        Path to ``easymode_missalignment.zip``.
    iteration: int
        Which checkpoint (1-8).

    Returns
    -------
    checkpoint: dict
        The checkpoint, loaded with ``torch.load(weights_only=True)``.
    """
    if iteration not in CHECKPOINT_SHA256:
        raise ValueError(f"iteration must be one of {list(CHECKPOINT_SHA256)}")
    with zipfile.ZipFile(archive) as zf:
        data = zf.read(f"{ARCHIVE_ROOT}/iter{iteration}/model.ckpt")
    sha256 = hashlib.sha256(data).hexdigest()
    if sha256 != CHECKPOINT_SHA256[iteration]:
        raise ValueError(
            f"iter{iteration}/model.ckpt has sha256 {sha256}, "
            f"expected {CHECKPOINT_SHA256[iteration]}"
        )
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)  # type: ignore[no-any-return]


def load_model(archive: str | Path, iteration: int) -> MisalignmentScorer:
    """Build a MisalignmentScorer with pretrained weights, in eval mode.

    Parameters
    ----------
    archive: str | Path
        Path to ``easymode_missalignment.zip``.
    iteration: int
        Which checkpoint (1-8).

    Returns
    -------
    model: MisalignmentScorer
        The network on the CPU, in eval mode.
    """
    model = MisalignmentScorer()
    model.load_state_dict(checkpoint_state_dict(read_checkpoint(archive, iteration)))
    return model.eval()
