"""Choice of the device to run on."""

from __future__ import annotations

import torch


def default_device() -> torch.device:
    """CUDA if available, then MPS, then the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
