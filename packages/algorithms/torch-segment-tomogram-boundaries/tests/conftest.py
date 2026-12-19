from pathlib import Path

import pytest
import torch

from torch_segment_tomogram_boundaries import SlabUNet
from torch_segment_tomogram_boundaries._weights import MODEL_CONFIG


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    """A Lightning-style checkpoint with random weights and a small target shape."""
    torch.manual_seed(0)
    model = SlabUNet(**MODEL_CONFIG)
    state = {f"model.{k}": v for k, v in model.state_dict().items()}
    state["loss_function.pos_weight"] = torch.ones(1)  # non-model entries are ignored
    path = tmp_path / "tiny.ckpt"
    torch.save(
        {"state_dict": state, "hyper_parameters": {"target_shape": (16, 32, 48)}},
        path,
    )
    return path
