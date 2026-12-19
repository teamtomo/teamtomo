import pytest
import torch

from torch_segment_tomogram_boundaries import SlabUNet, load_slab_unet
from torch_segment_tomogram_boundaries._weights import MODEL_CONFIG


def test_load_lightning_checkpoint(tiny_checkpoint):
    model, target_shape = load_slab_unet(tiny_checkpoint)
    assert target_shape == (16, 32, 48)
    assert not model.training
    torch.manual_seed(0)
    expected = SlabUNet(**MODEL_CONFIG).state_dict()
    for k, v in model.state_dict().items():
        assert torch.equal(v, expected[k])


@pytest.mark.network
@pytest.mark.slow
def test_released_checkpoint():
    model, target_shape = load_slab_unet()
    assert target_shape == (256, 512, 512)
    assert sum(p.numel() for p in model.parameters()) > 1_000_000
