import pytest
import torch

from torch_segment_tomogram_boundaries import SlabUNet
from torch_segment_tomogram_boundaries._weights import MODEL_CONFIG


def test_output_shape():
    model = SlabUNet(**MODEL_CONFIG).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 64, 96))
    assert out.shape == (2, 1, 64, 96)


def test_matches_monai():
    nets = pytest.importorskip("monai.networks.nets")
    torch.manual_seed(0)
    ref = nets.UNet(spatial_dims=2, **MODEL_CONFIG).eval()
    mine = SlabUNet(**MODEL_CONFIG).eval()
    mine.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(2, 1, 64, 128)
    with torch.no_grad():
        assert torch.equal(ref(x), mine(x))
