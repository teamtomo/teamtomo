import pytest
import torch

from torch_estimate_tomogram_misalignment import MisalignmentScorer


def test_output_shapes():
    model = MisalignmentScorer().eval()
    with torch.no_grad():
        score, log_precision = model(torch.randn(3, 1, 96, 96, 96))
    assert score.shape == (3,)
    assert log_precision.shape == (3,)


@pytest.mark.parametrize("size", [32, 64, 80])
def test_other_patch_sizes(size):
    model = MisalignmentScorer().eval()
    with torch.no_grad():
        score, _ = model(torch.randn(1, 1, size, size, size))
    assert torch.isfinite(score).all()


def test_parameter_count():
    # Compact3DConvNet: 6 conv+GN blocks, Linear(64, 16) + LayerNorm, two heads
    n = sum(p.numel() for p in MisalignmentScorer().parameters())
    assert n == 295_825


def test_batch_independent():
    torch.manual_seed(0)
    model = MisalignmentScorer().eval()
    x = torch.randn(4, 1, 48, 48, 48)
    with torch.no_grad():
        batched = model(x)[0]
        single = torch.cat([model(x[i : i + 1])[0] for i in range(4)])
    torch.testing.assert_close(batched, single, rtol=1e-5, atol=1e-5)
