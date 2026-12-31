"""Reconstruction on a GPU matches the CPU."""

import pytest
import torch
from torch_cryo_image_models import TiltSeries

from torch_reconstruct_tomogram import reconstruct_subvolume, reconstruct_tomogram

GPU_DEVICES = [
    name
    for name, available in (
        ("cuda", torch.cuda.is_available()),
        ("mps", torch.backends.mps.is_available()),
    )
    if available
]


# torch's MPS rfftn emits this deprecation warning on every call (torch 2.10)
@pytest.mark.filterwarnings("ignore:An output with one or more elements was resized")
@pytest.mark.parametrize("device", GPU_DEVICES)
def test_reconstruction(device):
    images = torch.randn((3, 32, 32), generator=torch.Generator().manual_seed(0))
    points = torch.tensor([[0.0, 0.0, 0.0], [2.0, -5.0, 4.0]])

    def reconstruct(device):
        tilt_series = TiltSeries(
            tilt_angles=torch.tensor([-30.0, 0.0, 30.0]),
            tilt_axis_angle=torch.tensor(5.0),
            sample_translations=torch.tensor([[1.0, 0.5], [0.0, 0.0], [-0.7, 1.2]]),
            pixel_spacing=1.0,
            device=device,
        )
        kwargs = {"sidelength": 8, "images": images.to(device)}
        return (
            reconstruct_subvolume(tilt_series, points.to(device), **kwargs),
            reconstruct_tomogram(tilt_series, (16, 24, 20), **kwargs),
        )

    for actual, expected in zip(reconstruct(device), reconstruct("cpu"), strict=True):
        assert actual.device.type == device
        atol = 1e-4 * expected.abs().max().item()
        torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=0)
