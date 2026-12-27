"""Motion correction on a GPU matches the CPU."""

import pytest
import torch
from _rough_motion import motion_gradients, rough_movie_and_field

from torch_motion_correction.correct_motion import (
    correct_motion,
    correct_motion_fast,
    correct_motion_slow,
    correct_motion_two_grids,
)
from torch_motion_correction.deformation_field import DeformationField

GPU_DEVICES = [
    name
    for name, available in (
        ("cuda", torch.cuda.is_available()),
        ("mps", torch.backends.mps.is_available()),
    )
    if available
]


@pytest.mark.parametrize("device", GPU_DEVICES)
@pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
def test_correct_motion(device, grid_type):
    image, field = rough_movie_and_field(grid_type)
    expected = correct_motion(image, field, pixel_spacing=2.0)
    on_gpu = correct_motion(image.to(device), field.to(device), pixel_spacing=2.0)
    torch.testing.assert_close(on_gpu.cpu(), expected, atol=1e-4, rtol=0)
    # frames kept on the CPU, corrected on the GPU one at a time
    streamed = correct_motion(
        image, field, pixel_spacing=2.0, device=torch.device(device)
    )
    assert streamed.device == image.device
    torch.testing.assert_close(streamed, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("device", GPU_DEVICES)
def test_correct_motion_gradients(device):
    image, field = rough_movie_and_field("catmull_rom")
    expected = motion_gradients(correct_motion, image, field)
    actual = motion_gradients(correct_motion, image.to(device), field.to(device))
    for a, e in zip(actual, expected, strict=True):
        atol = 2e-4 * e.abs().max().item()
        torch.testing.assert_close(a.cpu(), e, atol=atol, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_correct_motion_fast_streams_frames():
    """The frames stay on the CPU and are corrected on the GPU."""
    image, _ = rough_movie_and_field("catmull_rom")
    shifts = torch.linspace(-6.0, 6.0, 2 * image.shape[0]).view(2, -1, 1, 1)
    field = DeformationField(data=shifts)
    expected = correct_motion_fast(image, field, pixel_spacing=2.0)
    streamed = correct_motion_fast(
        image, field, pixel_spacing=2.0, device=torch.device("cuda")
    )
    assert streamed.device == image.device
    torch.testing.assert_close(streamed, expected, atol=1e-4, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_correct_motion_slow():
    image, field = rough_movie_and_field("catmull_rom")
    cuda = torch.device("cuda")
    expected = correct_motion_slow(image, field, pixel_spacing=2.0)
    actual = correct_motion_slow(image, field, pixel_spacing=2.0, device=cuda)
    assert actual.device.type == "cuda"
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_correct_motion_two_grids():
    image, field = rough_movie_and_field("catmull_rom")
    base = DeformationField(data=0.5 * field.data.flip(-1))
    cuda = torch.device("cuda")
    expected = correct_motion_two_grids(image, field, base, 2.0)
    actual = correct_motion_two_grids(
        image, field.to(cuda), base.to(cuda), 2.0, device=cuda
    )
    assert actual.device.type == "cuda"
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=0)
