import pytest
import torch

from torch_cryo_image_models import TiltSeries, crop_at_points

PIXEL = 4.0


@pytest.mark.parametrize("shape", [(48, 64), (47, 63)])
@pytest.mark.parametrize("sidelength", [8, 9])
def test_patches_are_centred_on_the_projected_points(shape, sidelength):
    tilt_series = TiltSeries(
        [-30.0, 0.0, 30.0], 5.0, torch.tensor([[7.0, -3.0], [0.0, 0.0], [-5.0, 9.0]])
    )
    points = torch.tensor([[10.0, 20.0, -30.0], [-5.0, 0.0, 40.0]])
    center = torch.tensor([shape[0] // 2, shape[1] // 2])
    expected = tilt_series.project_points(points) / PIXEL + center

    # smooth blobs, so that the subpixel shift is accurate
    grid = torch.stack(
        torch.meshgrid(*(torch.arange(n) for n in shape), indexing="ij"), dim=-1
    )
    for i in range(len(points)):
        offset = grid - expected[i][:, None, None]
        images = torch.exp(-offset.square().sum(dim=-1) / 4)
        patches, positions = crop_at_points(
            images, tilt_series, points, sidelength, PIXEL, return_rfft=False
        )
        torch.testing.assert_close(positions, expected)
        assert patches.shape == (2, 3, sidelength, sidelength)
        middle = sidelength // 2
        torch.testing.assert_close(
            patches[i, :, middle, middle], torch.ones(3), atol=0.02, rtol=0
        )


@pytest.mark.parametrize("sidelength", [8, 9])
def test_rfft_has_the_patch_center_at_the_origin(sidelength):
    tilt_series = TiltSeries([-30.0, 30.0], 5.0, torch.zeros(2, 2))
    points = torch.tensor([[0.0, 0.0, 0.0]])  # on a pixel, so there is no shift
    images = torch.randn(2, 40, 41, generator=torch.Generator().manual_seed(0))
    args = images, tilt_series, points, sidelength, PIXEL
    patches, _ = crop_at_points(*args, return_rfft=False)
    dft, _ = crop_at_points(*args)
    expected = torch.fft.rfftn(torch.fft.ifftshift(patches, (-2, -1)), dim=(-2, -1))
    torch.testing.assert_close(dft, expected, atol=1e-4, rtol=1e-4)
