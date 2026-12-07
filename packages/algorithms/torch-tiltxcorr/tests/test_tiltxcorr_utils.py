import math

import torch

from torch_tiltxcorr.utils import (
    accumulate_shifts_from_stretched_images,
    taper_image_edges,
)


def test_taper_image_edges_keeps_center_and_zeros_corners():
    images = torch.ones(2, 40, 40)
    tapered = taper_image_edges(images)
    assert tapered.shape == images.shape
    # flat central region (well within the 90% inner width) is untouched
    assert torch.allclose(tapered[:, 15:25, 15:25], torch.ones(2, 10, 10))
    # the very corners sit outside the taper's smoothing radius -> zeroed
    assert torch.allclose(tapered[:, 0, 0], torch.zeros(2))
    assert torch.allclose(tapered[:, -1, -1], torch.zeros(2))


def test_taper_image_edges_broadcasts_over_leading_dims():
    torch.manual_seed(0)
    images = torch.rand(3, 5, 32, 32)
    tapered = taper_image_edges(images)
    assert tapered.shape == images.shape
    assert torch.allclose(tapered[1, 2], taper_image_edges(images[1, 2]))


def test_accumulate_shifts_is_a_cumulative_sum_without_foreshortening():
    torch.manual_seed(0)
    pairwise_shifts = torch.randn(6, 2)
    pairwise_shifts[0] = 0
    shifts = accumulate_shifts_from_stretched_images(
        pairwise_shifts, tilt_angles=torch.zeros(6), tilt_axis_angle=85.0
    )
    assert torch.allclose(shifts, torch.cumsum(pairwise_shifts, dim=0), atol=1e-6)


def test_accumulate_shifts_foreshortens_earlier_shifts_across_the_tilt_axis():
    """A shift carried to a higher tilt shrinks perpendicular to the tilt axis.

    Regression test: the shifts used to be summed as they were, so a shift
    found at low tilt was carried to every higher tilt at full length.
    """
    tilt_angles = torch.tensor([0.0, 30.0, 60.0])
    pairwise_shifts = torch.tensor([[0.0, 0.0], [4.0, 8.0], [0.0, 0.0]])
    # tilt axis along y: the x component is the one perpendicular to it
    shifts = accumulate_shifts_from_stretched_images(
        pairwise_shifts, tilt_angles=tilt_angles, tilt_axis_angle=0.0
    )
    foreshortening = math.cos(math.radians(60.0)) / math.cos(math.radians(30.0))
    expected = torch.tensor([[0.0, 0.0], [4.0, 8.0], [4.0, 8.0 * foreshortening]])
    assert torch.allclose(shifts, expected, atol=1e-5)
