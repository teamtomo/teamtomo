import pytest
import torch
from _utils import create_test_image, create_test_volume

from torch_find_peaks.find_peaks import find_peaks_2d, find_peaks_3d


def test_peak_picking_2d():
    # Format of peaks: [amplitude, y, x, sigma_y, sigma_x]
    peaks = torch.tensor([[1, 50, 50, 5, 5], [1, 30, 30, 2, 2]], dtype=torch.float32)
    data = create_test_image(size=100, peaks=peaks, noise_level=0.05)

    # Small distance and low threshold should pick extra peaks
    peak_detections, _ = find_peaks_2d(data, min_distance=1, threshold_abs=0.3)
    assert peak_detections.shape[0] > 2
    # Appropriate values should find exactly the two peaks
    peak_detections, heights = find_peaks_2d(data, min_distance=5, threshold_abs=0.5)
    assert peak_detections.shape[0] == 2
    # Assertions check coordinates in [y, x] order
    assert torch.allclose(peak_detections[0], torch.tensor([30, 30]), atol=1.5)
    assert torch.allclose(peak_detections[1], torch.tensor([50, 50]), atol=1.5)
    assert torch.allclose(heights[0], torch.tensor(1.0), atol=0.2)
    assert torch.allclose(heights[1], torch.tensor(1.0), atol=0.2)


def test_peak_picking_3d():
    # Format of peaks: [amplitude, z, y, x, sigma_z, sigma_y, sigma_x]
    peaks = torch.tensor(
        [[1, 34, 34, 34, 2, 2, 2], [1, 14, 14, 14, 2, 2, 2]], dtype=torch.float32
    )
    data = create_test_volume(size=48, peaks=peaks, noise_level=0.05)

    # Small distance and low threshold should pick extra peaks
    peak_detections, _ = find_peaks_3d(data, min_distance=1, threshold_abs=0.1)
    assert peak_detections.shape[0] > 2
    # Appropriate values should find exactly the two peaks
    peak_detections, heights = find_peaks_3d(data, min_distance=5, threshold_abs=0.5)

    assert peak_detections.shape[0] == 2
    # Assertions check coordinates in [z, y, x] order
    assert torch.allclose(peak_detections[0], torch.tensor([14, 14, 14]), atol=1.5)
    assert torch.allclose(peak_detections[1], torch.tensor([34, 34, 34]), atol=1.5)
    assert torch.allclose(heights[0], torch.tensor(1.0), atol=0.2)
    assert torch.allclose(heights[1], torch.tensor(1.0), atol=0.2)


def test_sphere_keeps_peaks_that_only_a_cube_excludes():
    volume = torch.zeros(24, 24, 24)
    volume[8, 8, 8] = 2
    volume[12, 12, 12] = 1  # 4 voxels away along each axis, 6.9 in a straight line
    in_cube, _ = find_peaks_3d(volume, min_distance=5)
    assert in_cube.tolist() == [[8, 8, 8]]
    in_sphere, heights = find_peaks_3d(volume, min_distance=5, exclusion="sphere")
    assert in_sphere.tolist() == [[8, 8, 8], [12, 12, 12]]
    assert heights.tolist() == [2, 1]
    in_sphere, _ = find_peaks_3d(volume, min_distance=7, exclusion="sphere")
    assert in_sphere.tolist() == [[8, 8, 8]]


def test_sphere_allows_peaks_at_exactly_min_distance():
    volume = torch.zeros(16, 16, 16)
    volume[4, 4, 4] = 2
    volume[4, 7, 8] = 1  # 5 voxels away
    peaks, _ = find_peaks_3d(volume, min_distance=5, exclusion="sphere")
    assert len(peaks) == 2
    peaks, _ = find_peaks_3d(volume, min_distance=5.01, exclusion="sphere")
    assert len(peaks) == 1


@pytest.mark.parametrize("min_distance", [1, 2.5, 6])
def test_sphere_peaks_match_a_direct_search(min_distance):
    volume = torch.randn(20, 25, 30, generator=torch.Generator().manual_seed(0))
    volume[:5] = -torch.inf  # not searched, so without peaks
    peaks, heights = find_peaks_3d(
        volume, min_distance, threshold_abs=-torch.inf, exclusion="sphere"
    )
    assert heights[0] == volume.max()
    assert (heights.diff() <= 0).all()
    assert heights.isfinite().all()

    reach = int(min_distance / 3**0.5)
    candidates, values = find_peaks_3d(volume, reach, threshold_abs=-torch.inf)
    candidates = candidates[values.argsort(descending=True, stable=True)].double()
    expected = candidates[:1]
    for point in candidates[1:]:
        if (expected - point).norm(dim=-1).min() >= min_distance:
            expected = torch.cat([expected, point[None]])
    assert torch.equal(peaks, expected.long())


def test_sphere_without_peaks_and_invalid_arguments():
    volume = torch.zeros(8, 8, 8)
    peaks, heights = find_peaks_3d(volume, min_distance=3, exclusion="sphere")
    assert peaks.shape == (0, 3)
    assert heights.shape == (0,)
    with pytest.raises(ValueError, match="exclusion"):
        find_peaks_3d(volume, exclusion="ball")
    with pytest.raises(ValueError, match="integer"):
        find_peaks_3d(volume, min_distance=2.5)
