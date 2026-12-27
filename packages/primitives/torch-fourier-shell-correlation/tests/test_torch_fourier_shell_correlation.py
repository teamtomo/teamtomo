import pytest
import torch

from torch_fourier_shell_correlation import (
    fourier_ring_correlation,
    fourier_shell_correlation,
)


def test_fourier_ring_correlation_2d():
    """Test 2D fourier ring correlation without batching."""
    a = torch.zeros((10, 10))
    a[4:6, 4:6] = 1

    b = a
    result = fourier_ring_correlation(a, b)
    assert torch.allclose(result, torch.ones(6))

    b = torch.rand((10, 10))
    result = fourier_ring_correlation(a, b)
    assert not torch.allclose(result, torch.ones(6))


def test_fourier_shell_correlation_3d():
    """Test 3D fourier shell correlation without batching."""
    a = torch.zeros((10, 10, 10))
    a[4:6, 4:6, 4:6] = 1

    b = a
    result = fourier_shell_correlation(a, b)
    assert torch.allclose(result, torch.ones(6))

    b = torch.rand((10, 10, 10))
    result = fourier_shell_correlation(a, b)
    assert not torch.allclose(result, torch.ones(6))


def test_batched_vs_individual_processing():
    """Test that batched processing gets the same results as individual processing."""
    torch.manual_seed(42)  # For reproducible results

    # Test 2D case
    batch_size = 3
    a_2d_batch = torch.rand((batch_size, 8, 12))
    b_2d_batch = torch.rand((batch_size, 8, 12))

    # Process as batch
    result_batch = fourier_ring_correlation(a_2d_batch, b_2d_batch)

    # Process individually
    individual_results = []
    for i in range(batch_size):
        result_individual = fourier_ring_correlation(a_2d_batch[i], b_2d_batch[i])
        individual_results.append(result_individual)
    result_individual_stacked = torch.stack(individual_results)

    # Should be identical
    assert torch.allclose(result_batch, result_individual_stacked, atol=1e-6)

    # Test 3D case
    a_3d_batch = torch.rand((batch_size, 6, 8, 10))
    b_3d_batch = torch.rand((batch_size, 6, 8, 10))

    # Process as batch
    result_batch_3d = fourier_shell_correlation(a_3d_batch, b_3d_batch)

    # Process individually
    individual_results_3d = []
    for i in range(batch_size):
        result_individual_3d = fourier_shell_correlation(a_3d_batch[i], b_3d_batch[i])
        individual_results_3d.append(result_individual_3d)
    result_individual_stacked_3d = torch.stack(individual_results_3d)

    # Should be identical
    assert torch.allclose(result_batch_3d, result_individual_stacked_3d, atol=1e-6)


def test_multidimensional_batched_vs_individual():
    """Test multi-dimensional batching gets same results as individual processing."""
    torch.manual_seed(42)

    # Test 2D case with multiple batch dimensions
    batch_shape = (2, 3)
    a_2d_multi = torch.rand((*batch_shape, 16, 16))
    b_2d_multi = torch.rand((*batch_shape, 16, 16))

    # Process as multi-batch
    result_multi_batch = fourier_ring_correlation(a_2d_multi, b_2d_multi)

    # Process individually and reconstruct
    individual_results = []
    for i in range(batch_shape[0]):
        for j in range(batch_shape[1]):
            result_individual = fourier_ring_correlation(
                a_2d_multi[i, j], b_2d_multi[i, j]
            )
            individual_results.append(result_individual)

    # Reshape to match multi-batch result
    result_individual_reshaped = torch.stack(individual_results).view(*batch_shape, -1)

    # Should be identical
    assert torch.allclose(result_multi_batch, result_individual_reshaped, atol=1e-6)


def test_partial_correlation_value():
    """Two waves in one shell, one with its sign flipped, give a known value.

    With amplitudes p and q, the correlation is (p^2 - q^2) / (p^2 + q^2).
    """
    rows, columns = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    # frequencies (3, 4) and (4, 3) are both in shell 5
    wave_p = 2 * torch.cos(2 * torch.pi * (3 * rows + 4 * columns) / 16)
    wave_q = torch.cos(2 * torch.pi * (4 * rows + 3 * columns) / 16)
    a, b = wave_p + wave_q, 3 * (wave_p - wave_q)  # the scale has no effect
    expected = pytest.approx((4 - 1) / (4 + 1), abs=1e-5)
    assert fourier_ring_correlation(a, b)[5].item() == expected
    # the same waves in every section of a volume
    a, b = a.expand(16, 16, 16), b.expand(16, 16, 16)
    assert fourier_shell_correlation(a, b)[5].item() == expected


def test_zero_input_is_one_at_dc_and_zero_elsewhere():
    """Shells without power have correlation 0, except DC, which is always 1."""
    zeros = torch.zeros((12, 12, 12))
    expected = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert torch.equal(fourier_shell_correlation(zeros, zeros), expected)
    noise = torch.rand((12, 12, 12))
    assert torch.equal(fourier_shell_correlation(zeros, noise), expected)


def test_rectangular_images():
    """Test that rectangular images work correctly."""
    torch.manual_seed(42)

    # Test 2D rectangular images
    a_rect = torch.rand((8, 12))  # 8x12 rectangular image
    b_rect = torch.rand((8, 12))

    # Should work without error
    result_rect = fourier_ring_correlation(a_rect, b_rect)

    # Should have min(8, 12) // 2 + 1 = 5 bins
    assert result_rect.shape == (5,)

    # Correlation should be bounded between -1 and 1
    assert torch.all(result_rect >= -1)
    assert torch.all(result_rect <= 1)

    # Test 3D rectangular volumes
    a_rect_3d = torch.rand((8, 10, 12))  # 8x10x12 rectangular volume
    b_rect_3d = torch.rand((8, 10, 12))

    # Should work without error
    result_rect_3d = fourier_shell_correlation(a_rect_3d, b_rect_3d)

    # Should have min(8, 10, 12) // 2 + 1 = 5 bins
    assert result_rect_3d.shape == (5,)

    # Correlation should be bounded between -1 and 1
    assert torch.all(result_rect_3d >= -1)
    assert torch.all(result_rect_3d <= 1)


def test_identical_rectangular_images():
    """Test that identical rectangular images produce correlation of 1."""
    torch.manual_seed(42)

    # Test 2D identical rectangular images
    a_rect = torch.rand((8, 12))  # 8x12 rectangular image
    b_rect = a_rect.clone()

    result_rect = fourier_ring_correlation(a_rect, b_rect)

    # Identical images should have correlation close to 1
    assert torch.allclose(result_rect, torch.ones_like(result_rect), atol=1e-6)

    # Test 3D identical rectangular volumes
    a_rect_3d = torch.rand((6, 8, 10))  # 6x8x10 rectangular volume
    b_rect_3d = a_rect_3d.clone()

    result_rect_3d = fourier_shell_correlation(a_rect_3d, b_rect_3d)

    # Identical images should have correlation close to 1
    assert torch.allclose(result_rect_3d, torch.ones_like(result_rect_3d), atol=1e-6)


def test_broadcasting_vs_individual():
    """Test that broadcasting gives same results as individual computations."""
    torch.manual_seed(42)

    # Create test data
    a_single = torch.rand((8, 12))  # Single image
    b_batch = torch.rand((3, 8, 12))  # Batch of images

    # Compute using broadcasting
    result_broadcast = fourier_ring_correlation(b_batch, a_single)

    # Compute individually
    results_individual = []
    for i in range(3):
        result_individual = fourier_ring_correlation(b_batch[i], a_single)
        results_individual.append(result_individual)
    result_individual_stacked = torch.stack(results_individual)

    # Should be identical (within numerical precision)
    assert torch.allclose(result_broadcast, result_individual_stacked, atol=1e-6)

    # Every image of one set against every image of another
    a = torch.rand((3, 1, 8, 12))
    b = torch.rand((1, 4, 8, 12))
    result_pairs = fourier_ring_correlation(a, b)
    assert result_pairs.shape == (3, 4, 5)
    for i in range(3):
        for j in range(4):
            expected = fourier_ring_correlation(a[i, 0], b[0, j])
            assert torch.allclose(result_pairs[i, j], expected, atol=1e-6)


def test_broadcasting_invalid_spatial_dims():
    """Test that broadcasting fails when spatial dimensions don't match."""
    torch.manual_seed(42)

    # Test 2D with mismatched spatial dimensions
    a = torch.rand((2, 8, 12))
    b = torch.rand((2, 10, 14))  # Different spatial dimensions

    with pytest.raises(ValueError, match="Spatial dimensions must match"):
        fourier_ring_correlation(a, b)

    # Test 3D with mismatched spatial dimensions
    a_3d = torch.rand((2, 6, 8, 10))
    b_3d = torch.rand((2, 8, 10, 12))  # Different spatial dimensions

    with pytest.raises(ValueError, match="Spatial dimensions must match"):
        fourier_shell_correlation(a_3d, b_3d)
