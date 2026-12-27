import pytest
import torch

from torch_fourier_shift import phase_shift_grids


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_cached_grid_matches_uncached(ndim):
    """Cached results equal the uncached one, and the second call uses the cache."""
    phase_shift_grid = getattr(phase_shift_grids, f"phase_shift_grid_{ndim}d")
    cached_frequencies = getattr(phase_shift_grids, f"fftfreq_grid_{ndim}d_with_cache")
    shifts = torch.randn(1, ndim)
    kwargs = {"image_shape": (16,) * ndim, "rfft": False, "fftshift": False}
    cached_frequencies.cache_clear()

    uncached = phase_shift_grid(shifts, cache_intermediates=False, **kwargs)
    assert cached_frequencies.cache_info().misses == 0
    for _ in range(2):
        cached = phase_shift_grid(shifts, cache_intermediates=True, **kwargs)
        torch.testing.assert_close(cached, uncached)
    assert cached_frequencies.cache_info().hits == 1
