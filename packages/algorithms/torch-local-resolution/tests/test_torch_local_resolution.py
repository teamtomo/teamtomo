"""Tests for estimate_local_resolution."""

import math
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from torch_local_resolution import estimate_local_resolution

WINDOWS_RADII = [3, 5, 7]
NUM_RADII = len(WINDOWS_RADII)
RESOLUTIONS = [3.0, 4.0, 5.0]
APIX = 1.5


def _make_random_bzyx_half_maps(
    spatial_shape: tuple[int, ...],
    batch_size: int = 1,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build paired half-maps with shape (B, Z, Y, X).

    ``spatial_shape`` is ``(Y, X)`` for 2D (stored as Z=1) or ``(Z, Y, X)`` for 3D.
    """
    generator = torch.manual_seed(seed)
    if len(spatial_shape) == 2:
        z, y, x = 1, spatial_shape[0], spatial_shape[1]
    elif len(spatial_shape) == 3:
        z, y, x = spatial_shape
    else:
        msg = f"spatial_shape must be (Y, X) or (Z, Y, X), got {spatial_shape!r}"
        raise ValueError(msg)
    noise_scale = 0.5
    shared = torch.randn(batch_size, z, y, x, generator=generator)
    noise1 = torch.randn(batch_size, z, y, x, generator=generator)
    noise2 = torch.randn(batch_size, z, y, x, generator=generator)
    half1 = shared + noise_scale * noise1
    half2 = shared + noise_scale * noise2
    return half1, half2


def _expected_shape(
    spatial_shape: tuple[int, ...],
    step_size: int,
    batch_size: int = 1,
    num_radii: int | None = None,
) -> torch.Size:
    """Expected output shape: (batch, num_radii, *spatial)."""
    if num_radii is None:
        num_radii = NUM_RADII
    spatial = tuple(math.ceil(s / step_size) for s in spatial_shape)
    return torch.Size([batch_size, num_radii, *list(spatial)])


def _estimate(half1: torch.Tensor, half2: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return estimate_local_resolution(
        apix=APIX,
        windows_radii=WINDOWS_RADII,
        resolutions=RESOLUTIONS,
        batch_half_map1=half1,
        batch_half_map2=half2,
        **kwargs,
    )


@pytest.mark.parametrize("skip_statistics", [False, True])
@pytest.mark.parametrize("spatial_shape", [(64, 64), (32, 32, 32)])
def test_output_shape(spatial_shape, skip_statistics):
    """Output shape should be (1, num_radii, *spatial), steps rounded up."""
    half_maps = _make_random_bzyx_half_maps(spatial_shape=spatial_shape)
    result = _estimate(*half_maps, step_size=5, skip_statistics=skip_statistics)
    assert result.shape == _expected_shape(spatial_shape, step_size=5)


def test_batch_output_shape():
    """Batch dim should match number of input maps."""
    spatial_shape = (32, 32, 32)
    half_maps = _make_random_bzyx_half_maps(spatial_shape=spatial_shape, batch_size=2)
    result = _estimate(*half_maps)
    assert result.shape == _expected_shape(spatial_shape, step_size=3, batch_size=2)


def test_real_space_shuffle_2d():
    """The real-space shuffle gives p-values in 2D, where there is no baseline."""
    half_maps = _make_random_bzyx_half_maps(spatial_shape=(64, 64))
    result = _estimate(*half_maps, do_phase_permutation=False)
    assert result.shape == _expected_shape((64, 64), step_size=3)
    assert torch.all((result >= 0) & (result <= 1))


class TestSkipStatistics:
    """Verify skip_statistics=True returns raw cosine-similarity correlations."""

    def test_does_not_depend_on_the_scan_batch_size(self):
        """Positions scanned in several chunks give what one chunk gives."""
        half_maps = _make_random_bzyx_half_maps(spatial_shape=(32, 32, 32))
        whole = _estimate(*half_maps, skip_statistics=True)
        assert whole[0, 0].numel() > 100
        chunked = _estimate(*half_maps, skip_statistics=True, batch_size=100)
        torch.testing.assert_close(chunked, whole, rtol=0, atol=1e-6)

    def test_maps_of_a_batch_are_independent(self):
        """Each map of a batch gives what it gives alone."""
        half1, half2 = _make_random_bzyx_half_maps(
            spatial_shape=(32, 32, 32), batch_size=3
        )
        batch = _estimate(half1, half2, skip_statistics=True)
        assert batch.shape[0] == 3
        for i in range(3):
            single = _estimate(half1[[i]], half2[[i]], skip_statistics=True)
            torch.testing.assert_close(batch[i], single[0], rtol=0, atol=1e-6)

    def test_identical_maps_high_correlation(self):
        """Identical half-maps should yield correlation values near 1."""
        half1, _ = _make_random_bzyx_half_maps(spatial_shape=(32, 32, 32))
        result = estimate_local_resolution(
            apix=APIX,
            windows_radii=WINDOWS_RADII,
            resolutions=RESOLUTIONS,
            batch_half_map1=half1,
            batch_half_map2=half1,
            skip_statistics=True,
        )
        assert torch.all(result > 0.9), (
            "Identical maps should give high correlation"
            f"got min={result.min().item():.4f}"
        )

    def test_permutation_params_do_not_affect_output(self):
        """Statistics-only params must not affect output when skip_statistics=True.

        do_phase_permutation, n_random_maps, reference_dist_size are all
        irrelevant when skip_statistics=True; output must be identical.
        """
        half1, half2 = _make_random_bzyx_half_maps(spatial_shape=(32, 32, 32))
        common_kw = {
            "apix": APIX,
            "windows_radii": WINDOWS_RADII,
            "resolutions": RESOLUTIONS,
            "batch_half_map1": half1,
            "batch_half_map2": half2,
            "skip_statistics": True,
        }
        result_a = estimate_local_resolution(
            **common_kw,
            do_phase_permutation=True,
            n_random_maps=0,
            reference_dist_size=10000,
        )
        result_b = estimate_local_resolution(
            **common_kw,
            do_phase_permutation=False,
            n_random_maps=50,
            reference_dist_size=500,
        )
        assert torch.equal(result_a, result_b), (
            "do_phase_permutation / n_random_maps / reference_dist_size should "
            "have no effect when skip_statistics=True"
        )


BASELINES_DIR = Path(__file__).parent / "baselines"


class TestRegressionBaselines:
    """Regression tests: fixed seed -> near-exact output.

    These tests require baseline ``.pt`` files in ``baselines/``.
    """

    @staticmethod
    def _load_baseline(name: str) -> torch.Tensor:
        path = BASELINES_DIR / name
        if not path.exists():
            pytest.skip(
                f"Baseline file {path} not found. Generate regression baselines first."
            )
        return torch.load(path, weights_only=True)

    def test_regression_3d_phase_permutation(self):
        """3D output with phase permutation must match stored baseline."""
        half1, half2 = _make_random_bzyx_half_maps(spatial_shape=(32, 32, 32))
        result = estimate_local_resolution(
            apix=APIX,
            windows_radii=WINDOWS_RADII,
            resolutions=RESOLUTIONS,
            batch_half_map1=half1,
            batch_half_map2=half2,
            do_phase_permutation=True,
        )
        expected = self._load_baseline("regression_3d_phase_seed42.pt")
        torch.testing.assert_close(
            result,
            expected,
            rtol=1e-4,
            atol=1e-4,
            msg=(
                "3D phase-permutation output changed vs stored baseline. "
                "If intentional, re-run generate_regression_baselines.py."
            ),
        )

    def test_regression_3d_real_space_shuffle(self):
        """3D output with real-space shuffle must match stored baseline."""
        half1, half2 = _make_random_bzyx_half_maps(spatial_shape=(32, 32, 32))
        result = estimate_local_resolution(
            apix=APIX,
            windows_radii=WINDOWS_RADII,
            resolutions=RESOLUTIONS,
            batch_half_map1=half1,
            batch_half_map2=half2,
            do_phase_permutation=False,
        )
        expected = self._load_baseline("regression_3d_shuffle_seed42.pt")
        torch.testing.assert_close(
            result,
            expected,
            rtol=1e-4,
            atol=1e-4,
            msg=(
                "3D real-space-shuffle output changed vs stored baseline. "
                "If intentional, re-run generate_regression_baselines.py."
            ),
        )

    def test_regression_2d_phase_permutation(self):
        """2D output with phase permutation must match stored baseline."""
        half1, half2 = _make_random_bzyx_half_maps(spatial_shape=(64, 64))
        result = estimate_local_resolution(
            apix=APIX,
            windows_radii=WINDOWS_RADII,
            resolutions=RESOLUTIONS,
            batch_half_map1=half1,
            batch_half_map2=half2,
            do_phase_permutation=True,
        )
        expected = self._load_baseline("regression_2d_phase_seed42.pt")
        torch.testing.assert_close(
            result,
            expected,
            rtol=1e-4,
            atol=1e-4,
            msg=(
                "2D phase-permutation output changed vs stored baseline. "
                "If intentional, re-run generate_regression_baselines.py."
            ),
        )

    def test_regression_3d_skip_statistics(self):
        """3D output with skip_statistics must match stored baseline."""
        half1, half2 = _make_random_bzyx_half_maps(spatial_shape=(32, 32, 32))
        result = estimate_local_resolution(
            apix=APIX,
            windows_radii=WINDOWS_RADII,
            resolutions=RESOLUTIONS,
            batch_half_map1=half1,
            batch_half_map2=half2,
            skip_statistics=True,
        )
        expected = self._load_baseline("regression_3d_skip_statistics_seed42.pt")
        torch.testing.assert_close(
            result,
            expected,
            rtol=1e-4,
            atol=1e-4,
            msg=(
                "3D skip_statistics output changed vs stored baseline. "
                "If intentional, re-run generate_regression_baselines.py."
            ),
        )

    def test_regression_2d_skip_statistics(self):
        """2D output with skip_statistics must match stored baseline."""
        half1, half2 = _make_random_bzyx_half_maps(spatial_shape=(64, 64))
        result = estimate_local_resolution(
            apix=APIX,
            windows_radii=WINDOWS_RADII,
            resolutions=RESOLUTIONS,
            batch_half_map1=half1,
            batch_half_map2=half2,
            skip_statistics=True,
        )
        expected = self._load_baseline("regression_2d_skip_statistics_seed42.pt")
        torch.testing.assert_close(
            result,
            expected,
            rtol=1e-4,
            atol=1e-4,
            msg=(
                "2D skip_statistics output changed vs stored baseline. "
                "If intentional, re-run generate_regression_baselines.py."
            ),
        )


class TestComputeResolutionValidation:
    """Invalid inputs raise pydantic.ValidationError."""

    def _valid_half_maps(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8)

    def _call(self, **overrides: Any) -> None:
        h1, h2 = self._valid_half_maps()
        kw: dict[str, Any] = {
            "apix": APIX,
            "windows_radii": [3.0],
            "resolutions": [5.0],
            "batch_half_map1": h1,
            "batch_half_map2": h2,
        }
        kw.update(overrides)
        estimate_local_resolution(**kw)

    def test_wrong_ndim(self):
        half1 = torch.zeros(1, 8, 8)
        half2 = torch.zeros(1, 8, 8)
        with pytest.raises(ValidationError):
            self._call(batch_half_map1=half1, batch_half_map2=half2)

    def test_shape_mismatch(self):
        half1 = torch.zeros(1, 1, 8, 8)
        half2 = torch.zeros(1, 1, 4, 4)
        with pytest.raises(ValidationError):
            self._call(batch_half_map1=half1, batch_half_map2=half2)

    def test_empty_batch(self):
        half1 = torch.zeros(0, 1, 4, 4)
        half2 = torch.zeros(0, 1, 4, 4)
        with pytest.raises(ValidationError):
            self._call(batch_half_map1=half1, batch_half_map2=half2)

    def test_apix_non_positive(self):
        with pytest.raises(ValidationError):
            self._call(apix=0.0)

    def test_empty_windows_radii(self):
        with pytest.raises(ValidationError):
            self._call(windows_radii=[], resolutions=[])

    def test_windows_resolutions_length_mismatch(self):
        with pytest.raises(ValidationError):
            self._call(windows_radii=[1.0, 2.0], resolutions=[5.0])

    def test_non_positive_window_radius(self):
        with pytest.raises(ValidationError):
            self._call(windows_radii=[0.0], resolutions=[5.0])

    def test_non_positive_resolution(self):
        with pytest.raises(ValidationError):
            self._call(windows_radii=[3.0], resolutions=[0.0])

    def test_negative_gpu_id(self):
        with pytest.raises(ValidationError):
            self._call(gpu_id=-1)

    @pytest.mark.skipif(
        torch.cuda.is_available(),
        reason="requires CUDA to be unavailable",
    )
    def test_gpu_id_requires_cuda(self):
        with pytest.raises(ValidationError, match="CUDA"):
            self._call(gpu_id=0)
