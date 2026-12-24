"""Tests for motion estimation functions."""

import einops
import pytest
import torch
from torch_fourier_rescale import fourier_rescale_2d
from torch_fourier_shift import fourier_shift_dft_2d
from torch_grid_utils import next_fft_size
from torch_grid_utils.patch_grid import patch_grid_lazy

from torch_motion_correction.correct_motion import correct_motion
from torch_motion_correction.deformation_field import DeformationField
from torch_motion_correction.estimate_motion_optimizer import (
    _accumulate_loss_and_gradients,
    _compute_loss,
    _phase_shift_rfft_2d,
    _prepare_patch_state,
    _process_patch_batch,
    _run_lbfgs,
    _setup_optimizer,
    estimate_local_motion,
)
from torch_motion_correction.estimate_motion_xc import (
    _apply_outlier_rejection,
    _control_points_a_patch_apart,
    _find_peaks,
    estimate_global_motion,
    estimate_motion_cross_correlation_patches,
)
from torch_motion_correction.types import (
    FourierFilterConfig,
    OptimizationConfig,
    PatchSamplingConfig,
    XCRefinementConfig,
)
from torch_motion_correction.utils import (
    make_filtered_rfft,
    prepare_patch_filters,
)


@pytest.fixture
def sample_image():
    """Create a sample image tensor for testing."""
    # Create a simple test image with some structure
    t, h, w = 5, 64, 64
    image = torch.zeros((t, h, w))
    # Add a simple pattern that shifts across frames
    for frame_idx in range(t):
        y_center = h // 2 + frame_idx * 2  # Shift down by 2 pixels per frame
        x_center = w // 2 + frame_idx * 1  # Shift right by 1 pixel per frame
        y_center = y_center % h
        x_center = x_center % w
        # Create a simple Gaussian-like blob
        y, x = torch.meshgrid(
            torch.arange(h, dtype=torch.float32),
            torch.arange(w, dtype=torch.float32),
            indexing="ij",
        )
        dist_sq = (y - y_center) ** 2 + (x - x_center) ** 2
        image[frame_idx] = torch.exp(-dist_sq / (2 * 10**2))
    return image


@pytest.fixture
def pixel_spacing():
    """Pixel spacing in Angstroms."""
    return 1.0


def _textured_movie(
    field: DeformationField, shape: tuple[int, int], seed: int = 0
) -> torch.Tensor:
    """Warp one smooth random texture by a known field, one frame per field time."""

    generator = torch.Generator().manual_seed(seed)
    texture = torch.randn(shape, generator=generator)
    kernel = torch.exp(-(torch.arange(-6, 7.0) ** 2) / (2 * 2.0**2))
    kernel = kernel / kernel.sum()
    texture = torch.nn.functional.conv2d(
        texture[None, None], kernel[None, None, :, None], padding=(6, 0)
    )
    texture = torch.nn.functional.conv2d(
        texture, kernel[None, None, None, :], padding=(0, 6)
    )[0, 0]
    t = field.resolution[0]
    return correct_motion(
        image=texture.expand(t, *shape).clone(),
        deformation_field=field,
        pixel_spacing=1.0,
        device=torch.device("cpu"),
    )


def _sub_pixel_movie() -> tuple[torch.Tensor, torch.Tensor]:
    """Frames shifted globally by fractions of a pixel, mostly within one pixel.

    Returns the movie and the expected global field, (t, 2) yx in pixels: the
    shifts that undo the motion, with their mean removed.
    """
    true = torch.tensor([[0.0, 0.0], [0.3, -0.4], [-0.6, 0.25], [1.7, -1.2]])
    movie = _textured_movie(DeformationField(data=true.T[:, :, None, None]), (256, 256))
    return movie, -(true - true.mean(dim=0))


class TestEstimateGlobalMotion:
    """Tests for estimate_global_motion function."""

    def test_basic_functionality(self, sample_image, pixel_spacing):
        """Test basic motion estimation."""
        result = estimate_global_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert isinstance(result, DeformationField)
        # Check output shape: (2, t, 1, 1) for global motion
        assert result.shape == (2, sample_image.shape[0], 1, 1)

    def test_reference_frame(self, sample_image, pixel_spacing):
        """Test that reference frame parameter works."""
        result = estimate_global_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            reference_frame=0,
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 1, 1)

    @pytest.mark.parametrize("reference_frame", [0, None])
    def test_mean_shift_removed_per_axis(
        self, sample_image, pixel_spacing, reference_frame
    ):
        """y and x shifts are each zero-mean, whichever frame is the reference."""
        result = estimate_global_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            reference_frame=reference_frame,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(
            result.data.mean(dim=(1, 2, 3)), torch.zeros(2), atol=1e-5, rtol=0
        )

    def test_different_devices(self, sample_image, pixel_spacing):
        """Test that device parameter works."""
        if torch.cuda.is_available():
            result = estimate_global_motion(
                image=sample_image,
                pixel_spacing=pixel_spacing,
                device=torch.device("cuda"),
            )
            assert result.device.type == "cuda"
        else:
            pytest.skip("CUDA not available")

    def test_fourier_filter_b_factor(self, sample_image, pixel_spacing):
        """Test that FourierFilterConfig b_factor works."""
        result = estimate_global_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            fourier_filter=FourierFilterConfig(b_factor=1000),
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 1, 1)

    def test_fourier_filter_frequency_range(self, sample_image, pixel_spacing):
        """Test that FourierFilterConfig frequency_range works."""
        result = estimate_global_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            fourier_filter=FourierFilterConfig(frequency_range=(200, 20)),
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 1, 1)

    def test_downsample_factor_is_deprecated(self, sample_image, pixel_spacing):
        """downsample_factor still works, as a working pixel spacing."""
        with pytest.warns(FutureWarning, match="downsample_factor is deprecated"):
            deprecated = estimate_global_motion(
                sample_image, pixel_spacing, downsample_factor=2
            )
        expected = estimate_global_motion(
            sample_image, pixel_spacing, working_pixel_spacing=2 * pixel_spacing
        )
        torch.testing.assert_close(deprecated.data, expected.data)

    def test_downsample_factor_and_working_pixel_spacing_conflict(
        self, sample_image, pixel_spacing
    ):
        with pytest.raises(ValueError, match="not both"):
            estimate_global_motion(
                sample_image,
                pixel_spacing,
                downsample_factor=2,
                working_pixel_spacing=3.0,
            )

    # a 2.5 A cutoff keeps 1 A/px, a 6 A one crops to the default 1.5 A/px
    @pytest.mark.parametrize("cutoff", [2.5, 6.0])
    def test_recovers_fractional_shifts(self, cutoff):
        """Peaks are refined to sub-pixel precision, also within a pixel of zero
        shift (where the periodic correlation's peak sits at its edges)."""
        movie, expected = _sub_pixel_movie()
        field = estimate_global_motion(
            movie,
            pixel_spacing=1.0,
            fourier_filter=FourierFilterConfig(
                b_factor=0, frequency_range=(100, cutoff)
            ),
        )
        estimated = field.data[:, :, 0, 0].T  # (t, 2) yx, pixels at 1 A/px
        assert (estimated - expected).abs().max() < 0.1  # whole-pixel: > 0.3

    # frames 80 px apart in total add up to a blur, unless they are aligned first
    @pytest.mark.parametrize("total_drift", [2.0, 80.0])
    @pytest.mark.parametrize("reference_frame", [None, 0])
    def test_low_dose(self, total_drift, reference_frame):
        """Frames are matched against the sum of the others, not a single noisy one."""
        t = 12
        drift = total_drift * torch.linspace(0, 1, t)[:, None]
        drift = drift * torch.tensor([0.8, -0.6])
        movie = _textured_movie(
            DeformationField(data=drift.T[..., None, None]), (512,) * 2
        )
        noise = torch.randn(movie.shape, generator=torch.Generator().manual_seed(1))
        movie = movie / movie.std() + 12 * noise

        def rms_error(reference_frame: int | None, **kwargs) -> float:
            field = estimate_global_motion(
                movie,
                pixel_spacing=1.0,
                reference_frame=reference_frame,
                fourier_filter=FourierFilterConfig(
                    b_factor=0, frequency_range=(300, 6)
                ),
                **kwargs,
            )
            error = field.data[:, :, 0, 0].T + (drift - drift.mean(dim=0))
            return error.square().sum(dim=1).mean().sqrt().item()

        middle_frame_alone = rms_error(t // 2, max_iterations=0)
        assert rms_error(reference_frame) < 0.6 * middle_frame_alone

    def test_few_frames(self):
        """Two frames move by half their relative shift each, and one does not move."""
        movie, expected = _sub_pixel_movie()
        fourier_filter = FourierFilterConfig(b_factor=0, frequency_range=(100, 2.5))
        kwargs = {"pixel_spacing": 1.0, "fourier_filter": fourier_filter}
        pair = estimate_global_motion(movie[2:], **kwargs).data[:, :, 0, 0].T
        expected = expected[2:] - expected[2:].mean(dim=0)
        torch.testing.assert_close(pair, expected, atol=0.1, rtol=0)
        assert estimate_global_motion(movie[:1], **kwargs).data.abs().max() == 0


class TestEstimateMotionCrossCorrelationPatches:
    """Tests for estimate_motion_cross_correlation_patches function."""

    def test_basic_functionality(self, sample_image, pixel_spacing):
        """Test basic patch-based motion estimation."""
        result, patch_positions = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            device=torch.device("cpu"),
        )
        assert isinstance(result, DeformationField)
        assert len(result.shape) == 4  # (2, t, gh, gw)
        assert result.shape[0] == 2  # y, x
        assert result.shape[1] == sample_image.shape[0]  # t
        assert len(patch_positions.shape) == 4  # (t, gh, gw, 3)
        assert patch_positions.shape[0] == sample_image.shape[0]  # t

    def test_reference_strategy_middle_frame(self, sample_image, pixel_spacing):
        """Test middle_frame reference strategy."""
        result, patch_positions = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            reference_strategy="middle_frame",
            device=torch.device("cpu"),
        )
        assert result.shape[0] == 2
        assert patch_positions is not None

    def test_reference_strategy_mean_except_current(self, sample_image, pixel_spacing):
        """Test mean_except_current reference strategy."""
        result, patch_positions = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            reference_strategy="mean_except_current",
            device=torch.device("cpu"),
        )
        assert result.shape[0] == 2
        assert patch_positions is not None

    def test_xc_refinement_temporal_smoothing(self, sample_image, pixel_spacing):
        """Test XCRefinementConfig temporal smoothing option."""
        result, patch_positions = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            refinement=XCRefinementConfig(
                temporal_smoothing=True, smoothing_window_size=3
            ),
            device=torch.device("cpu"),
        )
        assert result.shape[0] == 2
        assert patch_positions is not None

    def test_xc_refinement_outlier_rejection(self, sample_image, pixel_spacing):
        """Test XCRefinementConfig outlier rejection option."""
        result, patch_positions = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            refinement=XCRefinementConfig(
                outlier_rejection=True, outlier_threshold=2.0
            ),
            device=torch.device("cpu"),
        )
        assert result.shape[0] == 2
        assert patch_positions is not None

    def test_with_initial_deformation_field(self, sample_image, pixel_spacing):
        """Test with initial deformation field."""
        t = sample_image.shape[0]
        initial_field = DeformationField(data=torch.zeros((2, t, 1, 1)))
        result, patch_positions = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            initial_deformation_field=initial_field,
            device=torch.device("cpu"),
        )
        assert result.shape[0] == 2
        assert patch_positions is not None

    def test_single_patch_initial_field_is_applied_in_angstroms(self, sample_image):
        """Starting from the true 1x1 field, nothing is left to correct."""
        pixel_spacing = 2.0
        t = sample_image.shape[0]
        # sample_image moves 2 px down and 1 px right per frame
        true_shifts = torch.stack([2.0 * torch.arange(t), 1.0 * torch.arange(t)])
        true_shifts = true_shifts * pixel_spacing
        true_shifts = true_shifts - true_shifts.mean(dim=1, keepdim=True)
        result, _ = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(64, 64)),
            initial_deformation_field=DeformationField(
                data=true_shifts[:, :, None, None].clone()
            ),
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(
            result.data.mean(dim=(2, 3)), true_shifts, atol=1.0, rtol=0
        )

    def test_mean_shift_removed_per_axis(self, sample_image, pixel_spacing):
        """y and x shifts are each zero-mean, even from an offset initial field."""
        initial = torch.zeros((2, sample_image.shape[0], 1, 1))
        initial[0] += 3.0
        initial[1] -= 3.0
        result, _ = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            initial_deformation_field=DeformationField(data=initial),
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(
            result.data.mean(dim=(1, 2, 3)), torch.zeros(2), atol=1e-5, rtol=0
        )

    def test_single_patch_with_outlier_rejection(self, sample_image, pixel_spacing):
        """One patch per frame has no spread to reject outliers against."""
        result, _ = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(64, 64)),
            refinement=XCRefinementConfig(outlier_rejection=True),
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 1, 1)
        assert torch.isfinite(result.data).all()

    def test_patch_sampling_overlap(self, sample_image, pixel_spacing):
        """Test that PatchSamplingConfig overlap parameter is used."""
        # 25% overlap should give more patches than 50%
        result_25, _ = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32), overlap=0.25),
            device=torch.device("cpu"),
        )
        result_50, _ = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32), overlap=0.5),
            device=torch.device("cpu"),
        )
        # Both should be valid DeformationFields
        assert isinstance(result_25, DeformationField)
        assert isinstance(result_50, DeformationField)

    @pytest.mark.parametrize(
        "reference_strategy", ["mean_except_current", "middle_frame"]
    )
    def test_different_devices(self, sample_image, pixel_spacing, reference_strategy):
        """Test that a CPU-resident image can be processed on a CUDA device."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        assert sample_image.device.type == "cpu"
        result, patch_positions = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            reference_strategy=reference_strategy,
            device=torch.device("cuda"),
        )
        assert result.data.device.type == "cuda"
        assert patch_positions is not None
        assert sample_image.device.type == "cpu"

    def test_mean_except_current_matches_naive_leave_one_out(
        self, sample_image, pixel_spacing
    ):
        """The O(t) precomputed-sum reference must match a naive O(t^2) average.

        Guards the algebraic refactor that derives the leave-one-out reference
        via `(total - current) / (t - 1)` instead of re-summing the other
        `t - 1` frames' patches for every frame: computes the naive
        leave-one-out average directly (independent re-implementation) and
        compares its cross-correlation peak shifts against the function's
        output.
        """

        patch_sampling = PatchSamplingConfig(patch_shape=(32, 32))
        refinement = XCRefinementConfig(
            temporal_smoothing=False, outlier_rejection=False
        )
        fourier_filter = FourierFilterConfig()

        result, _ = estimate_motion_cross_correlation_patches(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            patch_sampling=patch_sampling,
            reference_strategy="mean_except_current",
            refinement=refinement,
            fourier_filter=fourier_filter,
            device=torch.device("cpu"),
            working_pixel_spacing=pixel_spacing,  # no crop, as the naive version
        )

        # Independent naive re-implementation: re-sum the other t - 1 frames'
        # patches for every frame instead of using the precomputed total.
        t, h, w = sample_image.shape
        ph, pw = patch_sampling.patch_shape
        hl, hu = int(0.25 * h), int(0.75 * h)
        wl, wu = int(0.25 * w), int(0.75 * w)
        norm_std, norm_mean = torch.std_mean(sample_image[:, hl:hu, wl:wu])

        lazy_patch_grid, data_patch_positions = patch_grid_lazy(
            images=sample_image,
            patch_shape=(1, ph, pw),
            patch_step=(1, *patch_sampling.patch_step),
            distribute_patches=patch_sampling.distribute_patches,
        )
        gh, gw = data_patch_positions.shape[1:3]
        mask, b_factor_envelope, bandpass = prepare_patch_filters(
            shape=(ph, pw),
            pixel_spacing=pixel_spacing,
            fourier_filter=fourier_filter,
            device=torch.device("cpu"),
        )
        combined_filter = bandpass * b_factor_envelope

        def get_patches(idx: int) -> torch.Tensor:
            patches = lazy_patch_grid[idx]
            patches = einops.rearrange(patches, "1 gh gw 1 ph pw -> gh gw ph pw")
            return (patches - norm_mean) / norm_std

        expected_field = torch.zeros((2, t, gh, gw))
        for frame_idx in range(t):
            frame_patches = get_patches(frame_idx)
            others = [get_patches(i) for i in range(t) if i != frame_idx]
            ref_patches = torch.stack(others, dim=0).sum(dim=0) / (t - 1)

            ref_fft = torch.fft.rfftn(ref_patches * mask, dim=(-2, -1))
            ref_fft = ref_fft * combined_filter
            frame_fft = torch.fft.rfftn(frame_patches * mask, dim=(-2, -1))
            frame_fft = frame_fft * combined_filter

            cross_corr = torch.fft.irfftn(torch.conj(ref_fft) * frame_fft, s=(ph, pw))
            peak_y, peak_x = _find_peaks(cross_corr.reshape(gh * gw, ph, pw))
            shift_y = torch.where(peak_y <= ph // 2, peak_y, peak_y - ph)
            shift_x = torch.where(peak_x <= pw // 2, peak_x, peak_x - pw)
            expected_field[0, frame_idx] = shift_y.view(gh, gw) * pixel_spacing
            expected_field[1, frame_idx] = shift_x.view(gh, gw) * pixel_spacing

        # The returned field passes through the shifts at the patch centers (up to
        # a constant per axis, from the mean removal)
        tt, yy, xx = torch.meshgrid(
            torch.linspace(0, 1, t),
            data_patch_positions[0, :, 0, 1].float() / (h - 1),
            data_patch_positions[0, 0, :, 2].float() / (w - 1),
            indexing="ij",
        )
        at_centers = einops.rearrange(
            result(torch.stack([tt, yy, xx], dim=-1)), "t gh gw yx -> yx t gh gw"
        )

        def remove_mean(field: torch.Tensor) -> torch.Tensor:
            return field - field.mean(dim=(1, 2, 3), keepdim=True)

        torch.testing.assert_close(
            remove_mean(at_centers), remove_mean(expected_field), atol=1e-4, rtol=0
        )

    @pytest.mark.parametrize("cutoff", [2.5, 6.0])  # as for the global estimate
    def test_refines_shifts_below_a_pixel(self, cutoff):
        movie, expected = _sub_pixel_movie()
        field, _ = estimate_motion_cross_correlation_patches(
            image=movie,
            pixel_spacing=1.0,
            patch_sampling=PatchSamplingConfig(patch_shape=(256, 256)),
            reference_strategy="middle_frame",
            fourier_filter=FourierFilterConfig(
                b_factor=0, frequency_range=(100, cutoff)
            ),
            refinement=XCRefinementConfig(
                temporal_smoothing=False, outlier_rejection=False
            ),
        )
        estimated = field.data[:, :, 0, 0].T  # one patch: (t, 2) yx, pixels
        assert (estimated - expected).abs().max() < 0.1


class TestOutlierRejection:
    """Tests for the per-frame patch outlier rejection."""

    @pytest.mark.parametrize("grid_shape", [(1, 3), (2, 2), (3, 3), (4, 4)])
    def test_rejects_single_outlier_in_small_grid(self, grid_shape):
        """One far-off patch is replaced, however few patches there are.

        With the standard deviation as the spread, a lone outlier among n patches
        scores sqrt(n), so at the default threshold of 3 nothing was rejected with
        nine or fewer patches.
        """
        n = grid_shape[0] * grid_shape[1]
        shift_y = torch.linspace(-0.3, 0.3, n).view(grid_shape)
        shift_x = torch.linspace(0.2, -0.2, n).view(grid_shape)
        shift_y[0, 0] = 100.0
        corrected_y, corrected_x = _apply_outlier_rejection(
            shift_y, shift_x.clone(), outlier_threshold=3.0, frame_idx=0
        )
        inliers = torch.ones(grid_shape, dtype=torch.bool)
        inliers[0, 0] = False
        assert corrected_y[0, 0] == pytest.approx(float(shift_y[inliers].mean()))
        assert corrected_x[0, 0] == pytest.approx(float(shift_x[inliers].mean()))
        torch.testing.assert_close(corrected_y[inliers], shift_y[inliers])
        torch.testing.assert_close(corrected_x[inliers], shift_x[inliers])

    @pytest.mark.parametrize(
        "shifts",
        [
            [[5.0]],  # one patch: nothing to compare against
            [[0.0, 50.0]],  # two patches: no way to tell which is wrong
            [[0.0] * 9 + [1.0] * 7],  # integer peaks, one pixel apart
        ],
    )
    def test_leaves_undecidable_shifts_alone(self, shifts):
        """Shifts are kept when no patch stands out from the others."""
        shift_y = torch.tensor(shifts)
        corrected_y, corrected_x = _apply_outlier_rejection(
            shift_y, shift_y.clone(), outlier_threshold=3.0, frame_idx=0
        )
        torch.testing.assert_close(corrected_y, shift_y)
        torch.testing.assert_close(corrected_x, shift_y)


class TestEstimateLocalMotion:
    """Tests for estimate_local_motion function."""

    def test_basic_functionality(self, sample_image, pixel_spacing):
        """Test basic local motion estimation with minimal iterations."""
        result, _ = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            optimization=OptimizationConfig(max_iterations=2),
            device=torch.device("cpu"),
        )
        assert isinstance(result, DeformationField)
        # Check output shape: (2, nt, nh, nw)
        assert result.shape == (2, sample_image.shape[0], 2, 2)

    def test_mean_shift_removed_per_axis(self, sample_image, pixel_spacing):
        """y and x shifts are each zero-mean, even from an offset initial field."""
        initial = torch.zeros((2, sample_image.shape[0], 1, 1))
        initial[0] += 3.0
        initial[1] -= 3.0
        result, _ = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 1, 1),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            initial_deformation_field=DeformationField(data=initial),
            optimization=OptimizationConfig(max_iterations=2),
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(
            result.data.mean(dim=(1, 2, 3)), torch.zeros(2), atol=1e-5, rtol=0
        )

    def test_with_initial_deformation_field(self, sample_image, pixel_spacing):
        """Test with initial deformation field."""
        initial_field = DeformationField(
            data=torch.zeros((2, sample_image.shape[0], 2, 2))
        )
        result, _ = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            initial_deformation_field=initial_field,
            optimization=OptimizationConfig(max_iterations=2),
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 2, 2)

    def test_different_optimizers(self, sample_image, pixel_spacing):
        """Test different optimizer types via OptimizationConfig."""
        for optimizer_type in ["adam", "sgd"]:
            result, _ = estimate_local_motion(
                image=sample_image,
                pixel_spacing=pixel_spacing,
                deformation_field_resolution=(sample_image.shape[0], 2, 2),
                patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
                optimization=OptimizationConfig(
                    max_iterations=2, optimizer_type=optimizer_type
                ),
                device=torch.device("cpu"),
            )
            assert result.shape == (2, sample_image.shape[0], 2, 2)

    @pytest.mark.parametrize("progress", [True, False])
    def test_progress_bar(self, sample_image, pixel_spacing, capsys, progress):
        estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 1, 1),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            optimization=OptimizationConfig(max_iterations=2),
            progress=progress,
        )
        assert ("2/2" in capsys.readouterr().err) == progress

    def test_lbfgs_warns_that_early_stopping_is_ignored(
        self, sample_image, pixel_spacing
    ):
        with pytest.warns(UserWarning, match="early_stopping is ignored"):
            estimate_local_motion(
                image=sample_image,
                pixel_spacing=pixel_spacing,
                deformation_field_resolution=(sample_image.shape[0], 1, 1),
                patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
                optimization=OptimizationConfig(
                    optimizer_type="lbfgs", max_iterations=2, early_stopping=True
                ),
            )

    def test_lbfgs_recovers_global_shifts_and_stops(self):
        """Started from zero, LBFGS reaches global shifts of up to ~1.5 px and
        stops once converged, well before max_iterations."""
        true = torch.tensor([[0.0, 0.0], [0.3, -0.4], [-0.6, 0.25], [1.7, -1.2]])
        movie = _textured_movie(
            DeformationField(data=true.T[:, :, None, None].clone()), (256, 256)
        )
        result, trajectory = estimate_local_motion(
            image=movie,
            pixel_spacing=1.0,
            deformation_field_resolution=(4, 1, 1),
            patch_sampling=PatchSamplingConfig(patch_shape=(128, 128)),
            fourier_filter=FourierFilterConfig(b_factor=0, frequency_range=(100, 2.5)),
            optimization=OptimizationConfig(optimizer_type="lbfgs"),
        )
        estimated = result.data[:, :, 0, 0].T  # (t, 2) yx, pixels at 1 A/px
        assert (estimated + (true - true.mean(dim=0))).abs().max() < 0.1
        assert len(trajectory.checkpoints) < 50  # one per loss evaluation

    def test_lbfgs_optimizer(self, sample_image, pixel_spacing):
        """Test the LBFGS optimizer path (uses a separate closure/batching path)."""
        result, _ = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            optimization=OptimizationConfig(max_iterations=2, optimizer_type="lbfgs"),
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 2, 2)

    def test_different_grid_types(self, sample_image, pixel_spacing):
        """Test different grid types via OptimizationConfig."""
        for grid_type in ["catmull_rom", "bspline"]:
            result, _ = estimate_local_motion(
                image=sample_image,
                pixel_spacing=pixel_spacing,
                deformation_field_resolution=(sample_image.shape[0], 2, 2),
                patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
                optimization=OptimizationConfig(max_iterations=2, grid_type=grid_type),
                device=torch.device("cpu"),
            )
            assert result.shape == (2, sample_image.shape[0], 2, 2)
            assert result.grid_type == grid_type

    def test_different_loss_types(self, sample_image, pixel_spacing):
        """Test different loss types via OptimizationConfig."""
        for loss_type in ["mse", "ncc"]:
            result, _ = estimate_local_motion(
                image=sample_image,
                pixel_spacing=pixel_spacing,
                deformation_field_resolution=(sample_image.shape[0], 2, 2),
                patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
                optimization=OptimizationConfig(max_iterations=2, loss_type=loss_type),
                device=torch.device("cpu"),
            )
            assert result.shape == (2, sample_image.shape[0], 2, 2)

    def test_optimizer_kwargs(self, sample_image, pixel_spacing):
        """Test custom optimizer kwargs via OptimizationConfig."""
        result, _ = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            optimization=OptimizationConfig(
                max_iterations=2,
                optimizer_type="adam",
                optimizer_kwargs={"lr": 0.001},
            ),
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 2, 2)

    def test_fourier_filter_config(self, sample_image, pixel_spacing):
        """Test FourierFilterConfig is applied correctly."""
        result, _ = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            fourier_filter=FourierFilterConfig(b_factor=1000, frequency_range=(200, 5)),
            optimization=OptimizationConfig(max_iterations=2),
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 2, 2)

    def test_patch_sampling_overlap(self, sample_image, pixel_spacing):
        """Test that PatchSamplingConfig overlap is applied."""
        result, _ = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32), overlap=0.25),
            optimization=OptimizationConfig(max_iterations=2),
            device=torch.device("cpu"),
        )
        assert isinstance(result, DeformationField)


class TestComputeLossIrfftLinearity:
    """Regression tests for the single-irfft ncc/cc path in ``_compute_loss``."""

    @staticmethod
    def _make_batch(b, t, ph, pw, seed):
        torch.manual_seed(seed)
        shifted = torch.randn(b, t, ph, pw // 2 + 1, dtype=torch.complex64)
        total_sum = shifted.sum(dim=1, keepdim=True)
        reference = (total_sum - shifted) / (t - 1)
        return shifted, reference

    @pytest.mark.parametrize("loss_type", ["ncc", "cc"])
    def test_fast_path_matches_fallback(self, loss_type):
        b, t, ph, pw = 4, 6, 32, 32
        shifted, reference = self._make_batch(b, t, ph, pw, seed=0)

        fast = _compute_loss(shifted, reference, ph, pw, loss_type=loss_type, t=t)
        fallback = _compute_loss(
            shifted, reference, ph, pw, loss_type=loss_type, t=None
        )
        torch.testing.assert_close(fast, fallback, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("loss_type", ["ncc", "cc"])
    def test_single_frame_edge_case(self, loss_type):
        # t == 1: reference_patches == shifted_patches, both code paths must agree.
        b, ph, pw = 4, 32, 32
        torch.manual_seed(1)
        shifted = torch.randn(b, 1, ph, pw // 2 + 1, dtype=torch.complex64)
        reference = shifted

        with_t = _compute_loss(shifted, reference, ph, pw, loss_type=loss_type, t=1)
        without_t = _compute_loss(
            shifted, reference, ph, pw, loss_type=loss_type, t=None
        )
        torch.testing.assert_close(with_t, without_t, atol=1e-5, rtol=1e-5)

    def test_gradients_flow_through_fast_path(self):
        b, t, ph, pw = 4, 6, 32, 32
        shifted, _ = self._make_batch(b, t, ph, pw, seed=2)
        shifted.requires_grad_(True)
        total_sum = shifted.sum(dim=1, keepdim=True)
        reference = (total_sum - shifted) / (t - 1)

        loss = _compute_loss(shifted, reference, ph, pw, loss_type="ncc", t=t)
        loss.backward()

        assert shifted.grad is not None
        assert torch.isfinite(shifted.grad).all()
        assert shifted.grad.abs().sum() > 0


class TestFourierResolutionCropping:
    """Regression tests for cropping patches to the bandpass's resolution cutoff."""

    def test_crop_applied_by_default_still_converges(self, sample_image, pixel_spacing):
        """Default FourierFilterConfig (frequency_range=(300, 10)) at
        pixel_spacing=1.0 triggers cropping (crop spacing 5.0 > 1.0). Optimization
        should still reduce loss on an image with injected motion.
        """
        result, tracker = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            optimization=OptimizationConfig(
                max_iterations=15, loss_type="ncc", optimizer_kwargs={"lr": 0.05}
            ),
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 2, 2)
        losses = [cp.loss for cp in tracker.checkpoints]
        assert losses[-1] < losses[0]

    def test_crop_skipped_when_not_beneficial(self, sample_image, pixel_spacing):
        """A tight frequency_range whose resolution cutoff is finer than the
        native pixel spacing must not trigger cropping (crop_pixel_spacing <
        pixel_spacing), and optimization should still work.
        """
        result, _ = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            fourier_filter=FourierFilterConfig(frequency_range=(300, 1.0)),
            optimization=OptimizationConfig(max_iterations=2),
            device=torch.device("cpu"),
        )
        assert result.shape == (2, sample_image.shape[0], 2, 2)

    @pytest.mark.parametrize("shape", [(32, 32), (33, 30)])
    def test_crop_matches_rescaling_in_real_space(self, shape):
        """Cropping the rfft gives the patches the optimizer cached when it
        Fourier-rescaled them in real space, up to a phase ramp that is the same
        for every frame (the rescale's centring), so the losses are the same."""
        fourier_filter = FourierFilterConfig()  # 10 A cutoff, crops to 5 A/px
        filtered_rfft, spacing, working_shape = make_filtered_rfft(
            shape, 1.0, fourier_filter, working_pixel_spacing=5.0
        )
        images = torch.randn(3, *shape, generator=torch.Generator().manual_seed(0))

        mask, _, _ = prepare_patch_filters(shape, 1.0, fourier_filter)
        rescaled, _ = fourier_rescale_2d(images * mask, target_shape=working_shape)
        _, b_factor_envelope, bandpass = prepare_patch_filters(
            working_shape, spacing[0], fourier_filter
        )
        expected = (
            torch.fft.rfftn(rescaled, dim=(-2, -1)) * bandpass * b_factor_envelope
        )

        assert working_shape == (
            next_fft_size(round(shape[0] / 5)),
            next_fft_size(round(shape[1] / 5)),
        )
        keep = torch.ones(expected.shape[-2:], dtype=torch.bool)
        if working_shape[0] % 2 == 0:
            keep[working_shape[0] // 2, :] = False
        if working_shape[1] % 2 == 0:
            keep[:, -1] = False
        torch.testing.assert_close(
            filtered_rfft(images).abs()[..., keep],
            expected.abs()[..., keep],
            atol=1e-4,
            rtol=1e-4,
        )

    @pytest.mark.parametrize(
        ("size", "working_pixel_spacing", "expected"),
        [
            (1024, 2.5, 441),  # 438 = 2 3 73 -> 3^2 7^2
            (1024, 5.0, 224),  # 219 = 3 73 -> 2^5 7
            (1024, 2.14, 512),  # already fast
            (11, 1.08, 11),  # 10 would be fast, but rounds to 11 -> 12: no crop
        ],
    )
    def test_working_size_is_a_fast_fft_size(
        self, size, working_pixel_spacing, expected
    ):
        """The working size is rounded up to one with no prime factor above 7,
        never past the image size, so the spacing is at most the one asked for."""
        _, spacing, working_shape = make_filtered_rfft(
            (size, size), 1.07, FourierFilterConfig(), working_pixel_spacing
        )
        assert working_shape == (expected, expected)
        assert spacing[0] <= working_pixel_spacing
        assert spacing == pytest.approx((1.07 * size / expected,) * 2)

    def test_cropped_and_uncropped_give_similar_final_field(
        self, sample_image, pixel_spacing
    ):
        """Sanity check that cropping doesn't change *what* is being optimized:
        a run with cropping disabled (tight frequency_range) and a run with
        cropping enabled (default range) should converge to roughly the same
        deformation field on the same synthetic motion.
        """
        torch.manual_seed(0)
        common_kwargs = {
            "image": sample_image,
            "pixel_spacing": pixel_spacing,
            "deformation_field_resolution": (sample_image.shape[0], 2, 2),
            "patch_sampling": PatchSamplingConfig(patch_shape=(32, 32)),
            "optimization": OptimizationConfig(
                max_iterations=25, loss_type="ncc", optimizer_kwargs={"lr": 0.05}
            ),
            "device": torch.device("cpu"),
        }

        torch.manual_seed(0)
        result_cropped, _ = estimate_local_motion(
            fourier_filter=FourierFilterConfig(frequency_range=(300, 10)),
            **common_kwargs,
        )
        torch.manual_seed(0)
        result_uncropped, _ = estimate_local_motion(
            fourier_filter=FourierFilterConfig(frequency_range=(300, 1.0)),
            **common_kwargs,
        )

        # Both should recover a similar overall shift pattern; loose tolerance
        # since the two runs operate at different effective resolutions.
        torch.testing.assert_close(
            result_cropped.data, result_uncropped.data, atol=0.5, rtol=0.5
        )

    def test_non_square_patches_keep_the_x_spacing(self):
        """64 x 40 patches cropped to 2.5 A become 26 x 16 pixels of 2.46 x 2.5 A,
        so the x shifts must be converted with the x spacing. Transposing the
        movie and the patches then transposes the result; converting both axes
        with the y spacing made x shifts of 8 px 0.12 px too small."""
        true = torch.tensor([[0.0, -8.0], [0.0, -3.0], [0.0, 3.0], [0.0, 8.0]])
        movie = _textured_movie(
            DeformationField(data=true.T[:, :, None, None].clone()), (256, 256)
        )
        expected = -(true - true.mean(dim=0))

        def estimate(movie, patch_shape, start):
            result, _ = estimate_local_motion(
                image=movie,
                pixel_spacing=1.0,
                deformation_field_resolution=(4, 1, 1),
                patch_sampling=PatchSamplingConfig(patch_shape=patch_shape),
                initial_deformation_field=DeformationField(
                    data=start.T[:, :, None, None].clone()
                ),
                fourier_filter=FourierFilterConfig(
                    b_factor=0, frequency_range=(100, 5)
                ),
                optimization=OptimizationConfig(optimizer_type="lbfgs"),
            )
            return result.data[:, :, 0, 0].T  # (t, 2) yx, pixels at 1 A/px

        along_x = estimate(movie, (64, 40), expected)
        along_y = estimate(movie.transpose(-2, -1), (40, 64), expected.flip(-1))
        torch.testing.assert_close(along_x, along_y.flip(-1), atol=0.01, rtol=0)


@pytest.fixture
def noisy_linear_motion() -> tuple[DeformationField, torch.Tensor]:
    """Return a field linear in y and x, so known everywhere, and its noisy movie."""
    t, shape = 6, (256, 256)
    ramp = 2 * torch.arange(t) / (t - 1) - 1  # (t,) in [-1, 1]
    true_data = torch.zeros(2, t, 2, 2)
    true_data[0] = 2 * ramp[:, None, None]  # drift in y
    true_data[1, :, 0, :] = -1.5 * ramp[:, None]  # x shift sheared along y
    true_data[1, :, 1, :] = 1.5 * ramp[:, None]
    true_field = DeformationField(data=true_data)
    movie = _textured_movie(true_field, shape)
    generator = torch.Generator().manual_seed(1)
    movie = movie + 1.5 * movie.std() * torch.randn(movie.shape, generator=generator)
    return true_field, movie


def _misfit(
    result: DeformationField,
    true_field: DeformationField,
    y: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """(t, ny, nx, 2) estimated plus true shift: the field undoes the motion."""
    t = result.data.shape[1]
    tt, yy, xx = torch.meshgrid(torch.linspace(0, 1, t), y, x, indexing="ij")
    tyx = torch.stack([tt, yy, xx], dim=-1)
    with torch.no_grad():
        return result(tyx) + true_field(tyx)


@pytest.mark.parametrize(
    ("span", "patch_size", "n_centers", "expected"),
    [
        (3198, 512, 13, 7),  # 512 px patches overlapping by half on a K2 frame
        (2686, 1024, 6, 3),  # 1024 px patches
        (192, 64, 4, 4),  # patches side by side: one control point per patch
        (32, 64, 2, 2),  # never fewer than 2...
        (0, 64, 1, 1),  # ...unless there is a single patch
    ],
)
def test_control_points_a_patch_apart(span, patch_size, n_centers, expected):
    assert _control_points_a_patch_apart(span, patch_size, n_centers) == expected


class TestCrossCorrelationPatchGeometry:
    """The patch estimator's field must follow the motion at the patch centers.

    Not the noise in the shifts measured there, though: neither between the centers
    nor beyond the outermost ones.
    """

    def test_linear_shear_slope_recovered(self):
        t, h, w = 6, 256, 256
        amplitude = 3 * (2 * torch.arange(t) / (t - 1) - 1)  # (t,), A at y = 0, 1
        true_data = torch.zeros(2, t, 2, 2)
        true_data[1, :, 0, :] = -amplitude[:, None]
        true_data[1, :, 1, :] = amplitude[:, None]
        movie = _textured_movie(DeformationField(data=true_data), (h, w))

        result, positions = estimate_motion_cross_correlation_patches(
            image=movie,
            pixel_spacing=1.0,
            patch_sampling=PatchSamplingConfig(patch_shape=(64, 64)),
            reference_strategy="middle_frame",
            refinement=XCRefinementConfig(
                temporal_smoothing=False, outlier_rejection=False
            ),
            device=torch.device("cpu"),
        )

        # x shift against normalized y at the patch centers, for each frame
        y = positions[0, :, 0, 1].float() / (h - 1)
        x = positions[0, 0, :, 2].float() / (w - 1)
        tt, yy, xx = torch.meshgrid(torch.linspace(0, 1, t), y, x, indexing="ij")
        with torch.no_grad():
            x_shift = result(torch.stack([tt, yy, xx], dim=-1))[..., 1].mean(dim=-1)
        y_centered = y - y.mean()
        slopes = (x_shift * y_centered).sum(dim=-1) / y_centered.square().sum()

        # The field undoes the motion relative to the middle (reference) frame.
        # Before the patch-center fit, the slope came out (last - first patch
        # center) = 0.75 times too small here.
        true_slopes = 2 * amplitude
        expected = -(true_slopes - true_slopes[t // 2])
        ratio = (slopes * expected).sum() / expected.square().sum()
        assert abs(ratio.item() - 1) < 0.1

    @staticmethod
    def _fit_noisy_linear_motion(
        true_field: DeformationField,
        movie: torch.Tensor,
        spatial_control_points: tuple[int, int] | None = None,
    ) -> tuple[DeformationField, torch.Tensor, torch.Tensor]:
        """Fit the patch field to the noisy movie.

        Return it with its RMS misfit at the patch centers and its offset: each
        field is defined up to a constant shift per axis, taken out where the
        shifts were measured, at the patch centers.
        """
        h, w = movie.shape[-2:]
        result, positions = estimate_motion_cross_correlation_patches(
            image=movie,
            pixel_spacing=1.0,
            patch_sampling=PatchSamplingConfig(patch_shape=(64, 64)),
            reference_strategy="middle_frame",
            refinement=XCRefinementConfig(
                temporal_smoothing=False,
                outlier_rejection=False,
                spatial_control_points=spatial_control_points,
            ),
            device=torch.device("cpu"),
        )
        centers = _misfit(
            result,
            true_field,
            positions[0, :, 0, 1].float() / (h - 1),
            positions[0, 0, :, 2].float() / (w - 1),
        )
        offset = centers.mean(dim=(0, 1, 2))
        center_error = (centers - offset).square().sum(dim=-1).mean().sqrt()
        return result, center_error, offset

    def test_corners_do_not_extrapolate_patch_noise(self, noisy_linear_motion):
        true_field, movie = noisy_linear_motion
        result, center_error, offset = self._fit_noisy_linear_motion(true_field, movie)

        ends = torch.tensor([0.0, 1.0])
        corners = _misfit(result, true_field, ends, ends)
        corner_error = (corners - offset).square().sum(dim=-1).mean().sqrt()

        # The corners lie half a patch beyond the outermost patch centers. Fitting
        # the control points there through the noisy shifts at the centers put them
        # 8.7 px (RMS) off when the centers were 0.56 px off, 16 times as much.
        assert corner_error < 3 * center_error

    def test_shifts_averaged_between_patch_centers(self, noisy_linear_motion):
        true_field, movie = noisy_linear_motion
        # Control points about a patch apart (the default), then one per patch
        # (asking for more than there are patches)
        errors = [
            self._fit_noisy_linear_motion(true_field, movie, control_points)[1]
            for control_points in (None, movie.shape[-2:])
        ]

        # 4 control points fit the linear motion as well as 6 through the shifts of
        # the 6 overlapping patches, and average out their noise: 0.71 times the
        # error at the centers here, 0.71 to 0.87 over 8 noise seeds
        assert errors[0] < 0.9 * errors[1]


class TestLossWeighting:
    """Every patch must count the same, whatever the batch size."""

    @pytest.fixture
    def patch_state(self, sample_image, pixel_spacing):

        state = _prepare_patch_state(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(24, 24)),
            fourier_filter=FourierFilterConfig(),
            grid_type="catmull_rom",
            initial_deformation_field=None,
            device=torch.device("cpu"),
        )
        with torch.no_grad():
            next(state.new_deformation_field.parameters()).normal_(std=0.5)
        return state

    @pytest.mark.parametrize("loss_type", ["mse", "ncc"])
    def test_loss_and_gradient_independent_of_batch_size(
        self, patch_state, sample_image, loss_type
    ):

        state = patch_state
        n_patches = state.cached_fft.shape[0]
        assert n_patches % 3 != 0  # a short last batch is what used to go wrong
        parameter = next(state.new_deformation_field.parameters())

        def process_batch(fft, centers, base_shifts):
            return _process_patch_batch(
                fft_batch=fft,
                patch_batch_centers=centers,
                base_shifts_batch=base_shifts,
                new_deformation_field=state.new_deformation_field,
                pixel_spacing=state.pixel_spacing,
                ph=state.ph,
                pw=state.pw,
                loss_type=loss_type,
                t=sample_image.shape[0],
            )

        results = []
        for batch_size in (None, 3, 5):
            parameter.grad = None
            loss = _accumulate_loss_and_gradients(
                process_batch_fn=process_batch,
                cached_fft=state.cached_fft,
                centers_norm=state.centers_norm,
                base_shifts_cache=state.base_shifts_cache,
                patch_batch_size=batch_size,
            )
            results.append((loss, parameter.grad.clone()))
        for loss, gradient in results[1:]:
            torch.testing.assert_close(loss, results[0][0])
            torch.testing.assert_close(gradient, results[0][1])

    def test_estimate_local_motion_independent_of_batch_size(
        self, sample_image, pixel_spacing
    ):
        results = []
        for batch_size in (None, 3):
            result, _ = estimate_local_motion(
                image=sample_image,
                pixel_spacing=pixel_spacing,
                deformation_field_resolution=(sample_image.shape[0], 2, 2),
                patch_sampling=PatchSamplingConfig(patch_shape=(24, 24)),
                optimization=OptimizationConfig(
                    max_iterations=5,
                    loss_type="ncc",
                    optimizer_kwargs={"lr": 0.05},
                    patch_batch_size=batch_size,
                ),
                device=torch.device("cpu"),
            )
            results.append(result.data)
        torch.testing.assert_close(results[1], results[0], atol=1e-5, rtol=1e-4)


class TestOptimizerOutputs:
    """The trajectory and the result describe the field that is returned."""

    @pytest.fixture
    def initial_field(self, sample_image, pixel_spacing):
        return estimate_global_motion(
            image=sample_image, pixel_spacing=pixel_spacing, device=torch.device("cpu")
        )

    def test_trajectory_records_the_returned_field(
        self, sample_image, pixel_spacing, initial_field
    ):
        result, trajectory = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            initial_deformation_field=initial_field,
            optimization=OptimizationConfig(
                max_iterations=4, loss_type="ncc", optimizer_kwargs={"lr": 0.05}
            ),
            device=torch.device("cpu"),
        )
        checkpoints = trajectory.checkpoints
        assert len(checkpoints) == 4
        # The last checkpoint is the field after the last step but one; each
        # checkpoint includes the starting field, and none shares storage with
        # the live parameters
        assert not torch.equal(
            checkpoints[0].deformation_field, checkpoints[-1].deformation_field
        )
        with torch.no_grad():
            start = initial_field.resample((sample_image.shape[0], 2, 2)).data
        start = start - start.mean(dim=(1, 2, 3), keepdim=True)
        assert start.abs().max() > 1  # the starting field is far from zero
        # One Adam step of lr 0.05 per control point, plus the mean removal
        step = checkpoints[0].deformation_field - start
        assert step.abs().max() < 0.1
        assert (result.data - checkpoints[-1].deformation_field).abs().max() < 0.1

    def test_result_has_no_autograd_history(
        self, sample_image, pixel_spacing, initial_field
    ):
        result, _ = estimate_local_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            deformation_field_resolution=(sample_image.shape[0], 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32)),
            initial_deformation_field=initial_field,
            optimization=OptimizationConfig(max_iterations=2),
            device=torch.device("cpu"),
        )
        assert result.data.grad_fn is None
        result.data.numpy()

    def test_lbfgs_patch_subsample_is_deterministic(self, sample_image, pixel_spacing):
        results = []
        for _ in range(2):
            result, trajectory = estimate_local_motion(
                image=sample_image,
                pixel_spacing=pixel_spacing,
                deformation_field_resolution=(sample_image.shape[0], 2, 2),
                patch_sampling=PatchSamplingConfig(patch_shape=(24, 24)),
                optimization=OptimizationConfig(
                    max_iterations=3,
                    optimizer_type="lbfgs",
                    loss_type="ncc",
                    optimizer_kwargs={"lbfgs_patch_subsample": 3},
                ),
                device=torch.device("cpu"),
            )
            results.append(result.data)
            losses = torch.tensor([c.loss for c in trajectory.checkpoints])
            assert torch.isfinite(losses).all()
        torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)


@pytest.mark.parametrize("shape", [(64, 64), (63, 50)])
def test_phase_shift_matches_fourier_shift(shape):

    torch.manual_seed(0)
    images = torch.randn(3, 4, *shape)
    dft = torch.fft.rfftn(images, dim=(-2, -1))
    shifts = 5 * torch.randn(3, 4, 2)
    expected = fourier_shift_dft_2d(
        dft=dft, image_shape=shape, shifts=shifts, rfft=True, fftshifted=False
    )
    actual = _phase_shift_rfft_2d(dft, shifts, shape)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("vertex", [(0.3, -0.4), (-0.45, 0.2), (12.2, -7.35)])
@pytest.mark.parametrize(
    "peak",
    [
        lambda d2: -d2,  # not positive: a parabola through the values
        lambda d2: torch.exp(-d2 / (2 * 1.5**2)),  # a parabola through their logs
    ],
    ids=["parabola", "gaussian"],
)
def test_find_peaks_recovers_vertex(vertex, peak):

    h, w = 32, 24
    y = torch.arange(h, dtype=torch.float64)[:, None]
    x = torch.arange(w, dtype=torch.float64)[None, :]
    # periodic distance to the vertex: a peak at -0.4 sits at index 0 / w - 1
    dy = (y - vertex[0] + h / 2) % h - h / 2
    dx = (x - vertex[1] + w / 2) % w - w / 2
    cross_corr = peak(dy**2 + dx**2)
    peak_y, peak_x = _find_peaks(cross_corr[None])
    shift_y = torch.where(peak_y <= h // 2, peak_y, peak_y - h)
    shift_x = torch.where(peak_x <= w // 2, peak_x, peak_x - w)
    assert float(shift_y) == pytest.approx(vertex[0], abs=1e-6)
    assert float(shift_x) == pytest.approx(vertex[1], abs=1e-6)


def test_run_lbfgs_converges_on_tiny_gradients():
    """With gradients as small as on low-dose movies (~1e-6), unscaled torch LBFGS
    takes a negligible first step and stops; _run_lbfgs scales the loss by the
    first gradient and converges, then stops on its tolerances."""
    target = torch.tensor([0.3, -0.4, 1.7, -1.2])
    x = torch.zeros(4, requires_grad=True)
    optimizer = _setup_optimizer("lbfgs", [x])  # the defaults used for motion

    def loss_and_backward() -> torch.Tensor:
        loss = 1e-6 * ((x - target) ** 2).sum()
        loss.backward()
        return loss.detach()

    losses: list[float] = []
    _run_lbfgs(optimizer, loss_and_backward, lambda _, loss: losses.append(loss))
    assert float((x.detach() - target).abs().max()) < 1e-3
    assert losses[0] == pytest.approx(1e-6 * float((target**2).sum()))  # unscaled
    assert len(losses) < 20


class TestLossMask:
    """Tests for the optional per-pixel loss mask of the patch optimizer."""

    @staticmethod
    def _random_rfft(b=3, t=4, ph=16, pw=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(b, t, ph, pw, generator=g)
        return torch.fft.rfftn(x, dim=(-2, -1))

    @pytest.mark.parametrize("loss_type", ["ncc", "cc"])
    def test_all_ones_weights_match_unweighted(self, loss_type):
        """A loss mask of ones gives the unweighted NCC / CC."""
        ph = pw = 16
        shifted = self._random_rfft(ph=ph, pw=pw)
        t = shifted.shape[1]
        reference = (shifted.sum(1, keepdim=True) - shifted) / (t - 1)
        plain = _compute_loss(shifted, reference, ph, pw, loss_type=loss_type, t=t)
        ones = torch.ones(shifted.shape[0], ph, pw)
        weighted = _compute_loss(
            shifted, reference, ph, pw, loss_type=loss_type, t=t, loss_weights=ones
        )
        torch.testing.assert_close(weighted, plain, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("loss_type", ["ncc", "cc", "mse"])
    def test_zero_weight_pixels_are_ignored(self, loss_type):
        """Changing pixels where the weight is 0 does not change the loss."""
        b, t, ph, pw = 2, 4, 16, 16
        g = torch.Generator().manual_seed(1)
        x = torch.randn(b, t, ph, pw, generator=g)
        w = torch.ones(b, ph, pw)
        w[:, :, 10:] = 0.0
        x2 = x.clone()
        x2[..., 10:] += 5.0 * torch.randn(b, t, ph, pw - 10, generator=g)
        losses = []
        for data in (x, x2):
            f = torch.fft.rfftn(data, dim=(-2, -1))
            ref = (f.sum(1, keepdim=True) - f) / (t - 1)
            losses.append(
                _compute_loss(f, ref, ph, pw, loss_type=loss_type, t=t, loss_weights=w)
            )
        torch.testing.assert_close(losses[0], losses[1], rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("loss_type", ["ncc", "cc", "mse"])
    def test_patch_counts_by_its_mean_weight(self, loss_type):
        """Uniform weights f scale a patch's loss by f, as its unmasked area would."""
        ph = pw = 16
        shifted = self._random_rfft(ph=ph, pw=pw)
        t = shifted.shape[1]
        reference = (shifted.sum(1, keepdim=True) - shifted) / (t - 1)
        ones = torch.ones(shifted.shape[0], ph, pw)
        losses = [
            _compute_loss(
                shifted, reference, ph, pw, loss_type=loss_type, t=t, loss_weights=w
            )
            for w in (ones, 0.5 * ones)
        ]
        torch.testing.assert_close(losses[1], 0.5 * losses[0], rtol=1e-5, atol=1e-6)

    def test_loss_weights_follow_the_mask(self):
        """Each patch's mean loss weight is its mean mask value, in patch order."""
        from torch_motion_correction.estimate_motion_optimizer import (
            _prepare_patch_state,
        )

        t, h, w = 3, 128, 128
        image = torch.randn(t, h, w)
        mask = torch.zeros(h, w)
        mask[:, : w // 2] = 1.0  # left half counts
        state = _prepare_patch_state(
            image=image,
            pixel_spacing=1.0,
            deformation_field_resolution=(t, 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32), overlap=0.5),
            fourier_filter=FourierFilterConfig(b_factor=0, frequency_range=(40, 4)),
            grid_type="catmull_rom",
            initial_deformation_field=None,
            device=torch.device("cpu"),
            loss_mask=mask,
        )
        x_centre = state.centers_norm[0, :, 2] * (w - 1)
        expected = ((w // 2 - (x_centre.round() - 16)).clamp(0, 32) / 32).float()
        patch_weights = state.loss_weights.mean(dim=(-2, -1))
        torch.testing.assert_close(patch_weights, expected, atol=0.04, rtol=0)
        assert state.loss_weights.shape[0] == state.cached_fft.shape[0]

    def test_only_all_zero_patches_are_dropped(self):
        """Patches where the mask is all zero are skipped; partial ones are kept."""
        from torch_motion_correction.estimate_motion_optimizer import (
            _prepare_patch_state,
        )

        t, h, w = 3, 128, 128
        image = torch.randn(t, h, w)
        mask = torch.zeros(h, w)
        mask[:, : w // 2 + 8] = 1.0  # some patches have only a sliver inside
        kwargs = {
            "image": image,
            "pixel_spacing": 1.0,
            "deformation_field_resolution": (t, 2, 2),
            "patch_sampling": PatchSamplingConfig(patch_shape=(32, 32), overlap=0.5),
            "fourier_filter": FourierFilterConfig(b_factor=0, frequency_range=(40, 4)),
            "grid_type": "catmull_rom",
            "initial_deformation_field": None,
            "device": torch.device("cpu"),
        }
        everything = _prepare_patch_state(**kwargs)
        masked = _prepare_patch_state(**kwargs, loss_mask=mask)
        assert masked.cached_fft.shape[0] < everything.cached_fft.shape[0]
        patch_weights = masked.loss_weights.mean(dim=(-2, -1))
        assert bool((patch_weights > 0).all())
        assert bool((patch_weights < 0.5).any())  # slivers are kept
        x_centre = everything.centers_norm[0, :, 2] * (w - 1)
        n_overlapping = int(((x_centre.round() - 16) < w // 2 + 8).sum())
        assert masked.cached_fft.shape[0] == n_overlapping
        with pytest.raises(ValueError, match="zero in every patch"):
            _prepare_patch_state(**kwargs, loss_mask=torch.zeros(h, w))
        with pytest.raises(ValueError, match="does not match"):
            _prepare_patch_state(**kwargs, loss_mask=torch.ones(h, w + 1))

    def test_masked_loss_independent_of_batch_size(self):
        """With a mask, each kept patch counts by its weight, whatever the batch."""
        from torch_motion_correction.estimate_motion_optimizer import (
            _accumulate_loss_and_gradients,
            _prepare_patch_state,
            _process_patch_batch,
        )

        torch.manual_seed(0)
        t, h, w = 3, 128, 128
        mask = torch.ones(h, w)
        mask[:, 80:] = 0.0
        state = _prepare_patch_state(
            image=torch.randn(t, h, w),
            pixel_spacing=1.0,
            deformation_field_resolution=(t, 2, 2),
            patch_sampling=PatchSamplingConfig(patch_shape=(32, 32), overlap=0.5),
            fourier_filter=FourierFilterConfig(b_factor=0, frequency_range=(40, 4)),
            grid_type="catmull_rom",
            initial_deformation_field=None,
            device=torch.device("cpu"),
            loss_mask=mask,
        )
        n_patches = state.cached_fft.shape[0]
        # a short last batch, and patches of different weights
        patch_weights = state.loss_weights.mean(dim=(-2, -1))
        assert n_patches % 7 != 0 and bool((patch_weights < 1).any())
        parameter = next(state.new_deformation_field.parameters())
        with torch.no_grad():
            parameter.normal_(std=0.5)

        def process_batch(fft, centers, base_shifts, loss_weights):
            return _process_patch_batch(
                fft_batch=fft,
                patch_batch_centers=centers,
                base_shifts_batch=base_shifts,
                new_deformation_field=state.new_deformation_field,
                pixel_spacing=state.pixel_spacing,
                ph=state.ph,
                pw=state.pw,
                loss_type="ncc",
                t=t,
                loss_weights=loss_weights,
            )

        results = []
        for batch_size in (None, 7):
            parameter.grad = None
            loss = _accumulate_loss_and_gradients(
                process_batch_fn=process_batch,
                cached_fft=state.cached_fft,
                centers_norm=state.centers_norm,
                base_shifts_cache=state.base_shifts_cache,
                patch_batch_size=batch_size,
                loss_weights=state.loss_weights,
            )
            results.append((loss, parameter.grad.clone()))
        torch.testing.assert_close(results[1][0], results[0][0])
        torch.testing.assert_close(results[1][1], results[0][1])

    def test_mask_removes_static_edge_bias(self):
        """A static bright band pins the motion; masking it out recovers the drift."""
        torch.manual_seed(0)
        t, h, w, step = 8, 160, 160, 1  # specimen drifts 1 px per frame along x
        texture = torch.randn(h, w + t * step)
        # smooth the texture so it has power in the alignment band
        k = torch.exp(-(torch.arange(-4, 5).float() ** 2) / 4)
        k = k / k.sum()
        texture = torch.nn.functional.conv2d(
            texture[None, None], (k[:, None] * k[None])[None, None], padding=4
        )[0, 0]
        frames = torch.stack(
            [texture[:, i * step : i * step + w] for i in range(t)]
        ) + 0.3 * torch.randn(t, h, w)
        frames[:, :, 100:106] += 6.0  # static (camera-frame) bright band
        mask = torch.ones(h, w)
        mask[:, 90:116] = 0.0  # the band plus a margin
        kwargs = {
            "image": frames,
            "pixel_spacing": 1.0,
            "deformation_field_resolution": (t, 1, 1),
            "patch_sampling": PatchSamplingConfig(patch_shape=(48, 48), overlap=0.5),
            "fourier_filter": FourierFilterConfig(b_factor=0, frequency_range=(40, 3)),
            "optimization": OptimizationConfig(
                max_iterations=200, loss_type="ncc", optimizer_kwargs={"lr": 0.3}
            ),
            "device": torch.device("cpu"),
        }
        plain, _ = estimate_local_motion(**kwargs)
        masked, _ = estimate_local_motion(**kwargs, loss_mask=mask)

        def drift(field):  # total x displacement between first and last frame
            return float((field.data[1, -1] - field.data[1, 0]).abs().mean())

        truth = (t - 1) * step
        assert abs(drift(masked) - truth) < 0.15 * truth
        assert abs(drift(masked) - truth) < abs(drift(plain) - truth)
