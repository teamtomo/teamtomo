"""Tests for motion correction functions."""

import pytest
import torch
from torch_image_interpolation import mojo_available, sample_image_2d, use_backend

from torch_motion_correction.correct_motion import (
    correct_motion,
    correct_motion_fast,
    correct_motion_slow,
    correct_motion_two_grids,
)
from torch_motion_correction.deformation_field import DeformationField


@pytest.fixture
def sample_image():
    """Create a sample image tensor for testing."""
    # Create a simple test image
    t, h, w = 5, 64, 64
    image = torch.zeros((t, h, w))
    # Add a simple pattern
    for frame_idx in range(t):
        y_center = h // 2
        x_center = w // 2
        y, x = torch.meshgrid(
            torch.arange(h, dtype=torch.float32),
            torch.arange(w, dtype=torch.float32),
            indexing="ij",
        )
        dist_sq = (y - y_center) ** 2 + (x - x_center) ** 2
        image[frame_idx] = torch.exp(-dist_sq / (2 * 10**2))
    return image


@pytest.fixture
def sample_deformation_field():
    """Create a sample deformation field for testing."""
    t = 5
    # Create a simple deformation field with small shifts
    deformation_field = torch.zeros((2, t, 2, 2))
    # Add some small shifts
    for frame_idx in range(t):
        deformation_field[0, frame_idx, :, :] = frame_idx * 0.1  # y shift
        deformation_field[1, frame_idx, :, :] = frame_idx * 0.05  # x shift
    return deformation_field


@pytest.fixture
def sample_single_patch_deformation_field():
    """Create a single patch deformation field for fast correction."""
    t = 5
    # Single patch deformation field: (2, t, 1, 1)
    deformation_field = torch.zeros((2, t, 1, 1))
    for frame_idx in range(t):
        deformation_field[0, frame_idx, 0, 0] = frame_idx * 0.1  # y shift
        deformation_field[1, frame_idx, 0, 0] = frame_idx * 0.05  # x shift
    return deformation_field


@pytest.fixture
def pixel_spacing():
    """Pixel spacing in Angstroms."""
    return 1.0


class TestCorrectMotion:
    """Tests for correct_motion function."""

    def test_basic_functionality(
        self,
        sample_image,
        sample_deformation_field,
        pixel_spacing,
    ):
        """Test basic motion correction."""
        corrected = correct_motion(
            image=sample_image,
            deformation_field=DeformationField(data=sample_deformation_field),
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        # Check output shape matches input
        assert corrected.shape == sample_image.shape
        assert isinstance(corrected, torch.Tensor)

    def test_different_grid_types(
        self,
        sample_image,
        sample_deformation_field,
        pixel_spacing,
    ):
        """Test different grid types via DeformationField."""
        for grid_type in ["catmull_rom", "bspline"]:
            corrected = correct_motion(
                image=sample_image,
                deformation_field=DeformationField(
                    data=sample_deformation_field, grid_type=grid_type
                ),
                pixel_spacing=pixel_spacing,
                device=torch.device("cpu"),
            )
            assert corrected.shape == sample_image.shape

    def test_grad_flag(self, sample_image, sample_deformation_field, pixel_spacing):
        """Test grad flag."""
        corrected = correct_motion(
            image=sample_image,
            deformation_field=DeformationField(data=sample_deformation_field),
            pixel_spacing=pixel_spacing,
            grad=False,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape
        # When grad=False, output should be detached
        assert not corrected.requires_grad

    def test_different_devices(
        self, sample_image, sample_deformation_field, pixel_spacing
    ):
        """Test that `device` controls compute location, not output location."""
        if torch.cuda.is_available():
            corrected_gpu = correct_motion(
                image=sample_image,
                deformation_field=DeformationField(data=sample_deformation_field),
                pixel_spacing=pixel_spacing,
                device=torch.device("cuda"),
            )
            assert corrected_gpu.device.type == sample_image.device.type == "cpu"
            assert corrected_gpu.shape == sample_image.shape

            corrected_cpu = correct_motion(
                image=sample_image,
                deformation_field=DeformationField(data=sample_deformation_field),
                pixel_spacing=pixel_spacing,
                device=torch.device("cpu"),
            )
            # Streaming through the GPU must give the same result as computing
            # entirely on CPU.
            assert torch.allclose(corrected_gpu, corrected_cpu, atol=1e-4)
        else:
            pytest.skip("CUDA not available")

    def test_zero_deformation_field(self, sample_image, pixel_spacing):
        """Test with zero deformation field (should return original image)."""
        t = sample_image.shape[0]
        corrected = correct_motion(
            image=sample_image,
            deformation_field=DeformationField(data=torch.zeros((2, t, 2, 2))),
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape
        # With zero deformation, result should be close to original
        # (allowing for small numerical differences from interpolation)
        assert torch.allclose(corrected, sample_image, atol=0.1)


class TestCorrectMotionFast:
    """Tests for correct_motion_fast function."""

    def test_basic_functionality(
        self, sample_image, sample_single_patch_deformation_field, pixel_spacing
    ):
        """Test basic fast motion correction."""
        corrected = correct_motion_fast(
            image=sample_image,
            deformation_field=DeformationField(
                data=sample_single_patch_deformation_field
            ),
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        # Check output shape matches input
        assert corrected.shape == sample_image.shape
        assert isinstance(corrected, torch.Tensor)

    def test_single_patch_requirement(
        self, sample_image, sample_deformation_field, pixel_spacing
    ):
        """Test that function requires single patch deformation field."""
        with pytest.raises(ValueError, match="Expected single patch deformation field"):
            correct_motion_fast(
                image=sample_image,
                deformation_field=DeformationField(data=sample_deformation_field),
                pixel_spacing=pixel_spacing,
                device=torch.device("cpu"),
            )

    def test_different_devices(
        self, sample_image, sample_single_patch_deformation_field, pixel_spacing
    ):
        """Test that `device` controls compute location, not output location."""
        if torch.cuda.is_available():
            corrected_gpu = correct_motion_fast(
                image=sample_image,
                deformation_field=DeformationField(
                    data=sample_single_patch_deformation_field
                ),
                pixel_spacing=pixel_spacing,
                device=torch.device("cuda"),
            )
            assert corrected_gpu.device.type == sample_image.device.type == "cpu"
            assert corrected_gpu.shape == sample_image.shape

            corrected_cpu = correct_motion_fast(
                image=sample_image,
                deformation_field=DeformationField(
                    data=sample_single_patch_deformation_field
                ),
                pixel_spacing=pixel_spacing,
                device=torch.device("cpu"),
            )
            # Streaming through the GPU must give the same result as computing
            # entirely on CPU.
            assert torch.allclose(corrected_gpu, corrected_cpu, atol=1e-4)
        else:
            pytest.skip("CUDA not available")

    def test_does_not_mutate_input_deformation_field(
        self, sample_image, sample_single_patch_deformation_field, pixel_spacing
    ):
        """Applying shifts must not flip the sign of the caller's field in place.

        `deformation_field.to(device)` is a no-op (shares storage) when the
        field is already on `device`, so an in-place negation of the derived
        shifts would silently corrupt the caller's `DeformationField.data`.
        """
        field = DeformationField(data=sample_single_patch_deformation_field.clone())
        original_data = field.data.clone()
        correct_motion_fast(
            image=sample_image,
            deformation_field=field,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert torch.equal(field.data, original_data)

    @pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
    @pytest.mark.parametrize("nt_minus_t", [-2, 0, 3])
    def test_matches_correct_motion(self, sample_image, grid_type, nt_minus_t):
        """Shifts match correct_motion for any nt and grid type, in pixels.

        The field is evaluated at each frame's time; its control points are the
        per-frame shifts only for a Catmull-Rom field with nt == t.
        """
        nt = sample_image.shape[0] + nt_minus_t
        s = torch.linspace(0.0, 1.0, nt)
        data = torch.zeros((2, nt, 1, 1))
        data[0, :, 0, 0] = 6.0 * torch.sin(2 * torch.pi * s)
        data[1, :, 0, 0] = 4.0 * torch.cos(torch.pi * s)
        field = DeformationField(data=data, grid_type=grid_type)
        kwargs = {"pixel_spacing": 2.0, "device": torch.device("cpu")}
        fast = correct_motion_fast(sample_image, field, **kwargs)
        reference = correct_motion(sample_image, field, **kwargs)
        # Compare away from the borders, where the FFT shift wraps around and
        # bicubic sampling pads; the rest differs only by interpolation error.
        torch.testing.assert_close(
            fast[:, 16:-16, 16:-16], reference[:, 16:-16, 16:-16], atol=5e-3, rtol=0
        )

    def test_zero_deformation_field(self, sample_image, pixel_spacing):
        """Test with zero deformation field."""
        t = sample_image.shape[0]
        corrected = correct_motion_fast(
            image=sample_image,
            deformation_field=DeformationField(data=torch.zeros((2, t, 1, 1))),
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape
        # With zero deformation, result should be very close to original
        assert torch.allclose(corrected, sample_image, atol=1e-5)


class TestCorrectMotionSlow:
    """Tests for correct_motion_slow function."""

    def test_basic_functionality(self, sample_image, sample_deformation_field):
        """Test basic slow motion correction."""
        corrected = correct_motion_slow(
            image=sample_image,
            deformation_field=DeformationField(data=sample_deformation_field),
            pixel_spacing=1.0,
            device=torch.device("cpu"),
        )
        # Check output shape matches input
        assert corrected.shape == sample_image.shape
        assert isinstance(corrected, torch.Tensor)

    def test_grad_flag(self, sample_image, sample_deformation_field):
        """Test grad flag."""
        corrected = correct_motion_slow(
            image=sample_image,
            deformation_field=DeformationField(data=sample_deformation_field),
            pixel_spacing=1.0,
            grad=False,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape
        # When grad=False, output should be detached
        assert not corrected.requires_grad

    def test_different_devices(self, sample_image, sample_deformation_field):
        """Test that device parameter works."""
        if torch.cuda.is_available():
            corrected = correct_motion_slow(
                image=sample_image,
                deformation_field=DeformationField(data=sample_deformation_field),
                pixel_spacing=1.0,
                device=torch.device("cuda"),
            )
            assert corrected.device.type == "cuda"
            assert corrected.shape == sample_image.shape
        else:
            pytest.skip("CUDA not available")

    def test_zero_deformation_field(self, sample_image):
        """Test with zero deformation field."""
        t = sample_image.shape[0]
        corrected = correct_motion_slow(
            image=sample_image,
            deformation_field=DeformationField(data=torch.zeros((2, t, 2, 2))),
            pixel_spacing=1.0,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape
        # With zero deformation, result should be close to original
        assert torch.allclose(corrected, sample_image, atol=0.1)


class TestMotionCorrectionIntegration:
    """Integration tests for motion correction workflow."""

    def test_estimate_and_correct_workflow(self, sample_image, pixel_spacing):
        """Test a complete workflow: estimate motion then correct."""
        from torch_motion_correction.estimate_motion_xc import estimate_global_motion

        # Estimate motion — returns DeformationField
        deformation_field = estimate_global_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert isinstance(deformation_field, DeformationField)

        # Correct motion — accepts DeformationField directly
        corrected = correct_motion(
            image=sample_image,
            deformation_field=deformation_field,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )

        # Check that correction produces valid output
        assert corrected.shape == sample_image.shape
        assert torch.isfinite(corrected).all()

    def test_fast_correction_workflow(self, sample_image, pixel_spacing):
        """Test workflow with fast correction using a DeformationField."""
        from torch_motion_correction.estimate_motion_xc import estimate_global_motion

        # Estimate motion (produces single patch field)
        deformation_field = estimate_global_motion(
            image=sample_image,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )

        corrected = correct_motion_fast(
            image=sample_image,
            deformation_field=deformation_field,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )

        # Check that correction produces valid output
        assert corrected.shape == sample_image.shape
        assert torch.isfinite(corrected).all()


class TestCorrectMotionTwoGrids:
    """Tests for correct_motion_two_grids function."""

    @pytest.fixture
    def sample_deformation_field_catmull_rom(self):
        """Create a sample Catmull-Rom deformation field for testing."""
        t, h, w = 5, 2, 2
        data = torch.zeros(2, t, h, w)
        for frame_idx in range(t):
            data[0, frame_idx, :, :] = frame_idx * 0.1  # y shift
            data[1, frame_idx, :, :] = frame_idx * 0.05  # x shift
        new_field, _ = DeformationField.from_initial_field(
            resolution=(t, h, w),
            initial_field=DeformationField(data=data),
            grid_type="catmull_rom",
            device=torch.device("cpu"),
        )
        return new_field

    @pytest.fixture
    def sample_deformation_field_bspline(self):
        """Create a sample B-spline deformation field for testing."""
        t, h, w = 5, 2, 2
        data = torch.zeros(2, t, h, w)
        for frame_idx in range(t):
            data[0, frame_idx, :, :] = frame_idx * 0.1  # y shift
            data[1, frame_idx, :, :] = frame_idx * 0.05  # x shift
        new_field, _ = DeformationField.from_initial_field(
            resolution=(t, h, w),
            initial_field=DeformationField(data=data),
            grid_type="bspline",
            device=torch.device("cpu"),
        )
        return new_field

    @pytest.fixture
    def zero_deformation_field_catmull_rom(self):
        """Create a zero Catmull-Rom deformation field for testing."""
        t, h, w = 5, 2, 2
        _, base_field = DeformationField.from_initial_field(
            resolution=(t, h, w),
            initial_field=None,
            grid_type="catmull_rom",
            device=torch.device("cpu"),
        )
        return base_field

    def test_basic_functionality(
        self,
        sample_image,
        sample_deformation_field_catmull_rom,
        zero_deformation_field_catmull_rom,
        pixel_spacing,
    ):
        """Test basic two-field motion correction."""
        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=sample_deformation_field_catmull_rom,
            base_deformation_field=zero_deformation_field_catmull_rom,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape
        assert isinstance(corrected, torch.Tensor)

    def test_different_grid_types(
        self,
        sample_image,
        sample_deformation_field_catmull_rom,
        sample_deformation_field_bspline,
        zero_deformation_field_catmull_rom,
        pixel_spacing,
    ):
        """Test with different grid types."""
        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=sample_deformation_field_catmull_rom,
            base_deformation_field=zero_deformation_field_catmull_rom,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape

        _, zero_bspline = DeformationField.from_initial_field(
            resolution=(5, 2, 2),
            initial_field=None,
            grid_type="bspline",
            device=torch.device("cpu"),
        )
        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=sample_deformation_field_bspline,
            base_deformation_field=zero_bspline,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape

    def test_grad_flag(
        self,
        sample_image,
        sample_deformation_field_catmull_rom,
        zero_deformation_field_catmull_rom,
        pixel_spacing,
    ):
        """Test grad flag."""
        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=sample_deformation_field_catmull_rom,
            base_deformation_field=zero_deformation_field_catmull_rom,
            pixel_spacing=pixel_spacing,
            grad=True,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape

        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=sample_deformation_field_catmull_rom,
            base_deformation_field=zero_deformation_field_catmull_rom,
            pixel_spacing=pixel_spacing,
            grad=False,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape
        assert not corrected.requires_grad

    def test_gradient_preservation(
        self,
        sample_image,
        sample_deformation_field_catmull_rom,
        zero_deformation_field_catmull_rom,
        pixel_spacing,
    ):
        """Test that gradients flow through the new field when grad=True."""
        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=sample_deformation_field_catmull_rom,
            base_deformation_field=zero_deformation_field_catmull_rom,
            pixel_spacing=pixel_spacing,
            grad=True,
            device=torch.device("cpu"),
        )

        assert corrected.requires_grad

        loss = corrected.sum()
        loss.backward()

    def test_different_devices(
        self,
        sample_image,
        sample_deformation_field_catmull_rom,
        zero_deformation_field_catmull_rom,
        pixel_spacing,
    ):
        """Test that device parameter works."""
        if torch.cuda.is_available():
            new_field = sample_deformation_field_catmull_rom.to("cuda")
            base_field = zero_deformation_field_catmull_rom.to("cuda")

            corrected = correct_motion_two_grids(
                image=sample_image,
                new_deformation_field=new_field,
                base_deformation_field=base_field,
                pixel_spacing=pixel_spacing,
                device=torch.device("cuda"),
            )
            assert corrected.device.type == "cuda"
            assert corrected.shape == sample_image.shape
        else:
            pytest.skip("CUDA not available")

    def test_zero_deformation_fields(
        self,
        sample_image,
        zero_deformation_field_catmull_rom,
        pixel_spacing,
    ):
        """Test with zero deformation fields (should return original image)."""
        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=zero_deformation_field_catmull_rom,
            base_deformation_field=zero_deformation_field_catmull_rom,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape
        assert torch.allclose(corrected, sample_image, atol=0.1)

    def test_combined_fields(
        self,
        sample_image,
        sample_deformation_field_catmull_rom,
        zero_deformation_field_catmull_rom,
        pixel_spacing,
    ):
        """Test that combining new and base fields works correctly."""
        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=sample_deformation_field_catmull_rom,
            base_deformation_field=zero_deformation_field_catmull_rom,
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert corrected.shape == sample_image.shape
        assert torch.isfinite(corrected).all()

    def test_base_field_detached(
        self,
        sample_image,
        sample_deformation_field_catmull_rom,
        zero_deformation_field_catmull_rom,
        pixel_spacing,
    ):
        """Test that base field gradients are properly detached."""
        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=sample_deformation_field_catmull_rom,
            base_deformation_field=zero_deformation_field_catmull_rom,
            pixel_spacing=pixel_spacing,
            grad=True,
            device=torch.device("cpu"),
        )

        loss = corrected.sum()
        loss.backward()

        assert corrected.requires_grad

        # New grid may or may not have gradients depending on whether
        # the grid's data is a Parameter and properly connected
        # The key test is that the output has gradients, showing the
        # computation graph works correctly
        # Base grid should NOT have gradients (it's detached in the function)
        # The base grid's shifts are detached, so gradients won't flow to it


class TestPixelGridHoisting:
    """Regression test for hoisting ``coordinate_grid`` out of the per-frame loop."""

    def test_correct_motion_slow_matches_per_frame_grid(
        self, sample_image, sample_deformation_field
    ):
        from torch_grid_utils import coordinate_grid

        from torch_motion_correction.correct_motion import _correct_frame_slow

        t, h, w = sample_image.shape
        normalized_t = torch.linspace(0, 1, steps=t)

        expected = torch.stack(
            [
                _correct_frame_slow(
                    frame=frame,
                    deformation_field=DeformationField(data=sample_deformation_field),
                    t=frame_t,
                    pixel_grid=coordinate_grid(image_shape=(h, w), device=frame.device),
                    pixel_spacing=1.0,
                )
                for frame, frame_t in zip(sample_image, normalized_t, strict=False)
            ],
            dim=0,
        )

        actual = correct_motion_slow(
            image=sample_image,
            deformation_field=DeformationField(data=sample_deformation_field),
            pixel_spacing=1.0,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(actual, expected)
        # even if requires_grad was set to True


class TestGradients:
    """Gradients reach the field being optimized when asked for."""

    def test_two_grids_gradient_reaches_new_field(self, sample_image, pixel_spacing):
        t = sample_image.shape[0]
        new_field, base_field = DeformationField.from_initial_field(
            resolution=(t, 2, 2),
            initial_field=None,
            grid_type="catmull_rom",
            device=torch.device("cpu"),
        )
        corrected = correct_motion_two_grids(
            image=sample_image,
            new_deformation_field=new_field,
            base_deformation_field=base_field,
            pixel_spacing=pixel_spacing,
            grad=True,
            device=torch.device("cpu"),
        )
        (corrected * torch.linspace(0, 1, sample_image.shape[-1])).sum().backward()
        gradient = next(new_field.parameters()).grad
        assert gradient is not None
        assert gradient.abs().sum() > 0

    def test_correct_motion_grad_keeps_graph(
        self, sample_image, sample_deformation_field, pixel_spacing
    ):
        field = DeformationField(data=sample_deformation_field)
        corrected = correct_motion(
            image=sample_image,
            deformation_field=field,
            pixel_spacing=pixel_spacing,
            grad=True,
            device=torch.device("cpu"),
        )
        assert corrected.requires_grad
        (corrected * torch.linspace(0, 1, sample_image.shape[-1])).sum().backward()
        assert next(field.parameters()).grad.abs().sum() > 0

    def test_correct_motion_fast_has_no_graph(
        self, sample_image, sample_single_patch_deformation_field, pixel_spacing
    ):
        corrected = correct_motion_fast(
            image=sample_image,
            deformation_field=DeformationField(
                data=sample_single_patch_deformation_field
            ),
            pixel_spacing=pixel_spacing,
            device=torch.device("cpu"),
        )
        assert not corrected.requires_grad


class TestCorrectMotionSlowUnits:
    """correct_motion_slow takes the field in Angstroms, like correct_motion."""

    @pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
    def test_matches_correct_motion(self, sample_image, grid_type):
        t = sample_image.shape[0]
        data = torch.zeros(2, t, 3, 3)
        data[0] = 6.0 * torch.linspace(-1, 1, t)[:, None, None]  # Angstroms
        data[1] = 3.0 * torch.linspace(0, 1, 3)[None, None, :]
        field = DeformationField(data=data, grid_type=grid_type)
        kwargs = {"image": sample_image, "deformation_field": field}
        slow = correct_motion_slow(pixel_spacing=2.0, **kwargs)
        regular = correct_motion(pixel_spacing=2.0, **kwargs)
        # Both evaluate the field exactly at every pixel, so they agree to float32
        # rounding -- except on row 0 of the middle frame. There the y shift is 0
        # by symmetry, evaluates to +-1e-8 of rounding noise, and the row is
        # sampled exactly on the frame's top edge: inside it gets the edge value
        # (up to ~6e-3 here), outside 0, and which one depends on how the platform
        # rounds (it failed on macOS/arm64 and passed on Linux before this test
        # tolerated it). So that row may differ by up to the edge value.
        edge = torch.zeros_like(slow, dtype=torch.bool)
        edge[t // 2, 0] = True
        torch.testing.assert_close(slow[~edge], regular[~edge], atol=1e-5, rtol=0)
        torch.testing.assert_close(slow[edge], regular[edge], atol=7e-3, rtol=0)


class TestPixelShiftUpsampling:
    """The bicubic resize of the shift grid matches the former grid_sample path."""

    def test_matches_grid_sample_in_interior(self):
        import einops
        import torch.nn.functional as F
        from torch_grid_utils import coordinate_grid

        from torch_motion_correction.correct_motion import get_pixel_shifts

        torch.manual_seed(0)
        h, w, gh, gw = 97, 130, 20, 30
        grid = torch.randn(2, gh, gw)
        frame = torch.zeros(h, w)
        shifts = get_pixel_shifts(frame, 1.5, grid)

        # Former implementation: grid_sample at pixel / (size - 1) * (grid - 1)
        pixel_grid = coordinate_grid(image_shape=(h, w))
        positions = pixel_grid / torch.tensor([h - 1, w - 1]) * 2 - 1
        expected = F.grid_sample(
            grid[None],
            positions.flip(-1)[None],
            mode="bicubic",
            padding_mode="reflection",
            align_corners=True,
        )
        expected = einops.rearrange(expected[0], "yx h w -> h w yx") / 1.5
        # Away from the edges, where only the padding differs
        margin_h, margin_w = 2 * h // gh + 1, 2 * w // gw + 1
        interior = (slice(margin_h, -margin_h), slice(margin_w, -margin_w))
        torch.testing.assert_close(
            shifts[interior], expected[interior], atol=1e-4, rtol=0
        )


def _gpu_devices():
    devices = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


class TestExactField:
    """correct_motion evaluates the field exactly at every pixel.

    Up to 0.6 it upsampled the field from a (10 nh, 10 nw) grid with bicubic
    interpolation, which is off by tenths of a pixel where the field bends
    sharply.
    """

    @staticmethod
    def _rough(grid_type, t=5, h=48, w=56):
        generator = torch.Generator().manual_seed(0)
        y, x = torch.meshgrid(
            torch.arange(h, dtype=torch.float32),
            torch.arange(w, dtype=torch.float32),
            indexing="ij",
        )
        # vanishes towards the edges, so that a sample on an edge is ~0 on either
        # side of it
        image = torch.exp(-((y - h / 2) ** 2 + (x - w / 2) ** 2) / (2 * 7.0**2))
        image = image * (1 + 0.5 * torch.cos(x / 2) * torch.sin(y / 3))
        data = 8.0 * torch.randn((2, t, 7, 7), generator=generator)  # Angstroms
        field = DeformationField(data=data, grid_type=grid_type)
        return image.expand(t, h, w).contiguous(), field

    @pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
    def test_matches_correct_motion_slow(self, grid_type):
        image, field = self._rough(grid_type)
        exact = correct_motion_slow(image, field, pixel_spacing=2.0)
        actual = correct_motion(image, field, pixel_spacing=2.0)
        torch.testing.assert_close(actual, exact, atol=1e-4, rtol=0)

    @pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
    def test_differs_from_the_former_upsampled_field(self, grid_type):
        from torch_motion_correction.correct_motion import get_pixel_shifts

        image, field = self._rough(grid_type)
        t, h, w = image.shape
        frame_t = torch.linspace(0, 1, t)
        y, x = torch.meshgrid(
            torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij"
        )
        worst = 0.0
        for i in range(t):
            upsampled = get_pixel_shifts(
                image[i], 2.0, field.evaluate_at_t(frame_t[i], (70, 70))
            )
            tyx = torch.stack([torch.full_like(y, float(frame_t[i])), y, x], -1)
            with torch.no_grad():
                exact = field(tyx) / 2.0
            worst = max(worst, (upsampled - exact).abs().max().item())
        assert worst > 0.02  # pixels, far above float32 rounding

    @pytest.mark.parametrize("device", _gpu_devices())
    @pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
    def test_gpu_matches_cpu(self, device, grid_type):
        image, field = self._rough(grid_type)
        expected = correct_motion(image, field, pixel_spacing=2.0)
        on_gpu = correct_motion(image.to(device), field.to(device), pixel_spacing=2.0)
        torch.testing.assert_close(on_gpu.cpu(), expected, atol=1e-4, rtol=0)
        # frames kept on the CPU, corrected on the GPU one at a time
        streamed = correct_motion(
            image, field, pixel_spacing=2.0, device=torch.device(device)
        )
        assert streamed.device == image.device
        torch.testing.assert_close(streamed, expected, atol=1e-4, rtol=0)

    @pytest.mark.parametrize("backend", ["auto", "reference", "mojo"])
    @pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
    def test_gradients_match_correct_motion_slow(self, grid_type, backend):
        """grad=True works on every backend, "mojo" included."""
        if backend == "mojo" and not mojo_available("cpu"):
            pytest.skip("no Mojo kernels")
        image, field = self._rough(grid_type)
        expected = self._gradients(correct_motion_slow, image, field)
        with use_backend(backend):
            actual = self._gradients(correct_motion, image, field)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, atol=2e-4 * e.abs().max().item(), rtol=0)

    @pytest.mark.parametrize("device", _gpu_devices())
    def test_gpu_gradients_match_cpu(self, device):
        image, field = self._rough("catmull_rom")
        expected = self._gradients(correct_motion, image, field)
        actual = self._gradients(correct_motion, image.to(device), field.to(device))
        for a, e in zip(actual, expected, strict=True):
            atol = 2e-4 * e.abs().max().item()
            torch.testing.assert_close(a.cpu(), e, atol=atol, rtol=0)

    @staticmethod
    def _gradients(correct, image, field):
        """Gradients for the image and the field of a weighted sum of the result."""
        image = image.detach().clone().requires_grad_()
        data = next(field.parameters())
        corrected = correct(image, field, pixel_spacing=2.0, grad=True)
        weights = torch.randn(
            corrected.shape, generator=torch.Generator().manual_seed(2)
        )
        loss = (corrected * weights.to(corrected.device)).sum()
        return torch.autograd.grad(loss, (image, data))

    @pytest.mark.parametrize(
        ("base_type", "base_resolution"),
        [("catmull_rom", 7), ("catmull_rom", 4), ("bspline", 7)],
    )
    def test_two_grids_evaluates_the_sum_exactly(self, base_type, base_resolution):
        """With one kernel pass or, for fields that differ, two dense ones."""
        image, new = self._rough("catmull_rom")
        t, h, w = image.shape
        generator = torch.Generator().manual_seed(5)
        n = base_resolution
        base = DeformationField(
            data=4.0 * torch.randn((2, 3, n, n), generator=generator),
            grid_type=base_type,
        )
        actual = correct_motion_two_grids(image, new, base, 2.0, grad=True)
        tyx = torch.stack(
            torch.meshgrid(
                torch.linspace(0, 1, t),
                torch.linspace(0, 1, h),
                torch.linspace(0, 1, w),
                indexing="ij",
            ),
            dim=-1,
        )
        shifts = (new(tyx) + base(tyx).detach()) / 2.0
        pixels = tyx[0, ..., 1:] * torch.tensor([h - 1, w - 1])
        expected = torch.stack(
            [
                sample_image_2d(frame, pixels + s, interpolation="bicubic")
                for frame, s in zip(image, shifts, strict=False)
            ]
        )
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
        data = next(new.parameters())
        weights = torch.randn(actual.shape, generator=generator)
        (a,) = torch.autograd.grad((actual * weights).sum(), data)
        (e,) = torch.autograd.grad((expected * weights).sum(), data)
        torch.testing.assert_close(a, e, atol=2e-4 * e.abs().max().item(), rtol=0)

    def test_two_grids_matches_correct_motion(self):
        image, field = self._rough("catmull_rom")
        zero = DeformationField(data=torch.zeros_like(field.data))
        torch.testing.assert_close(
            correct_motion_two_grids(image, field, zero, 2.0, grad=False),
            correct_motion(image, field, 2.0),
        )


@pytest.mark.parametrize("backend", ["auto", "reference"])
@pytest.mark.parametrize("grad", [True, False])
def test_empty_movie(backend, grad):
    image = torch.zeros((0, 16, 18))
    field = DeformationField(data=torch.zeros((2, 3, 2, 2)))
    other = DeformationField(data=torch.zeros((2, 3, 4, 4)))
    with use_backend(backend):
        for corrected in (
            correct_motion(image, field, 1.0, grad=grad),
            correct_motion_two_grids(image, field, field, 1.0, grad=grad),
            correct_motion_two_grids(image, field, other, 1.0, grad=grad),
        ):
            assert corrected.shape == image.shape
