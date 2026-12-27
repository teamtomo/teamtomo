"""Tests for motion correction functions."""

import einops
import pytest
import torch
import torch.nn.functional as F
from _rough_motion import motion_gradients, rough_movie_and_field
from torch_grid_utils import coordinate_grid
from torch_image_interpolation import mojo_available, sample_image_2d, use_backend

from torch_motion_correction.correct_motion import (
    correct_motion,
    correct_motion_fast,
    correct_motion_slow,
    correct_motion_two_grids,
    get_pixel_shifts,
)
from torch_motion_correction.deformation_field import DeformationField
from torch_motion_correction.estimate_motion_xc import estimate_global_motion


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

    @pytest.mark.parametrize("correct", [correct_motion, correct_motion_fast])
    def test_corrected_frames_line_up(self, correct):
        """A blob drifting by up to 8 px stands still after estimating its motion."""
        t, h, w = 5, 64, 64
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        movie = torch.stack(
            [
                torch.exp(-((y - 28 - 2 * i) ** 2 + (x - 30 - i) ** 2) / (2 * 5.0**2))
                for i in range(t)
            ]
        )

        def spread(frames):
            interior = frames[:, 8:-8, 8:-8]  # away from the wrapped or empty edges
            return (interior - interior.mean(dim=0)).abs().max()

        field = estimate_global_motion(movie, pixel_spacing=1.0)
        corrected = correct(movie, field, pixel_spacing=1.0)
        assert corrected.shape == movie.shape
        assert spread(corrected) < 0.2 * spread(movie)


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


class TestPixelShiftUpsampling:
    """The bicubic resize of the shift grid matches the former grid_sample path."""

    def test_matches_grid_sample_in_interior(self):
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


class TestExactField:
    """correct_motion evaluates the field exactly at every pixel.

    Up to 0.6 it upsampled the field from a (10 nh, 10 nw) grid with bicubic
    interpolation, which is off by tenths of a pixel where the field bends
    sharply.
    """

    @pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
    def test_matches_correct_motion_slow(self, grid_type):
        image, field = rough_movie_and_field(grid_type)
        exact = correct_motion_slow(image, field, pixel_spacing=2.0)
        actual = correct_motion(image, field, pixel_spacing=2.0)
        torch.testing.assert_close(actual, exact, atol=1e-4, rtol=0)

    @pytest.mark.parametrize("backend", ["reference", "mojo"])
    @pytest.mark.parametrize("grid_type", ["catmull_rom", "bspline"])
    def test_gradients_match_correct_motion_slow(self, grid_type, backend):
        """grad=True works on every backend, "mojo" included."""
        if backend == "mojo" and not mojo_available("cpu"):
            pytest.skip("no Mojo kernels")
        image, field = rough_movie_and_field(grid_type)
        expected = motion_gradients(correct_motion_slow, image, field)
        with use_backend(backend):
            actual = motion_gradients(correct_motion, image, field)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, atol=2e-4 * e.abs().max().item(), rtol=0)

    @pytest.mark.parametrize(
        ("new_type", "base_type", "base_resolution"),
        [
            ("catmull_rom", "catmull_rom", 7),
            ("catmull_rom", "catmull_rom", 4),
            ("catmull_rom", "bspline", 7),
            ("bspline", "bspline", 7),
        ],
    )
    def test_two_grids_evaluates_the_sum_exactly(
        self, new_type, base_type, base_resolution
    ):
        """With one kernel pass or, for fields that differ, two dense ones."""
        image, new = rough_movie_and_field(new_type)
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
        image, field = rough_movie_and_field("catmull_rom")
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
