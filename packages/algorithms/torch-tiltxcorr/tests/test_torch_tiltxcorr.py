import torch
import pytest
import numpy as np

from torch_affine_utils.transforms_3d import Ry, Rz
from torch_image_interpolation import insert_into_image_3d
from torch_fourier_slice import project_3d_to_2d
from torch_fourier_shift import fourier_shift_image_2d

from torch_tiltxcorr import tiltxcorr


TILT_AXIS_ANGLE = 85.0


@pytest.fixture(scope="module")
def aligned_tilt_series() -> tuple[torch.Tensor, torch.Tensor]:
    """Images of 100 random points on an untilted xy plane, and the tilt angles."""
    d = 128
    n_points = 100
    # points on the pixels of a grid that spans the volume
    grid = torch.linspace(-d // 2, d // 2, steps=d)
    yx = torch.cartesian_prod(grid, grid)
    rng = np.random.default_rng(seed=42)
    points_yx = yx[rng.choice(len(yx), size=n_points, replace=False)]
    points_zyx = torch.nn.functional.pad(points_yx, (1, 0), value=0)

    volume, _ = insert_into_image_3d(
        values=torch.ones(n_points),
        coordinates=points_zyx + d // 2,
        image=torch.zeros((d, d, d)),
    )
    tilt_angles = torch.linspace(-60, 60, steps=41)
    scope_to_detector = Rz(TILT_AXIS_ANGLE) @ Ry(tilt_angles)
    images = project_3d_to_2d(
        volume=volume, rotation_matrices=scope_to_detector[:, :3, :3]
    )
    return images, tilt_angles


def _shift_randomly(
    tilt_series: torch.Tensor, tilt_angles: torch.Tensor, magnitude: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Images shifted by up to `magnitude` pixels, and the shifts applied.

    The image at 0 degrees, the reference of `tiltxcorr`, is not shifted.
    """
    generator = torch.Generator().manual_seed(42)
    shifts = (
        torch.rand((len(tilt_angles), 2), generator=generator) * 2 - 1
    ) * magnitude
    shifts[tilt_angles == 0] = 0
    return fourier_shift_image_2d(tilt_series, shifts=shifts), shifts


@pytest.mark.parametrize(
    "shift_magnitude, max_error",
    [
        (0.0, 0.05),  # zero shift baseline
        (20.0, 0.25),  # the error must not grow with the size of the shifts
    ],
)
def test_tiltxcorr_shift_estimation(aligned_tilt_series, shift_magnitude, max_error):
    """The shifts recenter the misaligned projection images when applied."""
    images, tilt_angles = aligned_tilt_series
    shifted, applied = _shift_randomly(images, tilt_angles, shift_magnitude)
    estimated = tiltxcorr(shifted, tilt_angles, TILT_AXIS_ANGLE)
    torch.testing.assert_close(estimated, -applied, atol=max_error, rtol=0)


def test_tiltxcorr_accepts_images_in_any_order(aligned_tilt_series):
    """The shifts come back in the order of the images."""
    images, tilt_angles = aligned_tilt_series
    shifted, applied = _shift_randomly(images, tilt_angles, 5.0)
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(0))
    estimated = tiltxcorr(shifted[order], tilt_angles[order], TILT_AXIS_ANGLE)
    torch.testing.assert_close(estimated, -applied[order], atol=0.25, rtol=0)


def test_tiltxcorr_lowpass_removes_a_fixed_pattern(aligned_tilt_series):
    """A pattern fixed to the detector, finer than the low-pass, has no effect.

    Without the low-pass it draws the estimated shifts to zero.
    """
    images, tilt_angles = aligned_tilt_series
    shifted, applied = _shift_randomly(images, tilt_angles, 5.0)
    generator = torch.Generator().manual_seed(0)
    pattern = torch.randn(shifted.shape[-2:], generator=generator)
    fy = torch.fft.fftfreq(pattern.shape[0])[:, None]
    fx = torch.fft.rfftfreq(pattern.shape[1])[None, :]
    fine = (fy**2 + fx**2).sqrt() > 0.3
    pattern = torch.fft.irfft2(torch.fft.rfft2(pattern) * fine, s=pattern.shape)
    noisy = shifted + 3 * shifted.std() * pattern

    # 2 A pixels, 10 A: a cutoff at 0.2 cycles per pixel
    lowpass = {"pixel_spacing_angstroms": 2.0, "lowpass_angstroms": 10.0}
    estimated = tiltxcorr(noisy, tilt_angles, TILT_AXIS_ANGLE, **lowpass)
    torch.testing.assert_close(estimated, -applied, atol=0.5, rtol=0)
    unfiltered = tiltxcorr(noisy, tilt_angles, TILT_AXIS_ANGLE)
    assert (unfiltered + applied).abs().max() > 2


def test_tiltxcorr_preprocess_is_optional(aligned_tilt_series):
    """preprocess=False must run without error and change the result."""
    images, tilt_angles = aligned_tilt_series
    shifted, _ = _shift_randomly(images, tilt_angles, 2.0)
    # a background gradient, which only the preprocessing removes
    shifted = shifted + torch.linspace(0, 10, shifted.shape[-1])
    default = tiltxcorr(shifted, tilt_angles, TILT_AXIS_ANGLE)
    unprocessed = tiltxcorr(shifted, tilt_angles, TILT_AXIS_ANGLE, preprocess=False)

    assert default.shape == unprocessed.shape == (len(tilt_angles), 2)
    # turning preprocessing off must actually change the estimated shifts -
    # confirms the flag is wired through, not silently ignored
    assert (default - unprocessed).abs().max() > 0.5
