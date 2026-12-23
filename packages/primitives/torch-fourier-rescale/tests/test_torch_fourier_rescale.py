import numbers

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from torch_fourier_rescale import (
    fourier_rescale_2d,
    fourier_rescale_3d,
    fourier_rescale_rfft_2d,
    fourier_rescale_rfft_3d,
)
from torch_fourier_rescale.utils import fourier_rescale_dimension


def test_fourier_upscale_2d(circle):
    rescaled, _ = fourier_rescale_2d(image=circle, source_spacing=1, target_spacing=0.5)
    assert tuple(circle.shape) == (28, 28)
    assert tuple(rescaled.shape) == (56, 56)

    # test upscale with uneven image
    rescaled, _ = fourier_rescale_2d(
        image=F.pad(circle, (0, 1, 0, 1)), source_spacing=1, target_spacing=0.5
    )
    assert tuple(rescaled.shape) == (58, 58)


def test_fourier_downscale_2d(circle):
    rescaled, _ = fourier_rescale_2d(image=circle, source_spacing=1, target_spacing=2)
    assert tuple(circle.shape) == (28, 28)
    assert tuple(rescaled.shape) == (14, 14)

    # test downscale with uneven image
    rescaled, _ = fourier_rescale_2d(
        image=F.pad(circle, (0, 1, 0, 1)), source_spacing=1, target_spacing=2
    )
    assert tuple(rescaled.shape) == (14, 14)


def test_fourier_upscale_3d(sphere):
    rescaled, _ = fourier_rescale_3d(image=sphere, source_spacing=1, target_spacing=0.5)
    assert tuple(sphere.shape) == (28, 28, 28)
    assert tuple(rescaled.shape) == (56, 56, 56)

    # test upscale with uneven box
    rescaled, _ = fourier_rescale_3d(
        image=F.pad(sphere, (0, 1, 0, 1, 0, 1)), source_spacing=1, target_spacing=0.5
    )
    assert tuple(rescaled.shape) == (58, 58, 58)


def test_fourier_downscale_3d(sphere):
    rescaled, _ = fourier_rescale_3d(image=sphere, source_spacing=1, target_spacing=2)
    assert tuple(sphere.shape) == (28, 28, 28)
    assert tuple(rescaled.shape) == (14, 14, 14)

    # test downscale with uneven box
    rescaled, _ = fourier_rescale_3d(
        image=F.pad(sphere, (0, 1, 0, 1, 0, 1)), source_spacing=1, target_spacing=2
    )
    assert tuple(rescaled.shape) == (14, 14, 14)


@pytest.mark.parametrize("spacing", [0.5, 2.0])
def test_fourier_rescale_2d_mean(circle, spacing):
    rescaled, _ = fourier_rescale_2d(
        image=circle, source_spacing=1, target_spacing=spacing
    )
    assert rescaled.mean() == pytest.approx(circle.mean())

    rescaled, _ = fourier_rescale_2d(
        image=circle, source_spacing=1, target_spacing=spacing, preserve_mean=False
    )
    assert rescaled.mean() != pytest.approx(circle.mean())


@pytest.mark.parametrize("spacing", [0.5, 2.0])
def test_fourier_rescale_3d_mean(sphere, spacing):
    rescaled, _ = fourier_rescale_3d(
        image=sphere, source_spacing=1, target_spacing=spacing
    )
    assert rescaled.mean() == pytest.approx(sphere.mean())

    rescaled, _ = fourier_rescale_3d(
        image=sphere, source_spacing=1, target_spacing=spacing, preserve_mean=False
    )
    assert rescaled.mean() != pytest.approx(sphere.mean())


# Cover every parity combination of source / target / direction. Pre-fix, the
# 2D fast path collapsed the mean to ~0 when source and target had different
# parity (e.g. even source, odd target — the common case when rescaling a
# 4096^2 image to a non-power-of-two spacing). Regression test ensures the
# fast path keeps the DC component in the correct frequency bin for every
# parity combination.
@pytest.mark.parametrize(
    "source_shape,target_shape",
    [
        # 2D downscale: even -> even (works pre-fix)
        ((16, 16), (8, 8)),
        # 2D downscale: even -> odd (BROKEN pre-fix)
        ((16, 16), (7, 7)),
        # 2D downscale: odd -> even
        ((15, 15), (8, 8)),
        # 2D downscale: odd -> odd
        ((15, 15), (7, 7)),
        # 2D upscale: even -> odd
        ((8, 8), (15, 15)),
        # 2D upscale: odd -> even
        ((7, 7), (16, 16)),
        # Asymmetric source/target (cryo-EM tilt-stack-like aspect ratio)
        ((4096, 4096), (609, 609)),
    ],
)
def test_fourier_rescale_2d_preserves_mean_for_all_parities(source_shape, target_shape):
    torch.manual_seed(0)
    image = torch.full(source_shape, 5.0) + 0.01 * torch.randn(source_shape)
    rescaled, _ = fourier_rescale_2d(
        image=image, target_shape=target_shape, preserve_mean=True
    )
    assert tuple(rescaled.shape) == target_shape
    assert rescaled.mean().item() == pytest.approx(image.mean().item(), abs=1e-3)


@pytest.mark.parametrize(
    "source_shape,target_shape",
    [
        ((16, 16, 16), (7, 7, 7)),
        ((15, 15, 15), (8, 8, 8)),
        ((7, 7, 7), (16, 16, 16)),
    ],
)
def test_fourier_rescale_3d_preserves_mean_for_all_parities(source_shape, target_shape):
    torch.manual_seed(0)
    image = torch.full(source_shape, 5.0) + 0.01 * torch.randn(source_shape)
    rescaled, _ = fourier_rescale_3d(
        image=image, target_shape=target_shape, preserve_mean=True
    )
    assert tuple(rescaled.shape) == target_shape
    assert rescaled.mean().item() == pytest.approx(image.mean().item(), abs=1e-3)


@pytest.mark.parametrize(
    "dtype", [int, float, np.float32, np.float64, torch.float32, torch.float64]
)
def test_pixel_spacing_scalar_dtypes(dtype, circle, sphere):
    # Smoke test - just verify functions don't crash with different scalar dtypes
    if isinstance(dtype, type) and issubclass(dtype, numbers.Number):
        source_spacing = 1
        target_spacing = 2
    elif dtype in [int, float]:
        source_spacing = 1.0
        target_spacing = 0.5
    elif dtype in [np.float32, np.float64]:
        source_spacing = dtype(1.0)
        target_spacing = dtype(0.5)
    else:  # torch dtypes
        source_spacing = torch.tensor(1.0, dtype=dtype).item()
        target_spacing = torch.tensor(0.5, dtype=dtype).item()

    # Test 2D with dtype for both source and target spacing
    rescaled_2d, new_spacing_2d = fourier_rescale_2d(
        image=circle, source_spacing=source_spacing, target_spacing=target_spacing
    )
    assert rescaled_2d is not None
    assert new_spacing_2d is not None

    # Test 3D with dtype for both source and target spacing
    rescaled_3d, new_spacing_3d = fourier_rescale_3d(
        image=sphere, source_spacing=source_spacing, target_spacing=target_spacing
    )
    assert rescaled_3d is not None
    assert new_spacing_3d is not None


def test_fourier_rescale_2d_target_shape(circle):
    # Test upscaling with target_shape
    rescaled, new_spacing = fourier_rescale_2d(image=circle, target_shape=(56, 56))
    assert tuple(circle.shape) == (28, 28)
    assert tuple(rescaled.shape) == (56, 56)
    assert new_spacing == pytest.approx((0.5, 0.5))

    # Test downscaling with target_shape
    rescaled, new_spacing = fourier_rescale_2d(image=circle, target_shape=(14, 14))
    assert tuple(rescaled.shape) == (14, 14)
    assert new_spacing == pytest.approx((2.0, 2.0))

    # Test with non-uniform target shape
    rescaled, new_spacing = fourier_rescale_2d(image=circle, target_shape=(56, 14))
    assert tuple(rescaled.shape) == (56, 14)
    assert new_spacing[0] == pytest.approx(0.5)
    assert new_spacing[1] == pytest.approx(2.0)


@pytest.mark.parametrize("factor", [2, 3])
@pytest.mark.parametrize(
    "source_shape", [(8, 8), (7, 7), (8, 7), (7, 8), (6, 6, 6), (5, 5, 5), (5, 6, 6)]
)
def test_upscaling_by_an_integer_keeps_the_samples(source_shape, factor):
    """Padding interpolates: the image's own samples, Nyquist frequency included,
    are every factor-th one of the upscaled image, and mirroring one axis about
    its centre before upscaling mirrors the result. The image's samples hold
    however the Nyquist frequency is shared out; the samples in between need it
    split evenly between its positive and negative frequency."""
    torch.manual_seed(0)
    image = torch.randn(2, *source_shape, dtype=torch.float64)
    rescale = fourier_rescale_2d if len(source_shape) == 2 else fourier_rescale_3d
    target_shape = tuple(factor * n for n in source_shape)
    rescaled, _ = rescale(image, target_shape=target_shape)
    # the centre [n // 2] stays at the centre
    samples = [
        slice(factor * n // 2 - factor * (n // 2), None, factor) for n in source_shape
    ]
    torch.testing.assert_close(rescaled[(..., *samples)], image)

    for dim in range(-len(source_shape), 0):
        mirrored, _ = rescale(_mirror(image, dim), target_shape=target_shape)
        torch.testing.assert_close(mirrored, _mirror(rescaled, dim))


def _mirror(image: torch.Tensor, dim: int) -> torch.Tensor:
    """Mirror ``image`` along ``dim`` about its centre, index ``n // 2``."""
    shift = 1 - image.shape[dim] % 2
    return torch.roll(torch.flip(image, (dim,)), shift, dim)


def test_fourier_rescale_3d_target_shape(sphere):
    # Test upscaling with target_shape
    rescaled, new_spacing = fourier_rescale_3d(image=sphere, target_shape=(56, 56, 56))
    assert tuple(sphere.shape) == (28, 28, 28)
    assert tuple(rescaled.shape) == (56, 56, 56)
    assert new_spacing == pytest.approx((0.5, 0.5, 0.5))

    # Test downscaling with target_shape
    rescaled, new_spacing = fourier_rescale_3d(image=sphere, target_shape=(14, 14, 14))
    assert tuple(rescaled.shape) == (14, 14, 14)
    assert new_spacing == pytest.approx((2.0, 2.0, 2.0))

    # Test with non-uniform target shape
    rescaled, new_spacing = fourier_rescale_3d(image=sphere, target_shape=(56, 14, 28))
    assert tuple(rescaled.shape) == (56, 14, 28)
    assert new_spacing[0] == pytest.approx(0.5)
    assert new_spacing[1] == pytest.approx(2.0)
    assert new_spacing[2] == pytest.approx(1.0)


def test_target_shape_vs_target_spacing_2d(circle):
    # Verify that using target_shape gives the same result as target_spacing
    rescaled_shape, spacing_from_shape = fourier_rescale_2d(
        image=circle, target_shape=(56, 56)
    )
    rescaled_spacing, spacing_from_spacing = fourier_rescale_2d(
        image=circle, source_spacing=1, target_spacing=0.5
    )

    assert torch.allclose(rescaled_shape, rescaled_spacing)
    assert spacing_from_shape == pytest.approx(spacing_from_spacing)


def test_target_shape_vs_target_spacing_3d(sphere):
    # Verify that using target_shape gives the same result as target_spacing
    rescaled_shape, spacing_from_shape = fourier_rescale_3d(
        image=sphere, source_spacing=1, target_shape=(56, 56, 56)
    )
    rescaled_spacing, spacing_from_spacing = fourier_rescale_3d(
        image=sphere, source_spacing=1, target_spacing=0.5
    )

    assert torch.allclose(rescaled_shape, rescaled_spacing)
    assert spacing_from_shape == pytest.approx(spacing_from_spacing)


def test_providing_target_spacing_and_shape_2d():
    # Test that specifying both target_shape and target_spacing raises an error
    image = torch.randn(28, 28)

    with pytest.raises(
        ValueError, match="Cannot specify both target_spacing and target_shape"
    ):
        fourier_rescale_2d(
            image=image, source_spacing=1, target_spacing=0.5, target_shape=(56, 56)
        )

    # Test that specifying target_spacing without source_spacing raises an error
    with pytest.raises(
        ValueError, match="source_spacing is required when target_spacing is specified"
    ):
        fourier_rescale_2d(image=image, target_spacing=0.5, target_shape=(56, 56))

    # Test that specifying neither raises an error
    with pytest.raises(ValueError, match="Either target_spacing or target_shape"):
        fourier_rescale_2d(image=image, source_spacing=1)

    # Test that a spacing with the wrong number of entries raises an error
    with pytest.raises(ValueError, match="spacing must have 2 entries"):
        fourier_rescale_2d(
            image=image, source_spacing=(1.0, 1.0, 1.0), target_shape=(56, 56)
        )
    with pytest.raises(ValueError, match="spacing must have 2 entries"):
        fourier_rescale_2d(
            image=image, source_spacing=(1.0, 1.0, 1.0), target_spacing=(1.0, 1.0, 1.0)
        )


def test_providing_target_spacing_and_shape_3d():
    # Test that specifying both target_shape and target_spacing raises an error
    image = torch.randn(28, 28, 28)

    with pytest.raises(
        ValueError, match="Cannot specify both target_spacing and target_shape"
    ):
        fourier_rescale_3d(
            image=image, source_spacing=1, target_spacing=0.5, target_shape=(56, 56, 56)
        )

    # Test that specifying target_spacing without source_spacing raises an error
    with pytest.raises(
        ValueError, match="source_spacing is required when target_spacing is specified"
    ):
        fourier_rescale_3d(image=image, target_spacing=0.5, target_shape=(56, 56, 56))

    # Test that specifying neither raises an error
    with pytest.raises(ValueError, match="Either target_spacing or target_shape"):
        fourier_rescale_3d(image=image, source_spacing=1)

    # Test that a spacing with the wrong number of entries raises an error
    with pytest.raises(ValueError, match="spacing must have 3 entries"):
        fourier_rescale_3d(
            image=image, source_spacing=(1.0, 1.0), target_shape=(56, 56, 56)
        )
    with pytest.raises(ValueError, match="spacing must have 3 entries"):
        fourier_rescale_3d(
            image=image, source_spacing=(1.0, 1.0), target_spacing=(1.0, 1.0)
        )


def test_preserve_mean_with_target_shape_2d(circle):
    # Test preserve_mean with target_shape
    rescaled, _ = fourier_rescale_2d(
        image=circle, target_shape=(56, 56), preserve_mean=True
    )
    assert rescaled.mean() == pytest.approx(circle.mean())

    rescaled_no_preserve, _ = fourier_rescale_2d(
        image=circle, target_shape=(56, 56), preserve_mean=False
    )
    assert rescaled_no_preserve.mean() != pytest.approx(circle.mean())


# Tests for fourier_rescale_rfft_2d and fourier_rescale_rfft_3d with even/odd arrays
@pytest.mark.parametrize(
    "source_shape,target_shape",
    [
        # even -> even
        ((16, 16), (8, 8)),
        # even -> odd (the common cryo-EM case)
        ((16, 16), (7, 7)),
        # odd -> even
        ((15, 15), (8, 8)),
        # odd -> odd
        ((15, 15), (7, 7)),
        # even -> odd upscale
        ((8, 8), (15, 15)),
        # odd -> even upscale
        ((7, 7), (16, 16)),
        # one dimension cropped while the other is padded
        ((16, 9), (7, 12)),
        ((9, 16), (12, 7)),
        # only one dimension changes
        ((15, 8), (15, 5)),
        ((8, 15), (11, 15)),
    ],
)
def test_fourier_rescale_rfft_2d_with_even_odd_arrays(source_shape, target_shape):
    """Test fourier_rescale_rfft_2d with pre-computed rfft for even/odd sizes."""
    torch.manual_seed(0)
    image = torch.full(source_shape, 5.0) + 0.01 * torch.randn(source_shape)

    # Compute rfft as done internally in fourier_rescale_2d
    image_shifted = torch.fft.fftshift(image, dim=(-2, -1))
    dft = torch.fft.rfftn(image_shifted, dim=(-2, -1))
    dft_shifted = torch.fft.fftshift(dft, dim=(-2,))

    # Call the rfft function directly
    dft_rescaled = fourier_rescale_rfft_2d(
        dft=dft_shifted,
        image_shape=source_shape,
        target_shape=target_shape,
    )

    # Verify output shape is correct
    # For rfft, the last dimension should be target_shape[-1] // 2 + 1
    expected_rfft_width = target_shape[-1] // 2 + 1
    expected_shape = (target_shape[-2], expected_rfft_width)
    assert dft_rescaled.shape[-2:] == expected_shape

    # The same rfft with DC at index 0, as rfftn returns it, gives the same result
    # with DC at index 0
    unshifted = fourier_rescale_rfft_2d(
        dft=dft,
        image_shape=source_shape,
        target_shape=target_shape,
        fftshift=False,
    )
    torch.testing.assert_close(unshifted, torch.fft.ifftshift(dft_rescaled, dim=(-2,)))

    # It is the rfft of a real image, so a round trip through one keeps it; in
    # double precision, as float32 rounding of the large DC term is near 1e-3
    exact = unshifted.to(torch.complex128)
    real = torch.fft.irfftn(exact, s=target_shape, dim=(-2, -1))
    torch.testing.assert_close(
        exact, torch.fft.rfftn(real, dim=(-2, -1)), rtol=0, atol=1e-6
    )


@pytest.mark.parametrize(
    "source_shape,target_shape",
    [
        # even -> even
        ((16, 16, 16), (8, 8, 8)),
        # even -> odd
        ((16, 16, 16), (7, 7, 7)),
        # odd -> even
        ((15, 15, 15), (8, 8, 8)),
        # odd -> odd
        ((15, 15, 15), (7, 7, 7)),
        # upscale: odd -> even
        ((7, 7, 7), (16, 16, 16)),
        # upscale: even -> odd
        ((8, 8, 8), (15, 15, 15)),
        # cropped and padded dimensions together, one unchanged
        ((16, 9, 8), (7, 12, 8)),
        ((9, 16, 15), (12, 16, 20)),
    ],
)
def test_fourier_rescale_rfft_3d_with_even_odd_arrays(source_shape, target_shape):
    """Test fourier_rescale_rfft_3d with pre-computed rfft for even/odd sizes."""
    torch.manual_seed(0)
    image = torch.full(source_shape, 5.0) + 0.01 * torch.randn(source_shape)

    # Compute rfft as done internally in fourier_rescale_3d
    image_shifted = torch.fft.fftshift(image, dim=(-3, -2, -1))
    dft = torch.fft.rfftn(image_shifted, dim=(-3, -2, -1))
    dft_shifted = torch.fft.fftshift(dft, dim=(-3, -2))

    # Call the rfft function directly
    dft_rescaled = fourier_rescale_rfft_3d(
        dft=dft_shifted,
        image_shape=source_shape,
        target_shape=target_shape,
    )

    # Verify output shape is correct
    # For rfft, the last dimension should be target_shape[-1] // 2 + 1
    expected_rfft_width = target_shape[-1] // 2 + 1
    expected_shape = (target_shape[-3], target_shape[-2], expected_rfft_width)
    assert dft_rescaled.shape[-3:] == expected_shape

    # The same rfft with DC at index 0, as rfftn returns it, gives the same result
    # with DC at index 0
    unshifted = fourier_rescale_rfft_3d(
        dft=dft,
        image_shape=source_shape,
        target_shape=target_shape,
        fftshift=False,
    )
    torch.testing.assert_close(
        unshifted, torch.fft.ifftshift(dft_rescaled, dim=(-3, -2))
    )

    # It is the rfft of a real image, so a round trip through one keeps it; in
    # double precision, as float32 rounding of the large DC term is near 1e-3
    exact = unshifted.to(torch.complex128)
    real = torch.fft.irfftn(exact, s=target_shape, dim=(-3, -2, -1))
    torch.testing.assert_close(
        exact, torch.fft.rfftn(real, dim=(-3, -2, -1)), rtol=0, atol=1e-6
    )


def _integer_frequencies(n: int, size: int, is_rfft: bool, fftshifted: bool):
    """Integer frequency of each DFT index along one dimension of real length n."""
    if is_rfft:
        return torch.arange(size)
    frequencies = torch.fft.fftfreq(n).mul(n).round().long()
    return torch.fft.fftshift(frequencies) if fftshifted else frequencies


@pytest.mark.parametrize("fftshifted", [True, False])
@pytest.mark.parametrize("is_rfft", [False, True])
def test_fourier_rescale_dimension_keeps_each_frequency(is_rfft, fftshifted):
    """Every output index holds the input's value at the same frequency, or zero
    where the input has no such frequency, for all lengths and parities, along a
    middle dimension of a batch. Padding an even length splits its Nyquist value,
    which then becomes two frequencies: half at each in a full dimension, half at
    the positive one in an rfft dimension."""
    for n in range(1, 10):
        for target in range(1, 10):
            size = n // 2 + 1 if is_rfft else n
            dft = torch.randn(2, size, 3, dtype=torch.complex64)
            rescaled = fourier_rescale_dimension(
                dft,
                dim=1,
                source_dim_length=n,
                target_dim_length=target,
                is_rfft=is_rfft,
                fftshifted=fftshifted,
            )
            source = _integer_frequencies(n, size, is_rfft, fftshifted).tolist()
            target_size = target // 2 + 1 if is_rfft else target
            expected = torch.zeros(2, target_size, 3, dtype=torch.complex64)
            for j, f in enumerate(
                _integer_frequencies(target, target_size, is_rfft, fftshifted).tolist()
            ):
                if target > n and n % 2 == 0 and abs(2 * f) == n:
                    # an even length stores Nyquist once: at +n/2 in an rfft
                    nyquist = n // 2 if is_rfft else -(n // 2)
                    expected[:, j] = dft[:, source.index(nyquist)] / 2
                elif f in source:
                    expected[:, j] = dft[:, source.index(f)]
            torch.testing.assert_close(
                rescaled, expected, msg=f"source {n}, target {target}"
            )
