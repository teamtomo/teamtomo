"""Tests for Ewald-sphere CTF outputs and weighting."""

import pytest
import torch

from torch_ctf import calculate_ctfp_and_ctfq_2d, get_ctf_weighting
from torch_ctf.ctf_ewald import _enforce_symmetry, _get_fourier_angle


def test_calculate_ctfp_and_ctfq_2d_discontinuity_angle_22_5():
    """Test CTFP and CTFQ with discontinuity_angle=22.5 degrees."""
    ctfp, ctfq = calculate_ctfp_and_ctfq_2d(
        defocus=1.5,
        astigmatism=0,
        astigmatism_angle=0,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.1,
        phase_shift=0,
        pixel_size=8,
        image_shape=(10, 10),
        rfft=True,
        fftshift=False,
        discontinuity_angle=22.5,
    )

    assert ctfp.shape == (10, 6)
    assert ctfq.shape == (10, 6)
    assert torch.is_complex(ctfp)
    assert torch.is_complex(ctfq)

    # Get angles to verify mixing behavior
    from torch_ctf.ctf_ewald import _get_fourier_angle

    angles = _get_fourier_angle(
        image_shape=(10, 10),
        rfft=True,
        fftshift=False,
    )

    # At angles >= 22.5: ctfp should use ctfp, ctfq should use ctfq
    # At angles < 22.5: ctfp should use ctfq, ctfq should use ctfp
    # The kx=0, ky<0 pixels of the discontinuity_angle=0 reference are set by
    # Friedel symmetry, so they are not plain ctfp/ctfq and are excluded here.
    friedel_redundant = torch.zeros(10, 6, dtype=torch.bool)
    friedel_redundant[6:, 0] = True
    angle_mask = (angles >= 22.5) & ~friedel_redundant
    low_angle_mask = (angles < 22.5) & ~friedel_redundant

    # Get reference ctfp and ctfq without mixing
    ctfp_ref, ctfq_ref = calculate_ctfp_and_ctfq_2d(
        defocus=1.5,
        astigmatism=0,
        astigmatism_angle=0,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.1,
        phase_shift=0,
        pixel_size=8,
        image_shape=(10, 10),
        rfft=True,
        fftshift=False,
        discontinuity_angle=0.0,
    )

    # Verify mixing: at angles >= 22.5, ctfp should match ctfp_ref
    # and at angles < 22.5, ctfp should match ctfq_ref
    ctfp_high_angle = ctfp[angle_mask]
    ctfp_ref_high_angle = ctfp_ref[angle_mask]
    assert torch.allclose(ctfp_high_angle, ctfp_ref_high_angle, atol=1e-6)

    ctfp_low_angle = ctfp[low_angle_mask]
    ctfq_ref_low_angle = ctfq_ref[low_angle_mask]
    assert torch.allclose(ctfp_low_angle, ctfq_ref_low_angle, atol=1e-6)

    # Verify ctfq mixing (opposite of ctfp)
    ctfq_high_angle = ctfq[angle_mask]
    ctfq_ref_high_angle = ctfq_ref[angle_mask]
    assert torch.allclose(ctfq_high_angle, ctfq_ref_high_angle, atol=1e-6)

    ctfq_low_angle = ctfq[low_angle_mask]
    ctfp_ref_low_angle = ctfp_ref[low_angle_mask]
    assert torch.allclose(ctfq_low_angle, ctfp_ref_low_angle, atol=1e-6)


def test_calculate_ctfp_and_ctfq_2d_discontinuity_angle_with_blur():
    """Blurring mixes ctfp and ctfq around the discontinuity, half and half at it."""

    def ctfp_and_ctfq(**kwargs):
        return calculate_ctfp_and_ctfq_2d(
            defocus=1.5,
            astigmatism=0,
            astigmatism_angle=0,
            voltage=300,
            spherical_aberration=2.7,
            amplitude_contrast=0.1,
            phase_shift=0,
            pixel_size=8,
            image_shape=(10, 10),
            rfft=True,
            fftshift=False,
            **kwargs,
        )

    angles = _get_fourier_angle(image_shape=(10, 10), rfft=True, fftshift=False)
    unmixed = ctfp_and_ctfq(discontinuity_angle=0.0)
    sharp = ctfp_and_ctfq(discontinuity_angle=45.0)
    blurred = ctfp_and_ctfq(
        discontinuity_angle=45.0,
        blur_at_discontinuity=True,
        blur_distance_degrees=10.0,
    )

    outside = (angles < 35) | (angles > 55)
    at_discontinuity = (angles - 45).abs() < 0.1  # the diagonal
    assert at_discontinuity.any()
    half_and_half = (unmixed[0] + unmixed[1])[at_discontinuity] / 2
    for blurred_ctf, sharp_ctf in zip(blurred, sharp, strict=True):
        assert torch.allclose(blurred_ctf[outside], sharp_ctf[outside], atol=1e-6)
        assert torch.allclose(blurred_ctf[at_discontinuity], half_and_half, atol=1e-5)
        assert not torch.allclose(sharp_ctf[at_discontinuity], half_and_half, atol=0.1)

    # a blur over no distance is no blur
    zero_blur = ctfp_and_ctfq(
        discontinuity_angle=45.0,
        blur_at_discontinuity=True,
        blur_distance_degrees=0.0,
    )
    for zero_blur_ctf, sharp_ctf in zip(zero_blur, sharp, strict=True):
        assert torch.allclose(zero_blur_ctf, sharp_ctf, atol=1e-6)


def test_get_ctf_weighting():
    """Test CTF weighting factor calculation for Ewald sphere correction."""
    W = get_ctf_weighting(
        defocus_um=1.5,
        voltage_kv=300,
        spherical_aberration_mm=2.7,
        pixel_size=8,
        particle_diameter_angstrom=500.0,
        image_shape=(10, 10),
        rfft=True,
        fftshift=False,
    )

    # Check shape matches rfft output
    assert W.shape == (10, 6)  # (h, w//2+1)

    # W should be real-valued
    assert not torch.is_complex(W)
    assert torch.is_floating_point(W)

    # W should be finite
    assert torch.all(torch.isfinite(W))

    # W should be in reasonable range (typically 0 to 2 based on equation)
    # W = 1 + A(2|sin(χ)| - 1), where A is 0 to 1 and |sin(χ)| is 0 to 1
    # So W ranges from 1 + 0*(2*0 - 1) = 1 to 1 + 1*(2*1 - 1) = 2
    assert torch.all(W >= 0.0)
    assert torch.all(W <= 2.0)

    # Test with different parameters
    W2 = get_ctf_weighting(
        defocus_um=2.0,
        voltage_kv=200,
        spherical_aberration_mm=3.0,
        pixel_size=5,
        particle_diameter_angstrom=1000.0,
        image_shape=(20, 20),
        rfft=True,
        fftshift=False,
    )

    assert W2.shape == (20, 11)  # (h, w//2+1)
    assert torch.all(torch.isfinite(W2))
    assert torch.all(W2 >= 0.0)
    assert torch.all(W2 <= 2.0)

    # Test with fftshift=True
    W3 = get_ctf_weighting(
        defocus_um=1.5,
        voltage_kv=300,
        spherical_aberration_mm=2.7,
        pixel_size=8,
        particle_diameter_angstrom=500.0,
        image_shape=(10, 10),
        rfft=True,
        fftshift=True,
    )

    assert W3.shape == (10, 6)
    assert torch.all(torch.isfinite(W3))


def _assert_column0_hermitian(rfft_tensor: torch.Tensor, h: int) -> None:
    """Check out[(-i) % h, 0] == conj(out[i, 0]) for rows with a distinct mirror."""
    col = rfft_tensor[..., 0]
    for i in range(h):
        j = (-i) % h
        if i == j:  # DC and the even-h Nyquist row are their own mirror
            continue
        torch.testing.assert_close(col[..., j], torch.conj(col[..., i]))


@pytest.mark.parametrize("image_shape", [(20, 20), (21, 20)])
@pytest.mark.parametrize("fftshift", [False, True])
def test_enforce_symmetry_makes_kx0_column_hermitian(image_shape, fftshift):
    """_enforce_symmetry makes the kx=0 column Hermitian for any parity."""
    h, w = image_shape
    generator = torch.Generator().manual_seed(0)
    data = torch.complex(
        torch.randn(2, h, w // 2 + 1, generator=generator),
        torch.randn(2, h, w // 2 + 1, generator=generator),
    )  # leading batch dimension
    if fftshift:
        data = torch.fft.fftshift(data, dim=-2)
    out = _enforce_symmetry(data, image_shape=image_shape, fftshift=fftshift)
    if fftshift:
        out = torch.fft.ifftshift(out, dim=-2)
        data = torch.fft.ifftshift(data, dim=-2)
    _assert_column0_hermitian(out, h)
    # rows with ky > 0 and all other columns are unchanged
    torch.testing.assert_close(out[..., 1:], data[..., 1:])
    torch.testing.assert_close(
        out[..., : (h + 1) // 2, 0], data[..., : (h + 1) // 2, 0]
    )


@pytest.mark.parametrize("image_shape", [(20, 20), (21, 20)])
def test_ctfp_ctfq_kx0_column_hermitian(image_shape):
    """With discontinuity_angle=0, ctfp and ctfq are Hermitian on kx=0."""
    h, _ = image_shape
    ctfp, ctfq = calculate_ctfp_and_ctfq_2d(
        defocus=1.5,
        astigmatism=0.2,
        astigmatism_angle=30,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0,
        pixel_size=2.0,
        image_shape=image_shape,
        rfft=True,
        fftshift=False,
    )
    _assert_column0_hermitian(ctfp, h)
    _assert_column0_hermitian(ctfq, h)


@pytest.mark.parametrize("n", [20, 21])
def test_get_fourier_angle_convention(n):
    """Angle is measured from +ky (rows) towards +kx, as RELION's acos(ky/|k|)."""
    angles = _get_fourier_angle(image_shape=(n, n), rfft=True, fftshift=False)
    assert angles.shape == (n, n // 2 + 1)
    assert angles[1, 0] == pytest.approx(0.0)  # pure +ky
    assert angles[0, 1] == pytest.approx(90.0)  # pure +kx
    assert angles[n - 1, 0] == pytest.approx(180.0)  # pure -ky
    assert angles[1, 1] == pytest.approx(45.0, abs=1e-4)  # +ky, +kx diagonal
    assert angles[n - 1, 1] == pytest.approx(135.0, abs=1e-4)  # -ky, +kx diagonal
    assert angles.min() >= 0.0
    assert angles.max() <= 180.0
