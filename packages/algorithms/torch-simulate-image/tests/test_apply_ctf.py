import torch
from torch_ctf import calculate_ctf_2d

from torch_simulate_image import CtfConfig, LppConfig, apply_ctf_to_exit_wave


def _structured_exit_wave(size: int = 64) -> torch.Tensor:
    """Non-uniform exit wave so CTF differences are visible beyond DC."""
    y = torch.linspace(-1, 1, size)
    x = torch.linspace(-1, 1, size)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    phase = 0.3 * (xx**2 + yy**2)
    return torch.exp(1j * phase).to(torch.complex64)


def test_apply_ctf_disabled_returns_input():
    exit_wave = torch.ones(16, 16, dtype=torch.complex64)
    config = CtfConfig(apply=False)
    result = apply_ctf_to_exit_wave(exit_wave, config, pixel_size=1.0)
    assert torch.allclose(result, exit_wave)


def test_apply_ctf_matches_primitive():
    """Every field of the config reaches the complex CTF that multiplies the wave."""
    exit_wave = _structured_exit_wave()
    even_zernikes, odd_zernikes = {"Z60": 50.0}, {"Z33s": 30.0}
    transform_matrix = torch.tensor([[1.02, 0.01], [0.0, 0.97]])
    config = CtfConfig(
        voltage_kv=200.0,
        defocus_um=1.5,
        astigmatism_um=0.3,
        astigmatism_angle_deg=30.0,
        spherical_aberration_mm=2.0,
        amplitude_contrast=0.1,
        phase_shift_deg=20.0,
        beam_tilt_mrad=(1.0, -0.5),
        even_zernike_coeffs=even_zernikes,
        odd_zernike_coeffs=odd_zernikes,
        transform_matrix=transform_matrix,
    )
    ctf = calculate_ctf_2d(
        voltage=200.0,
        defocus=1.5,
        astigmatism=0.3,
        astigmatism_angle=30.0,
        spherical_aberration=2.0,
        amplitude_contrast=0.1,
        phase_shift=20.0,
        beam_tilt_mrad=torch.tensor([1.0, -0.5]),
        even_zernike_coeffs=even_zernikes,
        odd_zernike_coeffs=odd_zernikes,
        transform_matrix=transform_matrix,
        pixel_size=1.3,
        image_shape=(64, 64),
        rfft=False,
        fftshift=False,
        return_complex_ctf=True,
    )
    result = apply_ctf_to_exit_wave(exit_wave, config, pixel_size=1.3)
    expected = torch.fft.ifft2(torch.fft.fft2(exit_wave) * ctf)
    assert torch.allclose(result, expected, atol=1e-5)
    assert not torch.allclose(result, exit_wave, atol=0.1)


def test_apply_ctf_lpp_changes_result_vs_standard():
    exit_wave = _structured_exit_wave()
    standard = apply_ctf_to_exit_wave(
        exit_wave, CtfConfig(defocus_um=0.0, phase_shift_deg=0.0), pixel_size=1.0
    )
    with_lpp = apply_ctf_to_exit_wave(
        exit_wave,
        CtfConfig(
            defocus_um=0.0,
            lpp=LppConfig(apply=True, peak_phase_deg=90.0),
        ),
        pixel_size=1.0,
    )
    assert with_lpp.shape == exit_wave.shape
    assert torch.isfinite(with_lpp.real).all()
    assert not torch.allclose(standard, with_lpp)


def test_apply_ctf_lpp_dual_laser_differs():
    exit_wave = _structured_exit_wave()
    single = apply_ctf_to_exit_wave(
        exit_wave,
        CtfConfig(defocus_um=0.5, lpp=LppConfig(apply=True, dual_laser=False)),
        pixel_size=1.0,
    )
    dual = apply_ctf_to_exit_wave(
        exit_wave,
        CtfConfig(defocus_um=0.5, lpp=LppConfig(apply=True, dual_laser=True)),
        pixel_size=1.0,
    )
    assert not torch.allclose(single, dual)
