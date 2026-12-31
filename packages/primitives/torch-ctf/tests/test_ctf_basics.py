"""Tests for baseline 1D/2D CTF and phase utilities."""

import pytest
import torch

from torch_ctf import (
    CTF,
    calculate_ctf_1d,
    calculate_ctf_2d,
    calculate_relativistic_electron_wavelength,
    calculate_total_phase_shift,
)

EXPECTED_2D = torch.tensor(
    [
        [
            [
                -0.1000,
                -0.2427,
                -0.6287,
                -0.9862,
                -0.6624,
                0.5461,
                -0.6624,
                -0.9862,
                -0.6287,
                -0.2427,
            ],
            [
                -0.2427,
                -0.3802,
                -0.7344,
                -0.9998,
                -0.5475,
                0.6611,
                -0.5475,
                -0.9998,
                -0.7344,
                -0.3802,
            ],
            [
                -0.6287,
                -0.7344,
                -0.9519,
                -0.9161,
                -0.1449,
                0.9151,
                -0.1449,
                -0.9161,
                -0.9519,
                -0.7344,
            ],
            [
                -0.9862,
                -0.9998,
                -0.9161,
                -0.4211,
                0.5461,
                0.9531,
                0.5461,
                -0.4211,
                -0.9161,
                -0.9998,
            ],
            [
                -0.6624,
                -0.5475,
                -0.1449,
                0.5461,
                0.9998,
                0.2502,
                0.9998,
                0.5461,
                -0.1449,
                -0.5475,
            ],
            [
                0.5461,
                0.6611,
                0.9151,
                0.9531,
                0.2502,
                -0.8651,
                0.2502,
                0.9531,
                0.9151,
                0.6611,
            ],
            [
                -0.6624,
                -0.5475,
                -0.1449,
                0.5461,
                0.9998,
                0.2502,
                0.9998,
                0.5461,
                -0.1449,
                -0.5475,
            ],
            [
                -0.9862,
                -0.9998,
                -0.9161,
                -0.4211,
                0.5461,
                0.9531,
                0.5461,
                -0.4211,
                -0.9161,
                -0.9998,
            ],
            [
                -0.6287,
                -0.7344,
                -0.9519,
                -0.9161,
                -0.1449,
                0.9151,
                -0.1449,
                -0.9161,
                -0.9519,
                -0.7344,
            ],
            [
                -0.2427,
                -0.3802,
                -0.7344,
                -0.9998,
                -0.5475,
                0.6611,
                -0.5475,
                -0.9998,
                -0.7344,
                -0.3802,
            ],
        ],
        [
            [
                -0.1000,
                -0.3351,
                -0.8755,
                -0.7628,
                0.7326,
                0.1474,
                0.7326,
                -0.7628,
                -0.8755,
                -0.3351,
            ],
            [
                -0.3351,
                -0.5508,
                -0.9657,
                -0.5861,
                0.8741,
                -0.0932,
                0.8741,
                -0.5861,
                -0.9657,
                -0.5508,
            ],
            [
                -0.8755,
                -0.9657,
                -0.8953,
                0.0979,
                0.9766,
                -0.7290,
                0.9766,
                0.0979,
                -0.8953,
                -0.9657,
            ],
            [
                -0.7628,
                -0.5861,
                0.0979,
                0.9648,
                0.1474,
                -0.8998,
                0.1474,
                0.9648,
                0.0979,
                -0.5861,
            ],
            [
                0.7326,
                0.8741,
                0.9766,
                0.1474,
                -0.9995,
                0.5378,
                -0.9995,
                0.1474,
                0.9766,
                0.8741,
            ],
            [
                0.1474,
                -0.0932,
                -0.7290,
                -0.8998,
                0.5378,
                0.3948,
                0.5378,
                -0.8998,
                -0.7290,
                -0.0932,
            ],
            [
                0.7326,
                0.8741,
                0.9766,
                0.1474,
                -0.9995,
                0.5378,
                -0.9995,
                0.1474,
                0.9766,
                0.8741,
            ],
            [
                -0.7628,
                -0.5861,
                0.0979,
                0.9648,
                0.1474,
                -0.8998,
                0.1474,
                0.9648,
                0.0979,
                -0.5861,
            ],
            [
                -0.8755,
                -0.9657,
                -0.8953,
                0.0979,
                0.9766,
                -0.7290,
                0.9766,
                0.0979,
                -0.8953,
                -0.9657,
            ],
            [
                -0.3351,
                -0.5508,
                -0.9657,
                -0.5861,
                0.8741,
                -0.0932,
                0.8741,
                -0.5861,
                -0.9657,
                -0.5508,
            ],
        ],
    ]
)


def test_1d_ctf_single():
    """Test 1D CTF calculation with single values."""
    result = calculate_ctf_1d(
        defocus=1.5,
        pixel_size=8,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.1,
        phase_shift=0,
        n_samples=10,
        oversampling_factor=3,
    )
    expected = torch.tensor(
        [
            -0.1033,
            -0.1476,
            -0.2784,
            -0.4835,
            -0.7271,
            -0.9327,
            -0.9794,
            -0.7389,
            -0.1736,
            0.5358,
        ]
    )
    assert torch.allclose(result, expected, atol=1e-4)


def test_1d_ctf_batch():
    """Test 1D CTF calculation with batched inputs."""
    result = calculate_ctf_1d(
        defocus=[[[1.5, 2.5]]],
        pixel_size=[[[8, 8]]],
        voltage=[[[300, 300]]],
        spherical_aberration=[[[2.7, 2.7]]],
        amplitude_contrast=[[[0.1, 0.1]]],
        phase_shift=[[[0, 0]]],
        n_samples=10,
        oversampling_factor=1,
    )
    expected = torch.tensor(
        [
            [
                -0.1000,
                -0.1444,
                -0.2755,
                -0.4819,
                -0.7283,
                -0.9385,
                -0.9903,
                -0.7519,
                -0.1801,
                0.5461,
            ],
            [
                -0.1000,
                -0.1738,
                -0.3880,
                -0.6970,
                -0.9617,
                -0.9237,
                -0.3503,
                0.5734,
                0.9877,
                0.1474,
            ],
        ]
    )
    assert result.shape == (1, 1, 2, 10)
    assert torch.allclose(result, expected, atol=1e-4)


def test_calculate_relativistic_electron_wavelength():
    """Check function matches expected value from literature.

    De Graef, Marc (2003-03-27).
    Introduction to Conventional Transmission Electron Microscopy.
    Cambridge University Press. doi:10.1017/cbo9780511615092
    """
    result = calculate_relativistic_electron_wavelength(300e3)
    expected = 1.969e-12
    assert abs(result - expected) < 1e-15


def test_calculate_relativistic_electron_wavelength_tensor():
    """Test relativistic electron wavelength with tensor input."""
    voltages = torch.tensor([100e3, 200e3, 300e3])
    result = calculate_relativistic_electron_wavelength(voltages)
    assert result.shape == (3,)
    assert torch.all(result > 0)
    # Higher voltage should give shorter wavelength
    assert result[0] > result[1] > result[2]


def test_2d_ctf_batch():
    """Test 2D CTF calculation with batched inputs."""
    result = calculate_ctf_2d(
        defocus=[[[1.5, 2.5]]],
        astigmatism=[[[0, 0]]],
        astigmatism_angle=[[[0, 0]]],
        pixel_size=[[[8, 8]]],
        voltage=[[[300, 300]]],
        spherical_aberration=[[[2.7, 2.7]]],
        amplitude_contrast=[[[0.1, 0.1]]],
        phase_shift=[[[0, 0]]],
        image_shape=(10, 10),
        rfft=False,
        fftshift=False,
    )
    expected = EXPECTED_2D
    assert result.shape == (1, 1, 2, 10, 10)
    assert torch.allclose(result[0, 0], expected, atol=1e-4)


def test_2d_ctf_astigmatism():
    """Test 2D CTF with astigmatism at different angles."""
    result = calculate_ctf_2d(
        defocus=[2.0, 2.0, 2.5, 2.0],
        astigmatism=[0.5, 1.0, 0.5, 0.5],
        astigmatism_angle=[0, 30, 45, 90],
        pixel_size=8,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.1,
        phase_shift=0,
        image_shape=(10, 10),
        rfft=False,
        fftshift=False,
    )
    assert result.shape == (4, 10, 10)

    # First case:
    # Along the X axis the powerspectrum should be like the 2.5 um defocus one
    assert torch.allclose(result[0, 0, :], EXPECTED_2D[1][0, :], atol=1e-4)
    # Along the Y axis the powerspectrum should be like the 1.5 um defocus one
    assert torch.allclose(result[0, :, 0], EXPECTED_2D[0][:, 0], atol=1e-4)

    # Second case:
    # At 30 degrees, X and Y should get half of the astigmatism (cos(60)=0.5),
    # so we still get the same powerspectrum along the axes as in the first case,
    # since the astigmatism is double.
    assert torch.allclose(result[1, 0, :], EXPECTED_2D[1][0, :], atol=1e-4)
    assert torch.allclose(result[1, :, 0], EXPECTED_2D[0][:, 0], atol=1e-4)

    # Third case:
    # At 45 degrees, the powerspectrum should be the same in X and Y and exactly
    # the average defocus (2.5)
    assert torch.allclose(result[2, 0, :], EXPECTED_2D[1][0, :], atol=1e-4)
    assert torch.allclose(result[2, :, 0], EXPECTED_2D[1][:, 0], atol=1e-4)

    # Fourth case:
    # At 90 degrees, we should get 2.5 um defocus in the Y axis
    # and 1.5 um defocus in the X axis.
    assert torch.allclose(result[3, 0, :], EXPECTED_2D[0][0, :], atol=1e-4)
    assert torch.allclose(result[3, :, 0], EXPECTED_2D[1][:, 0], atol=1e-4)


def test_2d_ctf_fftshift():
    """Test 2D CTF with fftshift=True."""
    result = calculate_ctf_2d(
        defocus=1.5,
        astigmatism=0,
        astigmatism_angle=0,
        pixel_size=8,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.1,
        phase_shift=0,
        image_shape=(10, 10),
        rfft=False,
        fftshift=True,
    )
    assert result.shape == (10, 10)
    # With fftshift, DC should be in center
    assert torch.allclose(result[5, 5], torch.tensor(-0.1), atol=1e-2)


def test_2d_ctf_transform_matrix():
    """Test 2D CTF with transform_matrix for anisotropic magnification."""
    # Create a simple scaling matrix (1.02x scaling in x, 1.01x scaling in y)
    # This represents anisotropic magnification
    transform_matrix = torch.tensor([[1.02, 0.0], [0.0, 1.01]])

    # Calculate CTF without transform matrix
    result_no_transform = calculate_ctf_2d(
        defocus=1.5,
        astigmatism=0,
        astigmatism_angle=0,
        pixel_size=8,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.1,
        phase_shift=0,
        image_shape=(10, 10),
        rfft=False,
        fftshift=False,
    )

    # Calculate CTF with transform matrix
    result_with_transform = calculate_ctf_2d(
        defocus=1.5,
        astigmatism=0,
        astigmatism_angle=0,
        pixel_size=8,
        voltage=300,
        spherical_aberration=2.7,
        amplitude_contrast=0.1,
        phase_shift=0,
        image_shape=(10, 10),
        rfft=False,
        fftshift=False,
        transform_matrix=transform_matrix,
    )

    # Both should have the same shape
    assert result_no_transform.shape == (10, 10)
    assert result_with_transform.shape == (10, 10)

    # Both should be finite
    assert torch.all(torch.isfinite(result_no_transform))
    assert torch.all(torch.isfinite(result_with_transform))

    # The transform matrix should change the output (they should be different)
    assert not torch.allclose(result_no_transform, result_with_transform, atol=1e-6)


def test_2d_ctf_with_zernikes():
    """Even phases add to chi, odd ones multiply the CTF by exp(+i phase).

    Given both, the odd coefficients replace the beam tilt.
    """
    kwargs = {
        "defocus": 1.5,
        "astigmatism": 0,
        "astigmatism_angle": 0,
        "voltage": 300,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.1,
        "phase_shift": 0,
        "pixel_size": 8,
        "image_shape": (10, 10),
        "rfft": False,
        "fftshift": False,
    }
    # exp(-i chi) without the Zernike phases
    exp_chi = calculate_ctf_2d(**kwargs, return_complex_ctf=True)
    with pytest.warns(RuntimeWarning, match="Both beam tilt and Zernike"):
        result = calculate_ctf_2d(
            **kwargs,
            beam_tilt_mrad=torch.tensor([1.0, 2.0]),
            even_zernike_coeffs={"Z44c": 5e4, "Z60": torch.tensor(1e6)},
            odd_zernike_coeffs={"Z31c": 1e3, "Z31s": torch.tensor(2e3)},
        )

    freq = torch.fft.fftfreq(10, d=8.0)
    ky, kx = torch.meshgrid(freq, freq, indexing="ij")
    k, theta = torch.hypot(ky, kx), torch.atan2(ky, kx)
    even = 5e4 * k**4 * torch.cos(4 * theta) + 1e6 * k**6
    odd = 1e3 * k**3 * torch.cos(theta) + 2e3 * k**3 * torch.sin(theta)
    sin_chi = -(exp_chi * torch.exp(-1j * even)).imag
    assert torch.allclose(result, sin_chi * torch.exp(1j * odd), atol=1e-4)


@pytest.mark.parametrize(
    ("astigmatism_angle", "direction_yx"),
    [(0.0, (0, 1)), (45.0, (1, 1)), (90.0, (1, 0))],
)
def test_calculate_ctf_2d_astigmatism_angle_places_defocus_u(
    astigmatism_angle, direction_yx
):
    """0 degrees puts defocus_u along x; positive angles rotate it towards +y."""
    kwargs = {
        "voltage": 300.0,
        "spherical_aberration": 2.7,
        "amplitude_contrast": 0.07,
        "phase_shift": 0.0,
        "pixel_size": 1.0,
        "image_shape": (64, 64),
        "rfft": False,
        "fftshift": False,
    }
    astigmatic = calculate_ctf_2d(
        defocus=1.5, astigmatism=0.5, astigmatism_angle=astigmatism_angle, **kwargs
    )
    defocus_u = calculate_ctf_2d(
        defocus=2.0, astigmatism=0.0, astigmatism_angle=0.0, **kwargs
    )
    defocus_v = calculate_ctf_2d(
        defocus=1.0, astigmatism=0.0, astigmatism_angle=0.0, **kwargs
    )
    # (y, x) indices along the given direction and perpendicular to it, skipping DC
    steps = torch.arange(1, 32)
    dy, dx = direction_yx
    along = (steps * dy, steps * dx)
    across = ((steps * dx) % 64, (-steps * dy) % 64)
    torch.testing.assert_close(astigmatic[along], defocus_u[along], atol=1e-3, rtol=0)
    torch.testing.assert_close(astigmatic[across], defocus_v[across], atol=1e-3, rtol=0)


_CTF_1D_KWARGS = {
    "defocus": 1.5,
    "voltage": 300,
    "spherical_aberration": 2.7,
    "amplitude_contrast": 0.07,
    "phase_shift": 0,
    "pixel_size": 1.5,
}


@pytest.mark.parametrize("n", [20, 21])
def test_1d_ctf_image_sidelength_matches_2d_rfft_row(n):
    """With image_sidelength, the 1D CTF is the ky=0 row of the 2D rfft CTF."""
    ctf_1d = calculate_ctf_1d(
        **_CTF_1D_KWARGS,
        n_samples=n // 2 + 1,
        oversampling_factor=1,
        image_sidelength=n,
    )
    ctf_2d = calculate_ctf_2d(
        **_CTF_1D_KWARGS,
        astigmatism=0,
        astigmatism_angle=0,
        image_shape=(n, n),
        rfft=True,
        fftshift=False,
    )
    assert ctf_1d.shape == (n // 2 + 1,)
    assert torch.allclose(ctf_1d, ctf_2d[0], atol=1e-6)


def test_1d_ctf_single_sample():
    """n_samples=1 samples only DC, with or without image_sidelength."""
    result = calculate_ctf_1d(**_CTF_1D_KWARGS, n_samples=1, oversampling_factor=1)
    dc_from_sidelength = calculate_ctf_1d(
        **_CTF_1D_KWARGS, n_samples=1, oversampling_factor=1, image_sidelength=1
    )
    assert result.shape == (1,)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, dc_from_sidelength)


def test_1d_ctf_default_grid_is_linspace():
    """Without image_sidelength the grid is linspace(0, 0.5, n_samples)."""
    n_samples = 11
    result = calculate_ctf_1d(
        **_CTF_1D_KWARGS, n_samples=n_samples, oversampling_factor=1
    )
    freq = torch.linspace(0, 0.5, steps=n_samples) / torch.tensor(1.5)
    expected = torch.sin(
        calculate_total_phase_shift(
            defocus_um=torch.tensor(1.5),
            voltage_kv=torch.tensor(300.0),
            spherical_aberration_mm=torch.tensor(2.7),
            phase_shift_degrees=torch.tensor(0.0),
            amplitude_contrast_fraction=torch.tensor(0.07),
            fftfreq_grid_angstrom_squared=freq**2,
        )
    )
    assert torch.equal(result, expected)
    explicit_none = calculate_ctf_1d(
        **_CTF_1D_KWARGS,
        n_samples=n_samples,
        oversampling_factor=1,
        image_sidelength=None,
    )
    assert torch.equal(result, explicit_none)


def test_1d_ctf_image_sidelength_oversampling_odd():
    """Oversampling with an odd sidelength averages around k / N.

    With oversampling 3 the sub-samples of bin k sit at (3k - 1, 3k, 3k + 1) / 3N,
    which are exact samples of the rfft grid of a 3N image.
    """
    n = 21
    os = 3
    result = calculate_ctf_1d(
        **_CTF_1D_KWARGS,
        n_samples=n // 2 + 1,
        oversampling_factor=os,
        image_sidelength=n,
    )
    fine = calculate_ctf_1d(
        **_CTF_1D_KWARGS,
        n_samples=(os * n) // 2 + 1,
        oversampling_factor=1,
        image_sidelength=os * n,
    )
    # the CTF is even in frequency, so the -1/3N sample of bin 0 equals fine[1]
    padded = torch.cat([fine[1:2], fine])
    k = torch.arange(n // 2 + 1)
    expected = (padded[os * k] + padded[os * k + 1] + padded[os * k + 2]) / 3
    assert torch.allclose(result, expected, atol=1e-6)


def test_1d_ctf_image_sidelength_validates_n_samples():
    """n_samples must be image_sidelength // 2 + 1."""
    with pytest.raises(ValueError, match="image_sidelength"):
        calculate_ctf_1d(
            **_CTF_1D_KWARGS, n_samples=10, oversampling_factor=1, image_sidelength=21
        )


# "meta" runs everywhere: tensors on it have a device but no data
@pytest.mark.parametrize(
    "device", ["meta"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("envelope_B", [None, torch.tensor(50.0)])
def test_ctf_to(device, envelope_B):
    ctf = CTF(
        defocus_um=torch.tensor([2.0, 2.1, 2.2]),
        voltage_kev=torch.tensor(300.0),
        spherical_aberration_mm=torch.tensor(2.7),
        amplitude_contrast_fraction=torch.tensor(0.07),
        phase_shift_degrees=torch.tensor(0.0),
        envelope_B=envelope_B,
        astigmatism_um=torch.tensor([0.05, -0.02, 0.0]),
    )
    moved = ctf.to(device)

    assert moved is not ctf
    assert ctf.defocus_um.device.type == "cpu"
    for name, value in vars(moved).items():
        if value is None:
            assert name == "envelope_B" and envelope_B is None
        else:
            assert value.device.type == device
            assert value.shape == getattr(ctf, name).shape


def test_ctf_converts_floats_and_sequences_to_tensors():
    ctf = CTF(
        defocus_um=[2.0, 2.1, 2.2],
        voltage_kev=300,
        spherical_aberration_mm=2.7,
        amplitude_contrast_fraction=0.07,
        phase_shift_degrees=0.0,
    )
    for name, value in vars(ctf).items():
        if name == "envelope_B":
            assert value is None
        else:
            assert isinstance(value, torch.Tensor)
            assert value.dtype == torch.get_default_dtype()
    assert ctf.defocus_um.shape == (3,)
    assert ctf.to("meta").voltage_kev.device.type == "meta"


def test_ctf_keeps_tensors_and_their_gradients():
    defocus = torch.tensor([2.0, 2.1], requires_grad=True)
    ctf = CTF(
        defocus_um=defocus,
        voltage_kev=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast_fraction=0.07,
        phase_shift_degrees=0.0,
    )
    assert ctf.defocus_um is defocus


def test_ctf_rejects_shapes_that_do_not_broadcast():
    with pytest.raises(ValueError, match="do not broadcast"):
        CTF(
            defocus_um=torch.tensor([2.0, 2.1, 2.2]),
            voltage_kev=torch.tensor([300.0] * 5),
            spherical_aberration_mm=2.7,
            amplitude_contrast_fraction=0.07,
            phase_shift_degrees=0.0,
        )


def test_ctf_to_dict_gives_plain_values():
    ctf = CTF(
        defocus_um=torch.tensor([2.0, 2.5]),
        voltage_kev=300.0,
        spherical_aberration_mm=2.5,
        amplitude_contrast_fraction=0.25,
        phase_shift_degrees=0.0,
    )
    assert ctf.to_dict() == {
        "defocus_um": [2.0, 2.5],
        "voltage_kev": 300.0,
        "spherical_aberration_mm": 2.5,
        "amplitude_contrast_fraction": 0.25,
        "phase_shift_degrees": 0.0,
        "envelope_B": None,
        "astigmatism_um": 0.0,
        "astigmatism_angle_degrees": 0.0,
    }
