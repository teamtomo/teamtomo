"""The deprecated CTF functions warn and return what those of torch-ctf do."""

import pytest
import torch
import torch_ctf

from torch_fourier_filter import ctf

_CTF = {
    "defocus": 1.5,
    "voltage": 200.0,
    "spherical_aberration": 2.7,
    "amplitude_contrast": 0.1,
    "phase_shift": 30.0,
    "pixel_size": 4.0,
}
_PHASE_ABERRATION = {
    "defocus_um": torch.tensor([1.5]),
    "voltage_kv": torch.tensor([200.0]),
    "spherical_aberration_mm": torch.tensor([2.7]),
    "fftfreq_grid_angstrom_squared": torch.tensor([[0.001, 0.01]]),
}


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("calculate_relativistic_electron_wavelength", {"energy": 200e3}),
        (
            "calculate_additional_phase_shift",
            {"phase_shift_degrees": torch.tensor([45.0])},
        ),
        (
            "calculate_amplitude_contrast_equivalent_phase_shift",
            {"amplitude_contrast_fraction": torch.tensor([0.1])},
        ),
        ("calculate_defocus_phase_aberration", _PHASE_ABERRATION),
        (
            "calculate_total_phase_shift",
            {
                **_PHASE_ABERRATION,
                "phase_shift_degrees": torch.tensor([30.0]),
                "amplitude_contrast_fraction": torch.tensor([0.1]),
            },
        ),
        ("calculate_ctf_1d", {**_CTF, "n_samples": 10, "oversampling_factor": 3}),
        (
            "calculate_ctf_2d",
            {
                **_CTF,
                "astigmatism": 0.2,
                "astigmatism_angle": 25.0,
                "image_shape": (10, 12),
                "rfft": True,
                "fftshift": False,
            },
        ),
    ],
)
def test_deprecated_functions_match_torch_ctf(name, kwargs):
    with pytest.warns(FutureWarning, match="deprecated"):
        result = getattr(ctf, name)(**kwargs)
    torch.testing.assert_close(result, getattr(torch_ctf, name)(**kwargs))
