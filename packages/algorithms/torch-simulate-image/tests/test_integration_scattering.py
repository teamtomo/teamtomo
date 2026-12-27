import torch
from torch_scattering import multislice

from torch_simulate_image import (
    CtfConfig,
    DqeConfig,
    FluenceConfig,
    MicrographSimulationConfig,
    PoissonConfig,
    apply_ctf_to_exit_wave,
    simulate_micrograph,
)


def test_potential_to_multislice_to_micrograph():
    """A blob of potential gives the counts of its exit wave, imaged by the CTF."""
    pixel_size = 1.0
    shape = (4, 32, 32)
    offsets = torch.arange(32) - 16
    blob = torch.exp(-(offsets[:, None] ** 2 + offsets**2) / 18)
    potential = 100 * blob.expand(shape)
    exit_wave = multislice(potential, pixel_size=pixel_size, voltage=300.0)
    ctf = CtfConfig(apply=True, defocus_um=1.5, voltage_kv=300.0)
    config = MicrographSimulationConfig(
        pixel_size=pixel_size,
        ctf=ctf,
        fluence=FluenceConfig(dose_e_per_A2=30.0),
        poisson=PoissonConfig(apply=False),
        dqe=DqeConfig(
            apply=True,
            mtf_frequencies=torch.tensor([0.0, 0.5]),
            mtf_amplitudes=torch.tensor([1.0, 1.0]),
        ),
        return_expected_counts=True,
    )
    micrograph = simulate_micrograph(exit_wave, config)
    assert micrograph.shape == exit_wave.shape
    image_wave = apply_ctf_to_exit_wave(exit_wave, ctf, pixel_size=pixel_size)
    expected = 30.0 * image_wave.abs() ** 2  # electrons per 1 A^2 pixel
    assert torch.allclose(micrograph, expected, rtol=1e-4)
    assert micrograph.std() > 1  # the blob is visible
