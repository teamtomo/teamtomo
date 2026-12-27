"""Tests for the high-level torch_scattering.projection() wrapper."""

import torch

from torch_scattering.projection import projection


def test_projection_vacuum_leaves_plane_wave_unchanged():
    """Zero potential (vacuum) must leave a normally-incident plane wave unchanged.

    With no material, there is nothing to scatter the beam, so the exit
    wave must equal the incident unit-amplitude, zero-phase plane wave.
    """
    potential = torch.zeros(1, 5, 8, 8, dtype=torch.complex64)
    exit_wave = projection(potential, pixel_size=1.0, voltage=300.0)
    assert torch.allclose(exit_wave, torch.ones_like(exit_wave), atol=1e-5)


def test_projection_conserves_energy_for_real_potential():
    """A real (non-absorbing) potential volume must conserve wave energy.

    Summing a real potential along Z stays real, so the resulting
    transmission function is unitary and the exit wave energy must equal
    the incident plane wave's energy (H * W).
    """
    torch.manual_seed(0)
    potential = torch.randn(1, 5, 8, 8, dtype=torch.complex64).real.to(torch.complex64)
    exit_wave = projection(potential, pixel_size=1.0, voltage=300.0)
    output_energy = exit_wave.abs().pow(2).sum()
    expected_energy = torch.tensor(8.0 * 8.0)
    assert torch.allclose(output_energy, expected_energy, rtol=1e-4)


def test_projection_value():
    """The phase is sigma * dz * sum_z V, with Kirkland's sigma at 300 kV."""
    potential = torch.zeros(3, 4, 4, dtype=torch.float64)
    potential[:, 1, 2] = torch.tensor([400.0, -100.0, 700.0])  # V
    exit_wave = projection(potential, pixel_size=1.5, voltage=300.0)
    expected = torch.ones(4, 4, dtype=torch.complex128)
    phase = torch.tensor(6.526e-4 * 1.5 * 1000.0)  # just under 1 rad
    expected[1, 2] = torch.complex(torch.cos(phase), torch.sin(phase))
    assert torch.allclose(exit_wave, expected, atol=1e-3)
