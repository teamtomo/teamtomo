"""Translate the public Ewald arguments into kernel conventions."""

from __future__ import annotations

from torch_ctf import calculate_relativistic_electron_wavelength


def ewald_coefficient(
    sidelength: int,
    apply_ewald_curvature: bool,
    ewald_voltage_kv: float,
    ewald_flip_sign: bool,
    ewald_px_size: float,
) -> float:
    """Signed Ewald z-offset coefficient for the kernels (0 = flat slice).

    The slice is bent by ``dz = wavelength * |k|^2 / 2`` in
    physical units; in index units of a volume of side ``sidelength`` that is
    ``dz = wavelength / (2 * px_size * sidelength) * |k|^2``.
    """
    if not apply_ewald_curvature:
        return 0.0
    wavelength = 1e10 * float(  # Angstroms
        calculate_relativistic_electron_wavelength(energy=ewald_voltage_kv * 1e3)
    )
    coefficient = wavelength / (2.0 * ewald_px_size * sidelength)
    return -coefficient if ewald_flip_sign else coefficient
