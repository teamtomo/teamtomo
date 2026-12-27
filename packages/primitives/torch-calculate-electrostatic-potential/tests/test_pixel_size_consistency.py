"""The same structure rasterised at two pixel sizes should agree after rescaling.

A potential sampled at 1.0 A and Fourier-cropped to 1.5 A should match the
potential computed directly at 1.5 A over the 1.5 A band, if each map is a
band-limited sampling of the same continuous potential. A band-limited
rasteriser (splat on an oversampled grid, filter, crop the spectrum) reaches
~5e-5 relative RMS this way.

The sublattice-stencil rasteriser does not band-limit, so it fails this check:

* ``per_voxel_averaging=False`` point-samples Gaussians narrower than the voxel,
  so power above Nyquist aliases into the band. The error falls with B-factor.
* ``per_voxel_averaging=True`` integrates over each voxel, a box filter whose
  width is the voxel size: maps at different pixel sizes are blurred
  differently, so they disagree even well inside the band.

Both cases are xfail with the measured relative RMS until the rasteriser is
band-limited. Measured on 1ubq (602 heavy atoms, 96 A box): with B = 20 the
errors are 31% / 18% (point / voxel-averaged) over the full 1.5 A band, and
6.6% / 2.1% within half of its Nyquist frequency.
"""

import pytest
import torch
from torch_fourier_rescale import fourier_rescale_3d

from torch_calculate_electrostatic_potential import (
    GridConfig,
    calculate_scattering_potential_3d,
)
from torch_calculate_electrostatic_potential.utils.peng_model import (
    get_peng_scattering_parameters,
)

BOX_A = 48.0
FINE_A, COARSE_A = 1.0, 1.5
# What a band-limited rasteriser achieves comfortably (it reaches ~5e-5).
TOLERANCE = 1e-3


def _potential(pixel_size, atoms_zyx, atomic_numbers, per_voxel_averaging):
    n = round(BOX_A / pixel_size)
    # voxel n // 2 sits at the origin, so index 0 and the box centre both map
    # to the same physical point at both pixel sizes
    grid = GridConfig(
        (n, n, n),
        (pixel_size,) * 3,
        left_bottom_point=(-(n // 2) * pixel_size,) * 3,
        right_upper_point=((n - n // 2 - 1) * pixel_size,) * 3,
        dtype=torch.float64,
    )
    a, b = get_peng_scattering_parameters(atomic_numbers)
    return calculate_scattering_potential_3d(
        atoms_zyx,
        torch.full(atomic_numbers.shape, 20.0, dtype=torch.float64),
        a.double(),
        b.double(),
        grid,
        per_voxel_averaging=per_voxel_averaging,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "per_voxel_averaging",
    [
        pytest.param(
            False,
            marks=pytest.mark.xfail(
                strict=True, reason="point sampling aliases: measured rel RMS 3.1e-1"
            ),
        ),
        pytest.param(
            True,
            marks=pytest.mark.xfail(
                strict=True,
                reason="voxel averaging blurs per pixel size: measured rel RMS 1.2e-1",
            ),
        ),
    ],
)
def test_potential_agrees_across_pixel_sizes(per_voxel_averaging):
    generator = torch.Generator().manual_seed(0)
    n_atoms = 300
    direction = torch.randn(n_atoms, 3, generator=generator, dtype=torch.float64)
    radius = 12.0 * torch.rand(n_atoms, 1, generator=generator, dtype=torch.float64)
    atoms_zyx = direction / direction.norm(dim=-1, keepdim=True) * radius
    atomic_numbers = torch.tensor([6, 7, 8])[
        torch.randint(3, (n_atoms,), generator=generator)
    ]

    fine = _potential(FINE_A, atoms_zyx, atomic_numbers, per_voxel_averaging)
    coarse = _potential(COARSE_A, atoms_zyx, atomic_numbers, per_voxel_averaging)
    rescaled, spacing = fourier_rescale_3d(
        fine, source_spacing=FINE_A, target_spacing=COARSE_A
    )

    assert spacing == pytest.approx((COARSE_A,) * 3)
    assert rescaled.shape == coarse.shape
    error = float((rescaled - coarse).norm() / coarse.norm())
    assert error < TOLERANCE, f"relative RMS {error:.2e}"
