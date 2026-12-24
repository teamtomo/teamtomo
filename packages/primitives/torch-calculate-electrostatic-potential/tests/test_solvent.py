"""Tests for continuum solvent geometry and potentials."""

import math
import warnings

import gemmi
import pandas as pd
import pytest
import torch
from torch_structure_manipulation import AtomicStructure

from torch_calculate_electrostatic_potential import (
    DEFAULT_ICE_POTENTIAL_V,
    DEFAULT_VDW_RADIUS_A,
    SHANG_SIGWORTH_RADII_A,
    VDW_RADII_A,
    GridConfig,
    constant_solvent_potential,
    distance_to_surface,
    potential_from_structure_3d,
    shang_sigworth_density,
    shang_sigworth_mask,
    shang_sigworth_solvent_potential,
    solvated_potential_from_structure_3d,
    solvent_occupancy_from_structure_3d,
    solvent_potential_from_structure_3d,
    vdw_probe_occupancy,
    vdw_radii_for_atomic_numbers,
)
from torch_calculate_electrostatic_potential.solvent import geometry, shang_sigworth

_DEVICES = (
    ["cpu"]
    + (["cuda"] if torch.cuda.is_available() else [])
    + (["mps"] if torch.backends.mps.is_available() else [])
)


def _grid(shape=(21, 21, 21), voxel=1.0):
    return GridConfig.from_grid_shape_and_voxel_size(
        shape,
        (voxel,) * 3,
        center_zyx=(0.0, 0.0, 0.0),
        sublattice_radius=5.0,
        equal_length=False,
    )


def _structure(elements, positions_zyx):
    zyx = torch.as_tensor(positions_zyx, dtype=torch.float32).reshape(-1, 3)
    n = len(elements)
    return AtomicStructure.from_dataframe(
        pd.DataFrame(
            {
                "x": zyx[:, 2].tolist(),
                "y": zyx[:, 1].tolist(),
                "z": zyx[:, 0].tolist(),
                "element": list(elements),
                "atom": list(elements),
                "b_isotropic": [20.0] * n,
                "occupancy": [1.0] * n,
            }
        )
    )


def _grid_on(grid, device):
    return GridConfig(
        grid.grid_shape,
        grid.voxel_size,
        grid.left_bottom_point,
        grid.right_upper_point,
        sublattice_radius=grid.sublattice_radius,
        equal_length=False,
        device=torch.device(device),
    )


def _carbon_structure():
    return _structure(["C"], [[0.0, 0.0, 0.0]])


def _carbon_cube(n=7, spacing=2.0):
    """Carbon atoms on an ``n**3`` cubic lattice centred on the origin."""
    coords = (torch.arange(n, dtype=torch.float32) - (n - 1) / 2) * spacing
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
    positions = torch.stack((zz, yy, xx), dim=-1).reshape(-1, 3)
    return positions, torch.full((positions.shape[0],), 6, dtype=torch.int64)


def _distance_to_surface_per_atom(positions, atomic_numbers, grid, radii, r_asymptote):
    """Reference: the original one-atom-at-a-time implementation."""
    shape = tuple(int(s) for s in grid.grid_shape.tolist())
    dist_map = torch.full(shape, 1.0e6, dtype=grid.dtype)
    nearest_z = torch.zeros(shape, dtype=torch.int64)
    voxel_size, left = grid.voxel_size, grid.left_bottom_point
    half = r_asymptote + float(radii.max())
    for i in range(positions.shape[0]):
        radius = radii[i]
        if radius.item() <= 0:
            continue
        pos = positions[i]
        lo = torch.floor((pos - half - left) / voxel_size).to(torch.int64).clamp(min=0)
        hi = torch.minimum(
            torch.ceil((pos + half - left) / voxel_size).to(torch.int64),
            grid.grid_shape,
        )
        if torch.any(lo >= hi):
            continue
        (z0, y0, x0), (z1, y1, x1) = lo.tolist(), hi.tolist()
        zz = left[0] + torch.arange(z0, z1, dtype=grid.dtype) * voxel_size[0]
        yy = left[1] + torch.arange(y0, y1, dtype=grid.dtype) * voxel_size[1]
        xx = left[2] + torch.arange(x0, x1, dtype=grid.dtype) * voxel_size[2]
        gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
        curr = (
            torch.sqrt((gz - pos[0]) ** 2 + (gy - pos[1]) ** 2 + (gx - pos[2]) ** 2)
            - radius
        )
        sl = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        closer = (curr < r_asymptote) & (curr < dist_map[sl])
        dist_map[sl] = torch.where(closer, curr, dist_map[sl])
        nearest_z[sl] = torch.where(closer, atomic_numbers[i], nearest_z[sl])
    return dist_map, nearest_z


def test_vdw_radii_known_and_unknown():
    z = torch.tensor([6, 8, 26, 99], dtype=torch.int64)
    radii = vdw_radii_for_atomic_numbers(z)
    assert radii[0].item() == pytest.approx(1.7)
    assert radii[1].item() == pytest.approx(1.52)
    assert radii[2].item() < 0
    assert radii[3].item() < 0


def test_occupancy_excludes_vdw_plus_probe_for_carbon():
    structure = _carbon_structure()
    grid = _grid()
    probe_radius = 1.4
    vdw_c = 1.7
    occupancy = solvent_occupancy_from_structure_3d(
        structure, grid, probe_radius=probe_radius, r_asymptote=7.5
    )
    # Center voxel should be protein (excluded).
    center = tuple(s // 2 for s in occupancy.shape)
    assert occupancy[center].item() == 0.0

    # A voxel just outside VdW+probe should be solvent.
    excluded_radius = vdw_c + probe_radius
    # Move ~ceil(excluded_radius)+1 voxels along x from center.
    offset = math.ceil(excluded_radius) + 1
    assert occupancy[center[0], center[1], center[2] + offset].item() == 1.0

    # A voxel inside the excluded ball (along axis, within floor(excluded_radius)-1).
    inside = max(1, math.floor(excluded_radius) - 1)
    assert occupancy[center[0], center[1], center[2] + inside].item() == 0.0


def test_shang_sigworth_density_bulk_and_interior():
    r_bulk = torch.tensor([10.0, 20.0])
    z_bulk = torch.tensor([8, 8], dtype=torch.int64)
    rho_bulk = shang_sigworth_density(r_bulk, z_bulk)
    assert torch.allclose(rho_bulk, torch.ones_like(rho_bulk), atol=0.05)

    r_in = torch.tensor([-2.0])
    z_in = torch.tensor([8], dtype=torch.int64)
    rho_in = shang_sigworth_density(r_in, z_in)
    assert rho_in.item() < 0.3


def test_polar_vs_nonpolar_density_differ():
    r = torch.tensor([1.5, 1.5])
    z = torch.tensor([6, 8], dtype=torch.int64)  # C nonpolar, O polar
    rho = shang_sigworth_density(r, z)
    assert not torch.isclose(rho[0], rho[1])


def test_constant_solvent_potential_scales_occupancy():
    occupancy = torch.tensor([0.0, 1.0, 0.5])
    pot = constant_solvent_potential(occupancy, ice_potential_V=3.6)
    assert torch.allclose(pot, occupancy * 3.6)


def test_shang_sigworth_solvent_potential_zeros_interior():
    dist = torch.tensor([-1.0, 0.0, 5.0])
    z = torch.tensor([8, 8, 8], dtype=torch.int64)
    mask = vdw_probe_occupancy(dist, probe_radius=1.4)
    pot = shang_sigworth_solvent_potential(dist, z, ice_potential_V=3.6, mask=mask)
    assert pot[0].item() == 0.0
    assert pot[1].item() == 0.0
    assert pot[2].item() > 3.0  # near bulk MIP

    with pytest.warns(FutureWarning, match="mask will become required"):
        no_mask = shang_sigworth_solvent_potential(dist, z, ice_potential_V=3.6)
    assert torch.equal(no_mask, pot)


def test_compose_solvated_equals_dry_plus_solvent():
    structure = _carbon_structure()
    grid = _grid(shape=(15, 15, 15))
    dry = potential_from_structure_3d(structure, grid)
    solvent = solvent_potential_from_structure_3d(
        structure, grid, model="constant", ice_potential_V=DEFAULT_ICE_POTENTIAL_V
    )
    solvated = solvated_potential_from_structure_3d(
        structure,
        grid,
        model_water_potential=True,
        solvent_model="constant",
    )
    assert torch.allclose(solvated, dry + solvent)

    none = solvated_potential_from_structure_3d(
        structure, grid, model_water_potential=False
    )
    assert torch.equal(none, dry)


def test_shang_sigworth_is_default_when_modeling_water():
    structure = _carbon_structure()
    grid = _grid(shape=(15, 15, 15))
    default_water = solvated_potential_from_structure_3d(
        structure, grid, model_water_potential=True
    )
    explicit_ss = solvated_potential_from_structure_3d(
        structure,
        grid,
        model_water_potential=True,
        solvent_model="shang_sigworth",
    )
    assert torch.equal(default_water, explicit_ss)
    assert default_water.shape == tuple(int(s) for s in grid.grid_shape.tolist())
    assert default_water.dtype == grid.dtype
    assert default_water.device == grid.device
    # Far corner should be near bulk ice MIP (atomic potential ~0 there).
    assert default_water[0, 0, 0].item() > 2.5


def test_distance_to_surface_device_dtype():
    positions = torch.tensor([[0.0, 0.0, 0.0]])
    z = torch.tensor([6], dtype=torch.int64)
    grid = _grid(shape=(9, 9, 9))
    dist, nearest = distance_to_surface(positions, z, grid)
    assert dist.dtype == grid.dtype
    assert dist.device == grid.device
    assert nearest.dtype == torch.int64
    center = tuple(s // 2 for s in dist.shape)
    assert nearest[center].item() == 6
    # At atom center, surface distance ≈ -VdW(C).
    assert dist[center].item() == pytest.approx(-1.7, abs=0.6)


def test_vdw_probe_occupancy_from_dist_map():
    dist = torch.tensor([-1.0, 1.0, 2.0])
    occ = vdw_probe_occupancy(dist, probe_radius=1.4)
    assert torch.equal(occ, torch.tensor([0.0, 0.0, 1.0]))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("batch_size", [1, 7, 256])
def test_distance_to_surface_matches_per_atom_loop(batch_size, device):
    gen = torch.Generator().manual_seed(0)
    n_atoms = 80
    # Some atoms sit outside the grid, so edge handling is exercised too.
    positions = (torch.rand(n_atoms, 3, generator=gen) - 0.5) * 26.0
    elements = torch.tensor([1, 6, 7, 8, 15, 16, 30])
    z = elements[torch.randint(len(elements), (n_atoms,), generator=gen)]
    grid = GridConfig.from_grid_shape_and_voxel_size(
        (17, 19, 21),
        (1.0, 0.9, 1.1),
        center_zyx=(0.3, -0.2, 0.1),
        sublattice_radius=5.0,
        equal_length=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # every element here has a radius
        dist, nearest = distance_to_surface(
            positions,
            z,
            _grid_on(grid, device),
            r_asymptote=4.0,
            batch_size=batch_size,
        )
    assert dist.device.type == device
    dist, nearest = dist.cpu(), nearest.cpu()
    radii = vdw_radii_for_atomic_numbers(z, dtype=grid.dtype)
    ref_dist, ref_nearest = _distance_to_surface_per_atom(
        positions, z, grid, radii, r_asymptote=4.0
    )
    torch.testing.assert_close(dist, ref_dist, rtol=0.0, atol=1e-5)
    assert torch.equal(nearest, ref_nearest)


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_distance_to_surface_tie_goes_to_first_atom(order):
    # C and N equally far from the centre voxel: the first-listed atom wins.
    positions = torch.tensor([[0.0, 0.0, -3.0], [0.0, 0.0, 3.0]])[order]
    z = torch.tensor([6, 7])[order]
    grid = _grid(shape=(9, 9, 9))
    _, nearest = distance_to_surface(
        positions, z, grid, vdw_radii={6: 1.0, 7: 1.0}, batch_size=1
    )
    assert nearest[4, 4, 4].item() == z[0].item()


@pytest.mark.parametrize(
    ("symbol", "radius"),
    [
        ("H", 1.10), ("C", 1.70), ("N", 1.55), ("O", 1.52), ("S", 1.80),
        ("P", 1.80), ("Na", 2.27), ("Mg", 1.73), ("K", 2.75), ("Ca", 2.31),
        ("Cl", 1.75), ("Se", 1.90), ("Br", 1.83), ("I", 1.98), ("Ni", 1.63),
        ("Cu", 1.40), ("Zn", 1.39), ("Au", 1.66),
    ],
)  # fmt: skip
def test_vdw_table_covers_common_pdb_elements(symbol, radius):
    assert VDW_RADII_A[gemmi.Element(symbol).atomic_number] == radius


def test_untabulated_element_gets_default_radius_with_warning():
    # Fe has no Bondi (1964) or Mantina et al. (2009) radius.
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    z = torch.tensor([26, 6])
    grid = _grid(shape=(9, 9, 9))
    with pytest.warns(UserWarning, match=r"Fe \(Z=26, 1 atoms\)"):
        dist, nearest = distance_to_surface(positions, z, grid)
    assert nearest[4, 4, 4].item() == 26
    assert dist[4, 4, 4].item() == pytest.approx(-DEFAULT_VDW_RADIUS_A)


def test_untabulated_element_can_be_skipped():
    positions = torch.tensor([[0.0, 0.0, 0.0]])
    z = torch.tensor([26])
    grid = _grid(shape=(9, 9, 9))
    with pytest.warns(UserWarning, match="exclude no solvent"):
        dist, nearest = distance_to_surface(positions, z, grid, default_radius=None)
    assert torch.all(nearest == 0)
    assert torch.all(dist == 1.0e6)


def test_shang_sigworth_radii_follow_the_paper():
    paper = {1: 0.0, 6: 1.55, 7: 1.7, 8: 2.0, 15: 1.8, 16: 1.8}
    assert {z: SHANG_SIGWORTH_RADII_A[z] for z in paper} == paper
    # Other elements fall back to the general table.
    assert SHANG_SIGWORTH_RADII_A[30] == VDW_RADII_A[30]


def test_shang_sigworth_radii_ignore_hydrogens():
    positions = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]])
    grid = _grid(shape=(15, 15, 15))
    with_h, nearest = distance_to_surface(
        positions, torch.tensor([6, 1]), grid, vdw_radii=SHANG_SIGWORTH_RADII_A
    )
    carbon_only, _ = distance_to_surface(
        positions[:1], torch.tensor([6]), grid, vdw_radii=SHANG_SIGWORTH_RADII_A
    )
    assert torch.equal(with_h, carbon_only)
    assert not torch.any(nearest == 1)


def test_shang_sigworth_mask_isolated_atom_is_all_solvent():
    # One atom has no interior: the shrink step resets every probe-excluded voxel.
    grid = _grid(shape=(15, 15, 15))
    dist, nearest = distance_to_surface(
        torch.tensor([[0.3, -0.2, 0.1]]),
        torch.tensor([6]),
        grid,
        vdw_radii=SHANG_SIGWORTH_RADII_A,
    )
    assert torch.any(dist < 1.7)  # the probe step alone would exclude these
    mask = shang_sigworth_mask(dist, nearest, 1.0)
    assert mask.dtype == torch.bool
    assert torch.all(mask)


@pytest.mark.parametrize("device", _DEVICES)
def test_shang_sigworth_mask_excludes_only_the_interior(device):
    positions, z = _carbon_cube(n=7, spacing=2.0)  # atoms from -6 to +6 A
    # Voxel (15, 15, 15) is the origin.
    grid = _grid_on(_grid(shape=(31, 31, 31)), device)
    dist, nearest = distance_to_surface(
        positions, z, grid, vdw_radii=SHANG_SIGWORTH_RADII_A
    )
    mask = shang_sigworth_mask(dist, nearest, grid.voxel_size)
    assert mask.device.type == device
    assert not mask[15, 15, 15]  # protein interior
    assert not mask[15, 15, 20]  # just inside the outermost atom layer
    assert mask[15, 15, 22]  # 1 A outside a surface atom centre (dist < 0)
    assert dist[15, 15, 22] < 0
    assert mask[15, 15, 30]  # bulk
    # The probe mask alone would exclude everything within 1.7 A of the surface.
    probe_only = dist >= 1.7
    assert mask.sum() > probe_only.sum()
    assert torch.all(mask[probe_only])


def test_batches_shrink_to_the_candidate_limit(monkeypatch):
    positions, z = _carbon_cube(n=3, spacing=2.0)
    grid = _grid(shape=(15, 15, 15))

    def dist_nearest_mask():
        dist, nearest = distance_to_surface(
            positions, z, grid, vdw_radii=SHANG_SIGWORTH_RADII_A
        )
        return dist, nearest, shang_sigworth_mask(dist, nearest, 1.0)

    expected = dist_nearest_mask()

    limit = 10_000
    n_candidates = {geometry: [], shang_sigworth: []}
    flat_index = geometry._flat_index
    for module, sizes in n_candidates.items():

        def record(index_zyx, *args, sizes=sizes):
            sizes.append(index_zyx[..., 0].numel())
            return flat_index(index_zyx, *args)

        monkeypatch.setattr(module, "_flat_index", record)
    monkeypatch.setattr(geometry, "_MAX_CANDIDATES", limit)
    limited = dist_nearest_mask()

    for sizes in n_candidates.values():
        assert 0 < max(sizes) <= limit
    for got, want in zip(limited, expected, strict=True):
        assert torch.equal(got, want)


def test_shang_sigworth_mask_validates_inputs():
    dist = torch.zeros(4, 4, 4)
    with pytest.raises(ValueError, match="same shape"):
        shang_sigworth_mask(dist, torch.zeros(4, 4, 3, dtype=torch.int64), 1.0)
    with pytest.raises(ValueError, match="voxel_size"):
        shang_sigworth_mask(dist, torch.zeros(4, 4, 4, dtype=torch.int64), (1.0, 1.0))


def test_shang_sigworth_model_puts_water_at_the_vdw_surface():
    # Shang & Sigworth (2012): the hydration profile, not a probe cutoff, sets
    # the water density next to the protein. 0.45 A outside the carbon surface
    # the water density is that of Eq. 1, not zero.
    grid = _grid()
    potential = solvent_potential_from_structure_3d(_carbon_structure(), grid)
    expected = DEFAULT_ICE_POTENTIAL_V * shang_sigworth_density(
        torch.tensor([2.0 - 1.55]), torch.tensor([6])
    )
    assert potential[10, 10, 12].item() == pytest.approx(expected.item(), rel=1e-5)
    assert potential[10, 10, 12].item() > 0.0


def test_shang_sigworth_model_ignores_hydrogens():
    grid = _grid(shape=(15, 15, 15))
    carbon = solvent_potential_from_structure_3d(_carbon_structure(), grid)
    methyl_h = _structure(["C", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]])
    with_h = solvent_potential_from_structure_3d(methyl_h, grid)
    assert torch.equal(carbon, with_h)


def test_shang_sigworth_default_probe_radius_is_the_papers():
    grid = _grid(shape=(15, 15, 15))
    positions, _ = _carbon_cube(n=3, spacing=2.0)
    elements = ["C"] * positions.shape[0]
    structure = _structure(elements, positions)
    default = solvent_potential_from_structure_3d(structure, grid)
    explicit = solvent_potential_from_structure_3d(structure, grid, probe_radius=1.7)
    assert torch.equal(default, explicit)


def test_shang_sigworth_potential_mask_shape_is_checked():
    dist = torch.zeros(3)
    z = torch.zeros(3, dtype=torch.int64)
    with pytest.raises(ValueError, match="mask must have the shape"):
        shang_sigworth_solvent_potential(dist, z, mask=torch.ones(2, dtype=torch.bool))
