import torch

from ttts_membrane_subtraction import (
    MembraneModel,
    membrane_geometry,
    upsample_geometry,
)


def _slab(shape=(32, 48, 48), z0=15.3, tilt=0.2):
    """Probabilities of a thin tilted plane z = z0 + tilt * (y - 24)."""
    z, y, _ = torch.meshgrid(*[torch.arange(n).float() for n in shape], indexing="ij")
    plane = z0 + tilt * (y - 24)
    distance = (z - plane) / (1 + tilt**2) ** 0.5
    return (distance.abs() < 1.5).float(), distance


def test_geometry_recovers_distance_to_plane():
    probabilities, distance = _slab()
    g = membrane_geometry(
        probabilities, sigma=2.5, band_halfwidth=5, min_membrane_voxels=10
    )
    assert g.n_membranes == 1
    true = distance[g.voxels[:, 0], g.voxels[:, 1], g.voxels[:, 2]]
    interior = (g.voxels[:, 1] > 8) & (g.voxels[:, 1] < 40)  # away from the y edges
    error = (g.offset.abs() - true.abs())[interior].abs()
    assert error.mean() < 0.3
    assert g.offset.abs().max() > 4  # band reaches its half width
    normal_z = g.normal[interior, 0].abs()
    assert normal_z.min() > 0.95


def test_model_profile_from_volume():
    probabilities, distance = _slab()
    g = membrane_geometry(
        probabilities, sigma=2.5, band_halfwidth=5, min_membrane_voxels=10
    )
    volume = torch.exp(-0.5 * distance**2)  # density peaked on the midsurface
    model = MembraneModel(g, band_halfwidth=5, grid_spacing=16, signed=False)
    model.init_profiles_from_volume(volume)
    profile = model.profiles[0].detach()
    assert profile[0] > profile[4] > profile[-1]


def _sphere(shape=(48, 48, 48), radius=14.0):
    """Probabilities of a thin spherical shell, and the signed distance to it."""
    zyx = torch.stack(
        torch.meshgrid(*[torch.arange(n).float() for n in shape], indexing="ij"), -1
    )
    r = (zyx - torch.tensor(shape).float() / 2).norm(dim=-1)
    return ((r - radius).abs() < 1.5).float(), r - radius


def test_normals_oriented_outward_on_sphere():
    probabilities, distance = _sphere()
    g = membrane_geometry(
        probabilities, sigma=2.5, band_halfwidth=5, min_membrane_voxels=10
    )
    assert g.oriented
    true = distance[g.voxels[:, 0], g.voxels[:, 1], g.voxels[:, 2]]
    radial = g.voxels.float() - torch.tensor(g.shape).float() / 2
    outward = (g.normal * torch.nn.functional.normalize(radial, dim=-1)).sum(-1)
    assert (outward > 0.9).all()
    away = true.abs() > 1
    assert (g.offset[away].sign() == true[away].sign()).all()


def test_signed_profile_resolves_asymmetric_bilayer():
    probabilities, distance = _sphere()
    g = membrane_geometry(
        probabilities, sigma=2.5, band_halfwidth=5, min_membrane_voxels=10
    )
    volume = torch.exp(-0.5 * (distance - 2) ** 2)  # outer leaflet only
    model = MembraneModel(g, band_halfwidth=5, grid_spacing=16)
    model.init_profiles_from_volume(volume)
    profile = model.profiles[0].detach()
    peak = model.profile_distances()[profile.argmax()]
    assert 1.5 <= peak <= 2.5


def test_upsampled_geometry_matches_plane():
    probabilities, _ = _slab()
    g = membrane_geometry(
        probabilities, sigma=2.5, band_halfwidth=5, min_membrane_voxels=10
    )
    fine = upsample_geometry(g, 2, band_halfwidth=4)
    assert fine.shape == (64, 96, 96)
    assert len(fine.voxels) > 6 * len(g.voxels[g.offset.abs() <= 4])
    # coarse coordinates of the fine voxels (both grids centred at shape // 2)
    z, y = fine.voxels[:, 0] / 2, fine.voxels[:, 1] / 2
    true = (z - (15.3 + 0.2 * (y - 24))) / (1 + 0.2**2) ** 0.5
    interior = (y > 8) & (y < 40)
    signed = fine.offset[interior] / 2 * fine.normal[interior, 0].sign()
    assert (signed - true[interior]).abs().mean() < 0.3
