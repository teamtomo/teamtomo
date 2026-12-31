import torch
from torch_cryo_image_models import TiltSeries

from torch_subtract_membranes_tilt_series import (
    MembraneModel,
    fit_transfer,
    lowpass_filter,
    membrane_geometry,
    project_voxels,
    radial_shells,
    upsample_geometry,
    voxel_projection_matrices,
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


def test_projection_of_single_voxel_untilted():
    ts = TiltSeries(
        tilt_angles=torch.tensor([0.0]),
        tilt_axis_angle=torch.tensor([0.0]),
        sample_translations=torch.zeros(1, 2),
    )
    m = voxel_projection_matrices(ts, (8, 16, 16), pixel_spacing=2.0)
    voxels = torch.tensor([[2, 5, 11]])
    image = project_voxels(torch.tensor([1.0]), voxels, m, (16, 16))
    assert image[0, 5, 11] == 1.0
    assert image.sum() == 1.0


def test_fit_transfer_recovers_per_shell_filter():
    torch.manual_seed(0)
    p = torch.randn(2, 32, 32)
    shells = radial_shells((32, 32), 4, p.device)
    true = torch.tensor([[1.0, 2.0, -1.0, 0.5], [0.3, 0.3, 0.3, 0.3]])
    p_rfft = torch.fft.rfft2(p)
    i_rfft = p_rfft * true[:, shells]
    transfer = fit_transfer(i_rfft, p_rfft, shells, 4, regularisation=0.0)
    torch.testing.assert_close(transfer, true)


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


def test_projection_gradient():
    ts = TiltSeries(
        tilt_angles=torch.tensor([0.0, 35.0]),
        tilt_axis_angle=torch.tensor([10.0, 10.0]),
        sample_translations=torch.zeros(2, 2),
    )
    m = voxel_projection_matrices(ts, (6, 10, 10), pixel_spacing=1.0)
    voxels = torch.randint(0, 6, (20, 3))
    values = torch.randn(20, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda v: project_voxels(v, voxels, m, (10, 10)), (values,)
    )


def test_lowpass_filter():
    f = lowpass_filter((64, 64), pixel_spacing=5.0, resolution=20.0, device="cpu")
    # frequency of index i is i / (64 * 5) A^-1; cutoff 1 / 20 is index 16
    assert f[0, 0] == 1 and f[0, 16] == 1
    assert 0 < f[0, 17] < 1
    assert f[0, 19] == 0  # past 1.15 / 20
    assert (f[0, 15:20].diff() <= 0).all()
