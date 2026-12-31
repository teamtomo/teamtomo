import torch
from torch_cryo_image_models import TiltSeries

from ttts_signal_subtraction import (
    fit_transfer,
    lowpass_filter,
    project_voxels,
    radial_shells,
    subtract_model,
    voxel_projection_matrices,
)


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


def test_subtract_model_removes_filtered_projection():
    torch.manual_seed(0)
    ts = TiltSeries(
        tilt_angles=torch.tensor([-30.0, 0.0, 40.0]),
        tilt_axis_angle=torch.full((3,), 5.0),
        sample_translations=torch.zeros(3, 2),
    )
    shape = (8, 32, 32)
    voxels = torch.stack([torch.randint(0, n, (200,)) for n in shape], dim=-1)
    density = torch.randn(200)
    m = voxel_projection_matrices(ts, shape, pixel_spacing=1.0)
    shells = radial_shells((32, 32), 4, density.device)
    scale = torch.tensor([[1.0, 0.5, -0.5, 0.2], [2.0, 1.0, 1.0, 1.0], [0.3] * 4])
    signal = torch.fft.irfft2(
        torch.fft.rfft2(project_voxels(density, voxels, m, (32, 32)))
        * scale[:, shells],
        s=(32, 32),
    )
    other = torch.randn(3, 32, 32)
    subtracted, fitted, transfer = subtract_model(
        density, voxels, shape, ts, signal, 1.0, n_shells=4, resolution=None
    )
    # fit_transfer's regularisation shrinks T by about 1e-3
    torch.testing.assert_close(transfer, scale, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(fitted, signal, rtol=1e-2, atol=1e-2)
    assert subtracted.square().mean() < 1e-4 * signal.square().mean()
    subtracted, _, _ = subtract_model(
        density, voxels, shape, ts, signal + other, 1.0, n_shells=4, resolution=None
    )
    residual = (subtracted - other).square().mean() / other.square().mean()
    assert residual < 0.1
