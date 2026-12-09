import numpy as np
import pytest
import torch
from _ops import BACKENDS, DEVICES
from scipy.spatial.transform import Rotation
from scipy.stats import special_ortho_group
from torch_fourier_shell_correlation import fsc


@pytest.fixture(autouse=True)
def _seeded():
    """Fixed random rotations (numpy's global generator) and volumes (torch's)."""
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_project_3d_to_2d_rotation_center(backend, device):
    # rotation center should be at position of DC in DFT
    volume = torch.zeros((32, 32, 32), device=device)
    volume[16, 16, 16] = 1

    # make projections
    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=100),
        device=device,
    )
    projections = backend.project_3d_to_2d(
        volume=volume,
        rotation_matrices=rotation_matrices,
    )

    assert device in str(projections.device)
    # check max is always at (16, 16), implying point (16, 16) never moves
    for image in projections:
        max_idx = torch.argmax(image)
        i, j = divmod(max_idx.item(), 32)
        assert (i, j) == (16, 16)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_project_2d_to_1d_rotation_center(backend, device):
    # rotation center should be at position of DC in DFT
    image = torch.zeros((32, 32), device=device)
    image[16, 16] = 1

    # make projections, along random directions
    directions = torch.tensor(
        special_ortho_group.rvs(dim=2, size=100)[:, 0],
        dtype=torch.float32,
        device=device,
    )
    projections = backend.project_2d_to_1d(image=image, directions=directions)

    assert device in str(projections.device)
    # check max is always at (16), implying point (16) never moves
    for image in projections:
        i = torch.argmax(image)
        assert i == 16


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_project_3d_to_2d_rotation_center_odd_size(backend, device):
    # same as test_project_3d_to_2d_rotation_center but with an odd box size,
    # to check that the real-space fftshift/ifftshift pair used around the
    # forward/inverse rfft correctly centers the volume for odd sizes too
    # (fftshift and ifftshift are only interchangeable for even sizes)
    volume = torch.zeros((31, 31, 31), device=device)
    volume[15, 15, 15] = 1

    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=100),
        device=device,
    )
    projections = backend.project_3d_to_2d(
        volume=volume,
        rotation_matrices=rotation_matrices,
        pad_factor=1.0,
    )

    assert device in str(projections.device)
    # check max is always at (15, 15), implying point (15, 15) never moves
    for image in projections:
        max_idx = torch.argmax(image)
        i, j = divmod(max_idx.item(), 31)
        assert (i, j) == (15, 15)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_project_2d_to_1d_rotation_center_odd_size(backend, device):
    # same as test_project_2d_to_1d_rotation_center but with an odd box size
    image = torch.zeros((31, 31), device=device)
    image[15, 15] = 1

    directions = torch.tensor(
        special_ortho_group.rvs(dim=2, size=100)[:, 0],
        dtype=torch.float32,
        device=device,
    )
    projections = backend.project_2d_to_1d(
        image=image, directions=directions, pad_factor=1.0
    )

    assert device in str(projections.device)
    # check max is always at (15), implying point (15) never moves
    for image in projections:
        i = torch.argmax(image)
        assert i == 15


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_3d_2d_projection_backprojection_cycle_odd_size(backend, device):
    # same as test_3d_2d_projection_backprojection_cycle but with an odd box
    # size, exercising the real-space fftshift/ifftshift pair in both
    # project_3d_to_2d and backproject_2d_to_3d for odd sizes
    cube = torch.zeros((31, 31, 31))
    cube[7:23, 7:23, 7:23] = 1
    cube[15, 15, 15] = 31

    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=1500),
        device=device,
    )
    projections = backend.project_3d_to_2d(
        volume=cube.to(device),
        rotation_matrices=rotation_matrices,
    )

    # reconstruct
    volume = backend.backproject_2d_to_3d(
        images=projections,
        rotation_matrices=rotation_matrices,
    )

    assert device in str(projections.device)
    assert device in str(volume.device)

    # calculate FSC between the ground truth volume and the reconstruction
    _fsc = fsc(cube.to("cpu"), volume.float().to("cpu"))
    assert torch.all(_fsc[-10:] > 0.98)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_3d_2d_projection_backprojection_cycle(backend, cube, device):
    # make projections
    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=1500),
        device=device,
    )
    # every frequency: the default cutoff (0.5 cycles/pixel) leaves out the
    # corners, which the Nyquist shell of the FSC below reaches into
    projections = backend.project_3d_to_2d(
        volume=cube.to(device),
        rotation_matrices=rotation_matrices,
        fftfreq_max=None,
    )

    # reconstruct
    volume = backend.backproject_2d_to_3d(
        images=projections,
        rotation_matrices=rotation_matrices,
        fftfreq_max=None,
    )

    assert device in str(projections.device)
    assert device in str(volume.device)

    # calculate FSC between the ground truth volume and the reconstruction
    # move to cpu as a workaround for FSC not running on GPU
    _fsc = fsc(cube.to("cpu"), volume.float().to("cpu"))
    assert torch.all(_fsc[-10:] > 0.98)  # few low res shells at 0.98...


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_rotation_matrices_take_no_leading_dims(backend, cube, device):
    # the poses are (b, 3, 3): one batch dimension, no arbitrary leading ones
    rotation_matrices = torch.rand((4, 5, 3, 3), device=device)
    with pytest.raises(ValueError, match=r"rotation_matrices .* leading batch of 4"):
        backend.project_3d_to_2d(
            volume=cube.to(device), rotation_matrices=rotation_matrices
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", DEVICES)
def test_dtypes_slice_insertion(backend, dtype, device):
    images = torch.rand((10, 28, 28), dtype=dtype, device=device)
    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=10),
        dtype=dtype,
        device=device,
    )
    result = backend.backproject_2d_to_3d(images, rotation_matrices)
    assert result.dtype == dtype
    assert device in str(result.device)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "device",
    DEVICES,
)
def test_backprojection_friedel_symmetry_x0_plane(backend, cube, device):
    """Test that the x=0 plane in the Fourier transform has Friedel symmetry.

    For a real-valued volume, its Fourier transform must satisfy:
    F(x, y, z) = conj(F(-x, -y, -z))

    In the rfft representation, the x=0 plane should satisfy:
    F(0, y, z) = conj(F(0, -y, -z))

    This test uses rotations that specifically insert values into the x=0 plane
    to ensure Friedel symmetry is properly enforced during interpolation.
    """
    # 0 and 180 rotation of the inserted slices
    # this checks for small inconsistencies of the rotation matrices
    angles = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 180.0]]).T  # (b, 3)
    rot_x = Rotation.from_euler("ZYZ", angles=angles, degrees=True)
    rot_x = torch.tensor(rot_x.as_matrix(), device=device)

    # Create specific rotation matrices that will insert into x=0 plane
    # and need correctly handle Friedel symmetric insertion
    rot_y_90 = torch.tensor(
        [
            [0, 0, 1],  # x' = z
            [0, 1, 0],  # y' = y
            [-1, 0, 0],  # z' = -x
        ],
        dtype=torch.float32,
        device=device,
    )

    # 90-degree rotation around z-axis
    rot_z_90 = torch.tensor(
        [
            [0, -1, 0],  # x' = -y
            [1, 0, 0],  # y' = x
            [0, 0, 1],  # z' = z
        ],
        dtype=torch.float32,
        device=device,
    )

    # Combine targeted rotations with some random ones
    random_rotations = torch.tensor(
        special_ortho_group.rvs(dim=3, size=4, random_state=42),
        dtype=torch.float32,
        device=device,
    )

    # cat all test matrices
    rotation_matrices = torch.cat(
        [rot_x, rot_y_90.unsqueeze(0), rot_z_90.unsqueeze(0), random_rotations], dim=0
    )

    projections = backend.project_3d_to_2d(
        volume=cube.to(device),
        rotation_matrices=rotation_matrices,
    )

    # Process projections to DFT format for insertion (rfft, DC at the origin)
    images = projections
    images = torch.fft.fftshift(images, dim=(-2, -1))  # volume center to array origin
    images = torch.fft.rfftn(images, dim=(-2, -1))

    # Insert directly into 3D DFT using low-level API
    volume_shape = (cube.shape[-1], cube.shape[-1], cube.shape[-1])
    volume_fft, _ = backend.insert_central_slices_rfft_3d(
        image_rfft=images,
        volume_shape=volume_shape,
        rotation_matrices=rotation_matrices,
    )

    # Extract the x=0 plane (first index in the rfft output)
    x0_plane = volume_fft[:, :, 0]  # shape (d, d)

    # For Friedel symmetry: F(0, y, z) = conj(F(0, -y, -z))
    d = x0_plane.shape[0]

    # Sum all absolute differences
    total_error = 0.0
    num_pairs = 0

    # Only loop over half the plane since Friedel pairs are symmetric
    for z in range(d // 2 + 1):  # 0 to d//2 inclusive
        if z < d // 2:
            # Bottom half: check all y values
            y_range = range(d)
        else:  # z == d // 2
            # Center line: only check up to and including center
            y_range = range(d // 2 + 1)

        for y in y_range:
            # Skip the Nyquist corner, its own Friedel mate
            if z == d // 2 and y == d // 2:
                continue

            # Calculate mirrored indices
            z_mirror = (d - z) % d
            y_mirror = (d - y) % d

            # Check Friedel symmetry
            val = x0_plane[z, y]
            val_mirror_conj = torch.conj(x0_plane[z_mirror, y_mirror])

            # Accumulate absolute error
            total_error += torch.abs(val - val_mirror_conj).item()
            num_pairs += 1

    # Check mean error per pair is small
    mean_error = total_error / num_pairs if num_pairs > 0 else 0.0
    print(mean_error)
    assert mean_error < 1e-5, (
        f"Friedel symmetry violated: mean error = {mean_error:.9f}"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("multichannel", [False, True])
@pytest.mark.parametrize("sidelength", [7, 20, 21, 51, 96, 97, 105, 112])
def test_insert_central_slices_rfft_3d_identity_fills_central_plane(
    backend, sidelength, multichannel
):
    """At the identity, every sample of the slice lands on the z = 0 plane.

    Covers the edge samples which float32 places just outside the array for some odd
    sizes (7, 51, 105, ...), and, for even sizes, the -Nyquist sample on the x = 0
    line, which is its own Friedel mate and must not be dropped as redundant.
    """
    n = sidelength
    image = torch.randn((n, n), generator=torch.Generator().manual_seed(n))
    image_rfft = torch.fft.rfftn(torch.fft.ifftshift(image), dim=(-2, -1))

    # every frequency: the default cutoff (0.5) leaves out the slice's corners
    if multichannel:
        dft, weights = backend.insert_central_slices_rfft_3d_multichannel(
            image_rfft[None, None], (n, n, n), torch.eye(3)[None], fftfreq_max=None
        )
        dft, weights = dft[0], weights[0]
    else:
        dft, weights = backend.insert_central_slices_rfft_3d(
            image_rfft[None], (n, n, n), torch.eye(3)[None], fftfreq_max=None
        )

    assert torch.all(weights[0] > 0)
    atol = 1e-5 * image_rfft.abs().max().item()
    torch.testing.assert_close(dft[0] / weights[0], image_rfft, rtol=1e-4, atol=atol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("device", DEVICES)
def test_projection_backprojection_cycle_with_ewald(backend, device):
    """Test projection-backprojection cycle with Ewald curvature."""
    volume = torch.randn((24, 24, 24), device=device)
    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(dim=3, size=100),
        device=device,
    )

    # Project with Ewald curvature, every frequency (the FSC's Nyquist shell
    # reaches past the default cutoff)
    projections = backend.project_3d_to_2d(
        volume=volume,
        rotation_matrices=rotation_matrices,
        fftfreq_max=None,
        apply_ewald_curvature=True,
        ewald_voltage_kv=300.0,
        ewald_px_size=1.0,
    )

    # Backproject with Ewald curvature (must match!)
    reconstruction = backend.backproject_2d_to_3d(
        images=projections,
        rotation_matrices=rotation_matrices,
        fftfreq_max=None,
        apply_ewald_curvature=True,
        ewald_voltage_kv=300.0,
        ewald_px_size=1.0,
    )

    assert device in str(projections.device)
    assert device in str(reconstruction.device)
    assert reconstruction.shape == volume.shape

    # Calculate FSC between original and reconstruction
    # Move to cpu as a workaround for FSC not running on GPU
    _fsc = fsc(volume.to("cpu"), reconstruction.float().to("cpu"))
    # With Ewald curvature, reconstruction quality may be different
    # but should still be reasonable (lower threshold than flat case)
    assert torch.all(_fsc[-10:] > 0.85)
