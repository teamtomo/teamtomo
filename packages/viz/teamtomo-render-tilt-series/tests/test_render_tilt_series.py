import pytest
import torch
from teamtomo_render_map import marching_cubes, render_surface
from torch_affine_utils.transforms_3d import Rx, Ry, Rz, T

from teamtomo_render_tilt_series import (
    Particles,
    align_tilt_images,
    lay_over,
    project_tomogram,
    render_particles,
    render_tilt_images,
    render_tilt_series,
    smooth_tomogram,
)

PIXEL, VOXEL = 4.0, 5.0
TILTS = torch.tensor([-55.0, 0.0, 40.0])
AXIS = torch.tensor([84.0, 85.5, 83.0])
X_TILT = 6.0
OFFSETS = torch.tensor([[0.0, 60, -35], [0, -20, 45], [0, 10, 25]])
MATRICES = T(OFFSETS) @ Rz(AXIS) @ Ry(TILTS) @ Rx(X_TILT)


def grid(*shape):
    axes = [torch.arange(n).float() for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


@pytest.fixture(scope="module")
def ball():
    """A ball of radius 5 voxels around the map's centre, and its light."""
    surface = marching_cubes(5 - (grid(16, 16, 16) - 8).norm(dim=-1), 0.0)
    return surface, torch.ones(len(surface.vertices))


def detector_pixels(positions, shape, shifts=0.0):
    """`(n, t, 2)` pixels of particles in the original images."""
    zyx = torch.einsum("tij,nj->nti", MATRICES[:, :3, :3], positions)
    yx = zyx[..., 1:] + MATRICES[:, 1:3, 3] + shifts
    return yx / PIXEL + torch.tensor([side // 2 for side in shape])


def dots(yx, shape):
    """`(t, h, w)` images with a dot at each of `(n, t, 2)` pixels."""
    distance = grid(*shape) - yx[:, :, None, None]
    return torch.exp(-distance.square().sum(-1) / 8).sum(0)


def middle(weight):
    return (weight[..., None] * grid(*weight.shape)).sum((0, 1)) / weight.sum()


@pytest.mark.parametrize("shape", [(120, 150), (121, 151)])
def test_aligned_images_turn_about_a_vertical_axis(shape):
    axis = Rx(-X_TILT)[:3, :3] @ torch.tensor([0.0, 1.0, 0.0])
    centre = torch.tensor([30.0, -20.0, 10.0])
    points = torch.stack([centre, centre + 120 * axis])
    images = dots(detector_pixels(points[:1], shape), shape)
    others = dots(detector_pixels(points[1:], shape), shape)
    middle_pixel = torch.tensor([shape[0] // 2, shape[1] // 2]).float()
    for stack, y in ((images, 0.0), (others, 120 / PIXEL)):
        aligned, matrices, _ = align_tilt_images(stack, MATRICES, AXIS, PIXEL, centre)
        for image in aligned:
            expected = middle_pixel + torch.tensor([y, 0.0])
            assert (middle(image) - expected).abs().max() < 0.05
    projected = torch.einsum("tij,nj->nti", matrices[:, :3, :3], points)
    projected = (projected + matrices[:, :3, 3])[..., 1:]
    expected = torch.tensor([[0.0, 0.0], [120.0, 0.0]])[:, None].expand(2, 3, 2)
    torch.testing.assert_close(projected, expected, atol=1e-3, rtol=0)


def test_aligned_images_have_their_median_where_they_do_not_reach():
    images = torch.full((3, 40, 50), 7.0)
    aligned, _, _ = align_tilt_images(images, MATRICES, AXIS, PIXEL)
    torch.testing.assert_close(aligned, images)


@pytest.mark.parametrize("align", [True, False])
@pytest.mark.parametrize("shape", [(120, 150), (121, 151)])
def test_particles_lie_over_their_images(ball, shape, align):
    positions = torch.tensor([[40.0, 60.0, -50.0], [-30.0, -90.0, 20.0]])
    shifts = torch.tensor([[8.0, -12.0], [20.0, 4.0]])[:, None] * torch.tensor(
        [1.0, -0.5, 2.0]
    ).view(1, 3, 1)
    turned = torch.linalg.qr(torch.randn(2, 3, 3, generator=torch.manual_seed(0)))[0]
    # one particle at a time in the images, all of them for the alignment
    seen = [dots(one[None], shape) for one in detector_pixels(positions, shape, shifts)]
    matrices = MATRICES
    if align:
        results = [
            align_tilt_images(stack, MATRICES, AXIS, PIXEL, shifts=shifts)
            for stack in seen
        ]
        seen = [images for images, _, _ in results]
        _, matrices, shifts = results[0]
    particles = Particles(*ball, VOXEL, positions, turned, shifts)
    pictures = render_particles(
        particles, matrices, shape, PIXEL, supersample=8, outline=0
    )
    for t, picture in enumerate(pictures):
        opacity = picture[..., 3]
        for of_one in seen:
            expected = middle(of_one[t])
            around = (grid(*shape) - expected).norm(dim=-1) < 9
            assert (middle(opacity * around) - expected).abs().max() < 0.1
        area = 2 * torch.pi * (5 * VOXEL / PIXEL) ** 2
        assert opacity.sum() == pytest.approx(area, rel=0.05)


def test_tilt_series_with_and_without_alignment_and_particles(ball):
    shape = (60, 70)
    images = torch.randn(3, *shape, generator=torch.manual_seed(0))
    positions = torch.tensor([[30.0, 10.0, -20.0], [10.0, -20.0, 20.0]])
    shifts = torch.tensor([[8.0, -12.0], [20.0, 4.0]])[:, None].expand(2, 3, 2)
    particles = Particles(*ball, VOXEL, positions, torch.eye(3).repeat(2, 1, 1), shifts)

    def frames(**options):
        return torch.stack(list(render_tilt_series(images, MATRICES, PIXEL, **options)))

    def laid_over(images, matrices, shifts):
        drawn = Particles(*ball, VOXEL, positions, particles.rotations, shifts)
        pictures = render_particles(drawn, matrices, shape, PIXEL)
        pairs = zip(images, pictures, strict=True)
        return torch.stack([lay_over(*pair) for pair in pairs])

    def grey(images):
        return torch.stack([lay_over(image) for image in images])

    depth = torch.tensor([20.0, 0.0, 0.0])
    aligned = align_tilt_images(images, MATRICES, AXIS, PIXEL, depth, shifts)
    alone, _, _ = align_tilt_images(images, MATRICES, AXIS, PIXEL)
    close = torch.testing.assert_close
    close(frames(align=False), grey(images))
    close(frames(tilt_axis_angle=AXIS), grey(alone))
    close(frames(particles=particles, align=False), laid_over(images, MATRICES, shifts))
    close(frames(particles=particles, tilt_axis_angle=AXIS), laid_over(*aligned))


def test_lay_over():
    image = torch.linspace(-3, 5, 1000).view(20, 50)
    grey = lay_over(image)
    assert grey.shape == (20, 50, 3) and grey[0, 0, 0] == 0 and grey[-1, -1, 0] == 1
    red = torch.tensor([1.0, 0, 0, 0.25]).expand(20, 50, 4)
    expected = 0.75 * grey + 0.25 * torch.tensor([1.0, 0, 0])
    torch.testing.assert_close(lay_over(image, red), expected)


def test_nearer_particle_is_in_front(ball):
    surface, light = ball
    first = surface.vertices[:, 0] < 8  # the near half of an unturned ball
    color = torch.where(first[:, None], 1.0, 0.0).expand(-1, 3).contiguous()
    half_turn = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))
    rotations = torch.stack([torch.eye(3), half_turn])  # white and black to the viewer
    for near, value in ((0, 1.0), (1, 0.0)):
        positions = torch.tensor([[40.0, 0, 0], [40.0, 0, 0]])
        positions[near, 0] = -40
        particles = Particles(surface, light, VOXEL, positions, rotations)
        [picture] = render_particles(
            particles, torch.eye(4)[None], (40, 40), PIXEL, color=color, outline=0
        )
        assert picture[20, 20, 3] == 1
        assert picture[20, 20, 0] == pytest.approx(value, abs=0.05)


def test_particles_outside_the_image_are_left_out(ball):
    positions = torch.tensor([[0.0, 5000.0, 0.0]])
    particles = Particles(*ball, VOXEL, positions, torch.eye(3)[None])
    for picture in render_particles(particles, MATRICES, (40, 50), PIXEL):
        assert picture.shape == (40, 50, 4) and not picture.any()


def test_tilt_images_are_turned_by_projection_and_particle():
    volume = 5 - (grid(24, 24, 24) - torch.tensor([9.0, 12, 15])).norm(dim=-1)
    surface = marching_cubes(volume, 0.0)
    light = torch.ones(len(surface.vertices))
    particle = Rz(30.0)[:3, :3] @ Rx(50.0)[:3, :3]
    for matrices in (MATRICES, MATRICES[:, :3, :3]):
        images = render_tilt_images(surface, light, matrices, particle, 40, 1.5)
        for image, matrix in zip(images, matrices, strict=True):
            pose = matrix[:3, :3] @ particle
            expected = render_surface(surface, light, pose, 40, scale=1.5)
            torch.testing.assert_close(image, expected)


def test_rejects_shapes_that_do_not_match(ball):
    with pytest.raises(ValueError, match="projection matrices"):
        render_tilt_images(*ball, torch.eye(3))
    with pytest.raises(ValueError, match="projection matrix for each"):
        align_tilt_images(torch.zeros(2, 8, 8), MATRICES, AXIS, PIXEL)
    with pytest.raises(ValueError, match="shifts"):
        align_tilt_images(
            torch.zeros(3, 8, 8), MATRICES, AXIS, PIXEL, shifts=torch.zeros(2, 2)
        )
    particles = Particles(
        *ball, VOXEL, torch.zeros(2, 3), torch.zeros(2, 3, 3), torch.zeros(2, 1, 2)
    )
    with pytest.raises(ValueError, match="shifts"):
        render_particles(particles, MATRICES, (8, 8), PIXEL)
    with pytest.raises(ValueError, match="tilt_axis_angle"):
        render_tilt_series(torch.zeros(3, 8, 8), MATRICES, PIXEL)
    with pytest.raises(ValueError, match="projection matrices"):
        project_tomogram(torch.zeros(4, 4, 4), torch.eye(4), (8, 8), VOXEL, PIXEL)


@pytest.mark.parametrize("align", [True, False])
@pytest.mark.parametrize("shape", [(120, 150), (121, 151)])
def test_projected_tomogram_lies_over_the_images(shape, align):
    position = torch.tensor([[25.0, 60.0, -50.0]])
    size = (31, 80, 91)
    voxels = grid(*size) - torch.tensor([side // 2 for side in size])
    distance = (voxels * VOXEL - position).norm(dim=-1)
    tomogram = -torch.exp(-distance.square() / (2 * 10.0**2))
    images, matrices = dots(detector_pixels(position, shape), shape), MATRICES
    if align:
        images, matrices, _ = align_tilt_images(images, MATRICES, AXIS, PIXEL)
    pictures = project_tomogram(tomogram, matrices, shape, VOXEL, PIXEL)
    for picture, image in zip(pictures, images, strict=True):
        dark = -picture.nan_to_num(0.0)
        # the grid need not hit the darkest point, which costs up to a tenth
        assert 0.85 < dark.max() <= 1
        assert (middle(dark) - middle(image)).abs().max() < 0.1


def test_projected_tomogram_values():
    tomogram = torch.randn(9, 12, 14, generator=torch.manual_seed(0))
    straight = torch.eye(4)[None]

    def project(**options):
        [picture] = project_tomogram(tomogram, straight, (16, 14), 2.0, 2.0, **options)
        assert picture[:2].isnan().all() and picture[-2:].isnan().all()
        return picture[2:-2]

    torch.testing.assert_close(project(), tomogram.amin(0))
    torch.testing.assert_close(project(mode="max"), tomogram.amax(0))
    averaged = tomogram.unfold(0, 3, 1).mean(-1).amin(0)
    torch.testing.assert_close(project(average=6.0), averaged)


def test_smooth_tomogram():
    tomogram = torch.zeros(21, 25, 31)
    tomogram[10, 11, 17] = 1
    smooth = smooth_tomogram(tomogram, sigma=4.0, voxel_spacing=2.0)
    away = (grid(21, 25, 31) - torch.tensor([10.0, 11, 17])).square().sum(-1)
    expected = torch.exp(-away / 8) / torch.exp(-away / 8).sum()
    # the kernel ends three standard deviations away
    torch.testing.assert_close(smooth, expected, atol=1e-4, rtol=0)
