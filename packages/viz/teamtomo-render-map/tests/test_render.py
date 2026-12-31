import pytest
import torch
from teamtomo_mojo_utils.testing import MojoDevices
from torch_fourier_slice import project_3d_to_2d

from teamtomo_render_map import (
    marching_cubes,
    raster,
    render_copies,
    render_map,
    render_surface,
    soft_light,
)
from teamtomo_render_map._kernels import KERNELS

MOJO = MojoDevices(lambda kind: None if kind == "cpu" else KERNELS.load_error(kind))
GPUS = [MOJO.param("mps"), MOJO.param("cuda")]


def balls(*spheres, n=32):
    """Union of `(centre, radius)` spheres as a signed distance, positive inside."""
    axis = torch.arange(n)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
    each = [r - (grid - torch.tensor(c).float()).norm(dim=-1) for c, r in spheres]
    return torch.stack(each).amax(0)


ONE = balls(((15.5, 15.5, 15.5), 10.0))
# off the diagonal, so that every axis and both directions along it can be told apart
TWO = balls(((9.0, 9.0, 12.0), 6.0), ((22.0, 23.0, 22.0), 4.0))


@pytest.mark.parametrize("device", ["cpu", *GPUS])
def test_nothing_shadows_a_ball(device):
    light = soft_light(marching_cubes(ONE.to(device), 0.0))
    assert light.min() > 0.9 and light.max() < 1.1


def test_a_hollow_is_dark():
    axis = torch.arange(32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    well = (y - 15.5).square() + (x - 15.5).square() < 16
    block = -torch.ones(32, 32, 32)
    block[4:28, 4:28, 4:28] = 1
    block[8:28, well] = -1
    surface = marching_cubes(block, 0.0)
    light = soft_light(surface)
    z, y, x = surface.vertices.T
    bottom = (z > 5) & (z < 8.5) & ((y - 15.5).hypot(x - 15.5) < 2)
    top = (z < 4.5) & ((y - 15.5).hypot(x - 15.5) < 5)
    assert bottom.any() and top.any()
    assert light[bottom].mean() < 0.4 * light[top].mean()


@pytest.mark.parametrize("device", ["cpu", *GPUS])
def test_view_direction(device):
    red, blue = torch.tensor([1.0, 0, 0]), torch.tensor([0, 0, 1.0])
    surface = marching_cubes(TWO.to(device), 0.0)
    first = surface.vertices[:, :1] < 16
    colors = torch.where(first, red.to(device), blue.to(device))
    light = torch.ones(len(surface.vertices), device=device)

    def centres(rotation):
        image = render_surface(surface, light, rotation, size=100, color=colors)
        seen = {}
        for name, other in (("first", 2), ("second", 0)):
            y, x = (
                (image[..., other] < 0.5).logical_and(image.sum(-1) > 0.4).nonzero().T
            )
            seen[name] = (y.float().mean().item(), x.float().mean().item(), len(y))
        return seen

    seen = centres(torch.eye(3))
    assert seen["first"][0] < seen["second"][0]  # smaller y is higher up
    assert seen["first"][1] < seen["second"][1]  # smaller x is further left
    # +90 degrees about z takes x to y and y to -x
    turned = centres(torch.tensor([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]))
    assert turned["first"][0] < turned["second"][0]
    assert turned["first"][1] > turned["second"][1]


@pytest.mark.parametrize("device", ["cpu", *GPUS])
def test_smaller_z_is_in_front(device):
    volume = balls(((8.0, 15.5, 15.5), 5.0), ((24.0, 15.5, 15.5), 5.0))
    surface = marching_cubes(volume.to(device), 0.0)
    near = surface.vertices[:, :1] < 16
    colors = torch.where(near, 1.0, 0.0).expand(-1, 3).contiguous()
    light = torch.ones(len(surface.vertices), device=device)
    image = render_surface(surface, light, size=51, color=colors, background=(0, 0, 0))
    assert (image[25, 25] > 0.9).all()


@pytest.mark.parametrize("device", ["cpu", *GPUS])
@pytest.mark.parametrize("n", [48, 49])
def test_pictures_at_scale_lie_over_projections(device, n):
    # four balls that no rotation takes to their mirror image, off the map's centre
    centres = torch.tensor([[14.0, 20, 30], [30, 18, 22], [24, 34, 24], [20, 26, 16]])
    radii = torch.tensor([6.0, 5, 4, 3])
    volume = balls(*zip(centres.tolist(), radii.tolist(), strict=True), n=n)
    tilt = torch.deg2rad(torch.tensor([-50.0, 0.0, 35.0]))
    c, s, zero, one = tilt.cos(), tilt.sin(), 0 * tilt, 0 * tilt + 1
    about_y = torch.stack([c, zero, -s, zero, one, zero, s, zero, c], -1).view(-1, 3, 3)
    in_plane = torch.tensor([[1.0, 0, 0], [0, 0.8, 0.6], [0, -0.6, 0.8]])
    particle = torch.linalg.qr(torch.tensor([[2.0, 1, 0], [-1, 1, 3], [1, 4, 1]]))[0]
    particle = particle * particle.det()
    poses = in_plane @ about_y @ particle

    def discs(size, scale):
        """What the balls cover, from their centres' projections about `n // 2`."""
        yx = ((centres - n // 2) @ poses.mT)[..., 1:] * scale + size // 2
        axis = torch.arange(size).float()
        pixels = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
        distance = (pixels - yx[:, :, None, None]).norm(dim=-1)
        return (distance < radii[:, None, None] * scale).any(1)

    surface = marching_cubes(volume.to(device), 0.0)
    light = torch.ones(len(surface.vertices), device=device)
    for size, scale in ((n, 1.0), (101, 2.0)):
        style = {"background": None, "outline": 0, "scale": scale}
        images = torch.stack(
            [render_surface(surface, light, pose, size, **style) for pose in poses]
        )
        drawn, expected = images[..., 3].cpu() > 0.5, discs(size, scale)
        # they differ only on the rim, and equally on all sides
        assert (drawn ^ expected).sum() < 0.03 * expected.sum()
        grid = torch.stack(torch.meshgrid(*[torch.arange(size)] * 2, indexing="ij"))
        for one, other in zip(drawn, expected, strict=True):
            offset = grid[:, one].float().mean(1) - grid[:, other].float().mean(1)
            assert offset.abs().max() < 0.25

    projection = project_3d_to_2d((volume > 0).float(), poses) > 1.5
    both, either = projection & discs(n, 1.0), projection | discs(n, 1.0)
    assert both.sum() > 0.9 * either.sum()


@pytest.mark.parametrize("device", GPUS)
@pytest.mark.parametrize("volume", [ONE, TWO])
def test_kernels_match_torch(device, volume):
    ours = render_map(volume.to(device), 0.0, size=100).cpu()
    reference = render_map(volume, 0.0, size=100)
    # depths that round differently may move the edge of a shadow by a pixel
    different = (ours - reference).abs().amax(-1) > 0.02
    assert different.float().mean() < 0.005


def scene(device):
    """Copies of `TWO` that overlap, stick out of the picture and lie outside it."""
    surface = marching_cubes(TWO.to(device), 0.0)
    q = torch.linalg.qr(torch.randn(5, 3, 3, generator=torch.manual_seed(1)))[0]
    rotations = q * torch.linalg.det(q)[:, None, None]
    positions = torch.tensor(
        [[90.0, 30, 40], [0, 38, 50.3], [-400, 3, 5], [20, 60.6, 80], [0, 500, 40]]
    )
    light = soft_light(surface)
    return surface, light, rotations, positions


@pytest.mark.parametrize("device", ["cpu", *GPUS])
def test_copies_match_pictures_laid_over_each_other(device, monkeypatch):
    surface, light, rotations, positions = scene(device)
    positions = positions.round()
    # more launches than one, for the same picture
    monkeypatch.setattr(raster, "TRIANGLES_PER_LAUNCH", 2 * len(surface.faces))
    picture = render_copies(surface, light, rotations, positions, (70, 100), 1.3)
    expected = torch.zeros(70, 100, 4)
    size, margin = 80, 80
    for i in (0, 3, 1, 2):  # from far to near
        alone = render_surface(
            surface, light, rotations[i], size, background=None, scale=1.3
        ).cpu()
        canvas = torch.zeros(70 + 2 * margin, 100 + 2 * margin, 4)
        y, x = (positions[i, 1:].int() + margin - size // 2).tolist()
        canvas[y : y + size, x : x + size] = alone
        alone = canvas[margin:-margin, margin:-margin]
        solid = torch.cat([alone[..., :3], torch.ones(70, 100, 1)], dim=-1)
        front, back = alone[..., 3:], expected[..., 3:]
        both = front + back * (1 - front)
        color = solid[..., :3] * front + expected[..., :3] * back * (1 - front)
        expected = torch.cat([color / both.clamp(min=1e-6), both], dim=-1)
    seen = [image[..., :3] * image[..., 3:] for image in (picture.cpu(), expected)]
    different = (seen[0] - seen[1]).abs().amax(-1) > 0.1
    assert (expected[..., 3] > 0.5).float().mean() > 0.15
    # at the rims, where laid over pictures let the ones behind shine through
    assert different.float().mean() < 0.002


@pytest.mark.parametrize("device", ["cpu", *GPUS])
def test_copies_are_placed_between_pixels(device):
    surface = marching_cubes(ONE.to(device), 0.0)
    light = torch.ones(len(surface.vertices), device=device)
    for position in ([0.0, 30.0, 40.0], [0.0, 30.3, 39.6]):
        opacity = render_copies(
            surface, light, torch.eye(3)[None], torch.tensor([position]), (60, 80),
            outline=0, supersample=8,
        )[..., 3].cpu()  # fmt: skip
        grid = torch.stack(
            torch.meshgrid(torch.arange(60), torch.arange(80), indexing="ij")
        )
        middle = (opacity * grid).sum((1, 2)) / opacity.sum()
        # the ball is half a voxel before the map's centre
        expected = torch.tensor(position[1:]) - 0.5
        assert (middle - expected).abs().max() < 0.02


@pytest.mark.parametrize("device", GPUS)
def test_copies_match_torch(device):
    ours, reference = (
        render_copies(*scene(place), (70, 100), 1.3).cpu() for place in (device, "cpu")
    )
    assert ((ours - reference).abs().amax(-1) > 0.02).float().mean() < 0.005


def test_copies_need_a_rotation_for_each_position():
    surface, light, rotations, positions = scene("cpu")
    with pytest.raises(ValueError, match="rotations"):
        render_copies(surface, light, rotations[:2], positions, (70, 100))
    none = render_copies(surface, light, rotations[:0], positions[:0], (70, 100))
    assert torch.equal(none, torch.zeros(70, 100, 4))


def test_outline_and_background():
    drawn = render_map(ONE, 0.0, size=100, background=(0.0, 1.0, 0.0))
    plain = render_map(ONE, 0.0, size=100, background=(0.0, 1.0, 0.0), outline=0)
    assert torch.equal(drawn[0, 0], torch.tensor([0.0, 1.0, 0.0]))
    assert (drawn.sum(-1) < 0.1).any() and not (plain.sum(-1) < 0.1).any()


def test_transparent_background():
    paper = torch.tensor([0.0, 1.0, 0.0])
    image = render_map(ONE, 0.0, size=100, background=None, color=(1, 0, 0))
    assert image.shape == (100, 100, 4)
    assert image[0, 0, 3] == 0 and image[50, 50, 3] == 1
    laid_over = paper + (image[..., :3] - paper) * image[..., 3:]
    # only the fading of the far half, behind the rim of the ball, may differ
    painted = render_map(ONE, 0.0, size=100, background=tuple(paper), color=(1, 0, 0))
    assert (laid_over - painted).abs().max() < 0.05


def test_empty_map():
    image = render_map(torch.zeros(8, 8, 8), 1.0, size=10)
    assert torch.equal(image, torch.ones(10, 10, 3))
    clear = render_map(torch.zeros(8, 8, 8), 1.0, size=10, background=None)
    assert torch.equal(clear, torch.zeros(10, 10, 4))
