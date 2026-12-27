import pytest
import torch
from teamtomo_mojo_utils.testing import MojoDevices

from torch_render_map import marching_cubes, render_map, render_surface, soft_light
from torch_render_map._kernels import KERNELS

MOJO = MojoDevices(lambda kind: None if kind == "cpu" else KERNELS.load_error(kind))
GPUS = [MOJO.param("mps"), MOJO.param("cuda")]


def balls(*spheres, n=32):
    """Union of `(centre, radius)` spheres as a signed distance, positive inside."""
    axis = torch.arange(n)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
    each = [r - (grid - torch.tensor(c)).norm(dim=-1) for c, r in spheres]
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


@pytest.mark.parametrize("device", GPUS)
@pytest.mark.parametrize("volume", [ONE, TWO])
def test_kernels_match_torch(device, volume):
    ours = render_map(volume.to(device), 0.0, size=100).cpu()
    reference = render_map(volume, 0.0, size=100)
    # depths that round differently may move the edge of a shadow by a pixel
    different = (ours - reference).abs().amax(-1) > 0.02
    assert different.float().mean() < 0.005


def test_outline_and_background():
    drawn = render_map(ONE, 0.0, size=100, background=(0.0, 1.0, 0.0))
    plain = render_map(ONE, 0.0, size=100, background=(0.0, 1.0, 0.0), outline=0)
    assert torch.equal(drawn[0, 0], torch.tensor([0.0, 1.0, 0.0]))
    assert (drawn.sum(-1) < 0.1).any() and not (plain.sum(-1) < 0.1).any()


def test_empty_map():
    image = render_map(torch.zeros(8, 8, 8), 1.0, size=10)
    assert torch.equal(image, torch.ones(10, 10, 3))
