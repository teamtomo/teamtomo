import importlib

import pytest
import torch
from teamtomo_mojo_utils.testing import MojoDevices

from teamtomo_render_map import Surface, marching_cubes, remove_dust
from teamtomo_render_map._kernels import KERNELS

MOJO = MojoDevices(lambda kind: None if kind == "cpu" else KERNELS.load_error(kind))
GPUS = [MOJO.param("mps"), MOJO.param("cuda")]


def ball(shape=(24, 28, 32), centre=(11.3, 13.1, 15.2), radius=8.0):
    """Signed distance to a sphere, positive inside."""
    grid = torch.stack(
        torch.meshgrid(*(torch.arange(n) for n in shape), indexing="ij"), dim=-1
    )
    return radius - (grid - torch.tensor(centre)).norm(dim=-1)


def noise(shape=(17, 20, 23)):
    return torch.randn(shape, generator=torch.Generator().manual_seed(0))


def edges(surface):
    """Directed edges `(3 f, 2)` of the triangles."""
    f = surface.faces.long().cpu()
    return torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])


@pytest.mark.parametrize("device", ["cpu", *GPUS])
def test_ball(device):
    centre, radius = torch.tensor([11.3, 13.1, 15.2]), 8.0
    surface = marching_cubes(ball().to(device), 0.0)
    offset = surface.vertices.cpu() - centre
    assert (offset.norm(dim=-1) - radius).abs().max() < 0.05
    outward = offset / offset.norm(dim=-1, keepdim=True)
    assert ((surface.normals.cpu() * outward).sum(-1) > 0.99).all()

    a, b, c = offset[surface.faces.long().cpu()].flip(-1).unbind(1)  # xyz
    volume = (a * torch.linalg.cross(b, c)).sum() / 6  # positive if faces look outward
    assert volume == pytest.approx(4 / 3 * torch.pi * radius**3, rel=0.02)


@pytest.mark.parametrize("device", ["cpu", *GPUS])
def test_noise_gives_a_closed_surface(device):
    volume = noise()
    for dim in range(3):  # below the level at the faces, so that nothing leaves the map
        volume.index_fill_(dim, torch.tensor([0, volume.shape[dim] - 1]), -5.0)
    surface = marching_cubes(volume.to(device), 0.1)
    n = len(surface.vertices)
    there, back = edges(surface).T, edges(surface).flip(-1).T
    there, back = there[0] * n + there[1], back[0] * n + back[1]
    assert len(there.unique()) == len(there)
    assert torch.equal(there.sort().values, back.sort().values)
    assert torch.equal(there.unique() // n % n, there.unique() // n)


@pytest.mark.parametrize("device", GPUS)
@pytest.mark.parametrize("volume", [ball(), noise(), noise((2, 2, 300))])
def test_kernels_match_torch(device, volume):
    ours, reference = (
        marching_cubes(volume.to(device), 0.1),
        marching_cubes(volume, 0.1),
    )
    torch.testing.assert_close(ours.vertices.cpu(), reference.vertices)
    torch.testing.assert_close(
        ours.normals.cpu(), reference.normals, atol=1e-4, rtol=1e-4
    )
    assert torch.equal(ours.faces.cpu(), reference.faces)


@pytest.mark.parametrize("device", ["cpu", *GPUS])
def test_nothing_above_the_level(device):
    surface = marching_cubes(torch.zeros(4, 5, 6, device=device), 1.0)
    assert surface.vertices.shape == surface.normals.shape == (0, 3)
    assert surface.faces.shape == (0, 3)


def test_kernel_that_reads_zeros_is_an_error(monkeypatch):
    # the package's `marching_cubes` attribute is the function, not the module
    module = importlib.import_module("teamtomo_render_map.marching_cubes")
    monkeypatch.setattr(module, "use_mojo", lambda device: True)
    monkeypatch.setattr(module, "launch", lambda *args: args[-1].zero_())
    with pytest.raises(RuntimeError, match="found no surface"):
        marching_cubes(ball(), 0.0)


def test_rejects_a_stack_of_maps():
    with pytest.raises(ValueError, match="expected a"):
        marching_cubes(torch.zeros(2, 4, 4, 4), 0.0)


@pytest.mark.parametrize("device", ["cpu", *GPUS])
def test_remove_dust(device):
    large, small = ball(), ball(centre=(20.0, 24.0, 28.0), radius=2.0)
    expected = marching_cubes(large, 0.0)
    both = marching_cubes(torch.maximum(large, small).to(device), 0.0)
    kept = remove_dust(both, 6.0)
    assert isinstance(kept, Surface)
    assert len(both.vertices) > len(kept.vertices) == len(expected.vertices)
    torch.testing.assert_close(kept.vertices.cpu(), expected.vertices)
    assert torch.equal(kept.faces.cpu(), expected.faces)
