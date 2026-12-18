"""Parity and edge-behaviour tests for the indexing-based integer crop.

`_grid_sample_crop_*` reproduce the previous `grid_sample(mode="nearest",
padding_mode="zeros")` implementation (CPU only: unsupported on MPS) and are kept
here only as a reference for parity checks.
"""

import importlib

import einops
import pytest
import torch
import torch.nn.functional as F
from torch_grid_utils import coordinate_grid, dft_center

from torch_subpixel_crop import subpixel_crop_2d, subpixel_crop_3d
from torch_subpixel_crop._integer_crop import (
    crop_integer_patches_2d,
    crop_integer_patches_3d,
)

# the package namespace shadows these modules with the functions of the same name
spc2d = importlib.import_module("torch_subpixel_crop.subpixel_crop_2d")
spc3d = importlib.import_module("torch_subpixel_crop.subpixel_crop_3d")

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


# --- reference: previous grid_sample implementation --------------------------
def _array_to_grid_sample(array_coordinates, array_shape):
    shape = torch.as_tensor(
        array_shape, dtype=array_coordinates.dtype, device=array_coordinates.device
    )
    grid = (array_coordinates / (0.5 * shape - 0.5)) - 1
    return torch.flip(grid, dims=(-1,))


def _grid_sample_crop_2d(images, integer_positions, sidelength):
    _, h, w = images.shape
    p = sidelength
    center = dft_center((p, p), rfft=False, fftshift=True, device=images.device)
    grid = coordinate_grid(image_shape=(p, p), center=center, device=images.device)
    grid = einops.rearrange(grid, "ph pw yx -> 1 1 ph pw yx")
    grid = grid + einops.rearrange(integer_positions, "n b yx -> n b 1 1 yx")
    grid = einops.rearrange(grid, "n b ph pw yx -> b n ph pw yx")
    grid = F.pad(grid, [1, 0], mode="constant", value=0)
    patches = F.grid_sample(
        input=einops.rearrange(images, "b h w -> b 1 1 h w"),
        grid=_array_to_grid_sample(grid, array_shape=(0, h, w)),
        mode="nearest",
        padding_mode="zeros",
        align_corners=True,
    )
    return einops.rearrange(patches, "b 1 n ph pw -> n b ph pw")


def _grid_sample_crop_3d(image, integer_positions, sidelength):
    d, h, w = image.shape
    b = integer_positions.shape[0]
    p = sidelength
    center = dft_center((p, p, p), rfft=False, fftshift=True, device=image.device)
    grid = coordinate_grid(image_shape=(p, p, p), center=center, device=image.device)
    grid = grid + einops.rearrange(integer_positions, "b zyx -> b 1 1 1 zyx")
    patches = F.grid_sample(
        input=einops.repeat(image, "d h w -> b 1 d h w", b=b),
        grid=_array_to_grid_sample(grid, array_shape=(d, h, w)),
        mode="nearest",
        padding_mode="zeros",
        align_corners=True,
    )
    return einops.rearrange(patches, "b 1 d h w -> b d h w")


def _reference(monkeypatch, fn, **kwargs):
    """Run the public function with the old grid_sample crop swapped in."""
    with monkeypatch.context() as m:
        m.setattr(spc2d, "crop_integer_patches_2d", _grid_sample_crop_2d)
        m.setattr(spc3d, "crop_integer_patches_3d", _grid_sample_crop_3d)
        return fn(**kwargs)


def _positions(shape, extent, generator):
    """Positions spanning well beyond the image, plus exact .5 ties."""
    extent = torch.as_tensor(extent, dtype=torch.float32)
    pos = torch.rand(*shape, generator=generator) * (extent + 40) - 20
    pos.view(-1, pos.shape[-1])[::5] = (
        torch.round(pos.view(-1, pos.shape[-1])[::5]) + 0.5
    )
    return pos


# --- bitwise parity of the integer crop (CPU) ---------------------------------
@pytest.mark.parametrize("sidelength", [1, 2, 7, 8, 32, 33])
@pytest.mark.parametrize("image_shape", [(1, 30, 30), (3, 17, 24)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_integer_crop_2d_matches_grid_sample(sidelength, image_shape, dtype):
    g = torch.Generator().manual_seed(0)
    images = torch.randn(image_shape, generator=g, dtype=dtype)
    pos = _positions((5, image_shape[0], 2), image_shape[-2:], g).to(dtype)
    integer_positions = torch.round(pos)
    new = crop_integer_patches_2d(images, integer_positions, sidelength)
    old = _grid_sample_crop_2d(images, integer_positions, sidelength)
    assert new.dtype == old.dtype
    assert torch.equal(new, old)


@pytest.mark.parametrize("sidelength", [1, 2, 7, 8, 16, 17])
@pytest.mark.parametrize("image_shape", [(20, 20, 20), (9, 14, 23)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_integer_crop_3d_matches_grid_sample(sidelength, image_shape, dtype):
    g = torch.Generator().manual_seed(1)
    image = torch.randn(image_shape, generator=g, dtype=dtype)
    pos = _positions((12, 3), image_shape, g).to(dtype)
    integer_positions = torch.round(pos)
    new = crop_integer_patches_3d(image, integer_positions, sidelength)
    old = _grid_sample_crop_3d(image, integer_positions, sidelength)
    assert new.dtype == old.dtype
    assert torch.equal(new, old)


# --- end-to-end parity of the public API (CPU) --------------------------------
# The integer crops are bitwise equal (above), but the old crop was a permuted,
# non-contiguous view while the new one is contiguous. FFT backends (pocketfft on
# x86) may round differently depending on memory layout, so after the Fourier
# shift we compare to float tolerance rather than bitwise.
@pytest.mark.parametrize("sidelength", [7, 8])
@pytest.mark.parametrize(
    "return_rfft,decenter", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    "image_shape,pos_shape",
    [
        ((30, 30), (2,)),
        ((30, 30), (4, 2)),
        ((3, 25, 31), (3, 2)),
        ((3, 25, 31), (2, 4, 3, 2)),
    ],
)
@pytest.mark.parametrize("pos_dtype", [torch.float32, torch.float16, torch.int64])
@pytest.mark.parametrize("use_mask", [False, True])
def test_subpixel_crop_2d_matches_grid_sample(
    monkeypatch,
    sidelength,
    return_rfft,
    decenter,
    image_shape,
    pos_shape,
    pos_dtype,
    use_mask,
):
    g = torch.Generator().manual_seed(2)
    image = torch.randn(image_shape, generator=g)
    positions = _positions(pos_shape, image_shape[-2:], g).to(pos_dtype)
    mask = torch.rand((sidelength, sidelength), generator=g) if use_mask else None
    kwargs = {
        "image": image,
        "positions": positions,
        "sidelength": sidelength,
        "mask": mask,
        "return_rfft": return_rfft,
        "decenter": decenter,
    }
    new = subpixel_crop_2d(**kwargs)
    old = _reference(monkeypatch, subpixel_crop_2d, **kwargs)
    assert new.shape == old.shape and new.dtype == old.dtype
    torch.testing.assert_close(new, old, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("sidelength", [7, 8])
@pytest.mark.parametrize(
    "return_rfft,decenter", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("pos_shape", [(3,), (5, 3), (2, 3, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_subpixel_crop_3d_matches_grid_sample(
    monkeypatch, sidelength, return_rfft, decenter, pos_shape, dtype
):
    g = torch.Generator().manual_seed(3)
    image = torch.randn((14, 19, 23), generator=g, dtype=dtype)
    positions = _positions(pos_shape, image.shape, g).to(dtype)
    kwargs = {
        "image": image,
        "positions": positions,
        "sidelength": sidelength,
        "return_rfft": return_rfft,
        "decenter": decenter,
    }
    new = subpixel_crop_3d(**kwargs)
    old = _reference(monkeypatch, subpixel_crop_3d, **kwargs)
    assert new.shape == old.shape and new.dtype == old.dtype
    torch.testing.assert_close(new, old, rtol=1e-6, atol=1e-6)


def test_image_gradients_match_grid_sample(monkeypatch):
    g = torch.Generator().manual_seed(4)
    weights = torch.randn((4, 2, 9, 9), generator=g)
    positions = _positions((4, 2, 2), (20, 20), g).requires_grad_(True)
    grads = []
    for ref in (False, True):
        image = torch.randn((2, 20, 20), generator=torch.Generator().manual_seed(5))
        image.requires_grad_(True)
        positions.grad = None
        kwargs = {"image": image, "positions": positions, "sidelength": 9}
        out = (
            _reference(monkeypatch, subpixel_crop_2d, **kwargs)
            if ref
            else subpixel_crop_2d(**kwargs)
        )
        (out * weights).sum().backward()
        grads.append((image.grad.clone(), positions.grad.clone()))
    (img_new, pos_new), (img_old, pos_old) = grads
    assert img_new.abs().sum() > 0 and pos_new.abs().sum() > 0
    torch.testing.assert_close(img_new, img_old)
    torch.testing.assert_close(pos_new, pos_old)


# --- edge behaviour and device support ----------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_integer_crop_2d_zero_fills_outside_image(device):
    image = torch.arange(1, 26, dtype=torch.float32, device=device).reshape(1, 5, 5)
    # center at the top-left corner, patch extends 2 pixels beyond the image
    patches = crop_integer_patches_2d(
        image, torch.tensor([[[0.0, 0.0]]], device=device), sidelength=5
    )
    expected = torch.zeros((5, 5))
    expected[2:, 2:] = torch.arange(1, 26, dtype=torch.float32).reshape(5, 5)[:3, :3]
    assert torch.equal(patches[0, 0].cpu(), expected)
    # entirely outside the image
    far = crop_integer_patches_2d(
        image, torch.tensor([[[-10.0, 40.0]]], device=device), sidelength=4
    )
    assert torch.equal(far.cpu(), torch.zeros((1, 1, 4, 4)))


@pytest.mark.parametrize("device", DEVICES)
def test_integer_crop_3d_zero_fills_outside_volume(device):
    image = torch.arange(1, 65, dtype=torch.float32, device=device).reshape(4, 4, 4)
    patches = crop_integer_patches_3d(
        image, torch.tensor([[3.0, 0.0, 3.0]], device=device), sidelength=4
    )
    expected = torch.zeros((4, 4, 4))
    # center index 2 -> rows [z-2, z+1]
    expected[:3, 2:, :3] = image.cpu()[1:4, 0:2, 1:4]
    assert torch.equal(patches[0].cpu(), expected)


# torch's MPS rfftn emits this deprecation warning on every call (torch 2.10)
@pytest.mark.filterwarnings("ignore:An output with one or more elements was resized")
@pytest.mark.parametrize("device", DEVICES)
def test_subpixel_crop_runs_on_device(device):
    """Regression for #69: grid_sampler_3d (nearest) is unsupported on MPS."""
    image_2d = torch.randn((2, 32, 32), device=device, requires_grad=True)
    positions_2d = torch.tensor([[[3.3, 30.7], [16.0, 16.5]]], device=device)
    out = subpixel_crop_2d(image_2d, positions_2d, sidelength=8)
    assert out.shape == (1, 2, 8, 8) and out.device.type == device
    out.abs().sum().backward()
    assert image_2d.grad is not None

    image_3d = torch.randn((16, 16, 16), device=device)
    positions_3d = torch.tensor([[8.2, 0.4, 15.9]], device=device)
    out = subpixel_crop_3d(image_3d, positions_3d, sidelength=6, return_rfft=True)
    assert out.shape == (1, 6, 6, 4) and out.device.type == device

    cpu_out = subpixel_crop_3d(
        image_3d.cpu(), positions_3d.cpu(), sidelength=6, return_rfft=True
    )
    torch.testing.assert_close(out.cpu(), cpu_out, atol=1e-4, rtol=1e-4)
