"""Fast tests: tiling, slab/2.5D windows and test-time augmentation invariants.

Stand-in "networks" that return (a function of) their input make the expected
output of each pipeline known exactly.
"""

import pytest
import torch
from torch import nn

from torch_segment_tomogram import _ais, _centre, _tiled
from torch_segment_tomogram._inference import run_network
from torch_segment_tomogram._normalize import normalize_global_mad
from torch_segment_tomogram._registry import get_model_spec


class SlabIdentity(nn.Module):
    """Like ezm-3d: (N, 1, Y, X, Z) -> same shape; returns the input."""

    def forward(self, x):
        assert x.shape[1] == 1 and x.shape[-1] == 16 and x.shape[2] % 32 == 0
        return x.clone()


class CentreSlice(nn.Module):
    """Like ezm-2d: (N, 16, Y, X) -> (N, 1, Y, X); returns the centre slice."""

    def forward(self, x):
        assert x.shape[1] == 16
        return x[:, 8:9].clone()


class Identity3d(nn.Module):
    def forward(self, x):
        return x.clone()


class Pointwise(nn.Module):
    """A per-voxel nonlinearity (equivariant to any rotation/flip)."""

    def forward(self, x):
        return torch.sigmoid(x)


@pytest.mark.parametrize(("tile", "overlap"), [(64, 16), (96, 32), (512, 64)])
def test_infer_slab_reproduces_input(tile, overlap):
    vol = torch.randn(37, 70, 101)
    out = _ais.infer_slab(
        SlabIdentity(),
        vol,
        depth=16,
        stride=8,
        tile_size=tile,
        tile_overlap=overlap,
        batch_size=3,
    )
    torch.testing.assert_close(out, vol)


def test_infer_slab_every_slice_from_centre_of_one_slab():
    # model output = slab-relative z index; every slice must come from position 4..11
    class SlabPosition(nn.Module):
        def forward(self, x):
            return torch.arange(16.0).expand_as(x).clone()

    out = _ais.infer_slab(
        SlabPosition(),
        torch.zeros(30, 64, 64),
        depth=16,
        stride=8,
        tile_size=64,
        tile_overlap=16,
    )
    expected = torch.tensor([4 + (z % 8) for z in range(30)], dtype=torch.float32)
    torch.testing.assert_close(out[:, 10, 10], expected)


def test_infer_2p5d_reproduces_input():
    vol = torch.randn(21, 32, 64)
    torch.testing.assert_close(
        _ais.infer_2p5d(CentreSlice(), vol, depth=16, batch_size=4), vol
    )


@pytest.mark.parametrize("overlap", [0, 8, 32])
def test_infer_tiled_reproduces_input(overlap):
    vol = torch.randn(40, 70, 90)
    tile = (32, 48, 64)
    out = _tiled.infer_tiled(
        Identity3d(), vol, tile, [min(overlap, t // 3) for t in tile], batch_size=2
    )
    torch.testing.assert_close(out, vol)


@pytest.mark.parametrize("k", range(_tiled.MAX_TTA))
def test_tiled_tta_inverse(k):
    x = torch.randn(4, 6, 6)
    torch.testing.assert_close(_tiled.inverse_tta(_tiled.forward_tta(x, k), k), x)


def test_tiled_tta_transforms_distinct():
    x = torch.randn(4, 6, 6)
    outs = {
        tuple(_tiled.forward_tta(x, k).flatten().tolist())
        for k in range(_tiled.MAX_TTA)
    }
    assert len(outs) == _tiled.MAX_TTA


@pytest.mark.parametrize("tta", [1, 3, 8])
@pytest.mark.parametrize("slab", [True, False])
def test_predict_ais_equivariant_model(tta, slab):
    """Per-voxel model at the model pixel spacing: output = model(normalised input)."""

    class SlabSigmoid(SlabIdentity):
        def forward(self, x):
            return torch.sigmoid(x)

    class CentreSigmoid(CentreSlice):
        def forward(self, x):
            return torch.sigmoid(x[:, 8:9])

    vol = torch.randn(20, 50, 61) * 5 + 3
    model = SlabSigmoid() if slab else CentreSigmoid()
    out = _ais.predict_ais(
        model, vol, 10.0, 10.0, slab=slab, tta=tta, tile_size=64, tile_overlap=16
    )
    torch.testing.assert_close(out, torch.sigmoid(normalize_global_mad(vol)))


@pytest.mark.parametrize("tta", [1, 2, 16])
def test_predict_tiled_equivariant_model(tta):
    vol = torch.randn(20, 50, 61) * 5 + 3
    out = _tiled.predict_tiled(
        Pointwise(), vol, 10.0, 10.0, tta=tta, tile_size=(32, 48, 48), tile_overlap=8
    )
    torch.testing.assert_close(out, torch.sigmoid(normalize_global_mad(vol)))


@pytest.mark.parametrize(
    ("slab", "expected_inputs"),
    [
        # 20 slices in slabs of 16 at a stride of 8; one tile covers the plane
        (True, [(1, 1, 512, 512, 16)] * 3),
        # one call per slice; 100 and 122 pixels, padded by 64 to a multiple of 32
        (False, [(1, 16, 192, 192)] * 20),
    ],
)
def test_predict_ais_resamples_xy_only(slab, expected_inputs):
    seen = []

    def record(x):
        seen.append(tuple(x.shape))
        return torch.sigmoid(x if slab else x[:, 8:9])

    vol = torch.randn(20, 50, 61)
    out = _ais.predict_ais(record, vol, 20.0, 10.0, slab=slab, tta=1, tile_size=512)
    assert out.shape == vol.shape
    assert seen == expected_inputs


@pytest.mark.parametrize("slab", [True, False])
@pytest.mark.parametrize(
    ("pixel_spacing", "z_spacing", "n_slices"),
    [
        (20.0, 10.0, 80),
        (5.0, 10.0, 40),  # finer slices are kept
        (10.3, 10.0, 40),  # within 5%: not resampled, as Ais does in XY
        (20.0, None, 40),
    ],
)
def test_z_spacing_sets_the_slices_the_network_sees(
    slab, pixel_spacing, z_spacing, n_slices
):
    """A slab of density keeps its place in z, whatever the network's z spacing."""
    network = SlabIdentity() if slab else CentreSlice()
    seen = []

    def infer(*args, **kwargs):
        seen.append(args[1].shape[0])
        return real(*args, **kwargs)

    vol = torch.zeros(40, 32, 32)
    vol[8:20] = 1.0
    name = "infer_slab" if slab else "infer_2p5d"
    real = getattr(_ais, name)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_ais, name, infer)
        mp.setattr(_ais, "normalize_global_mad", lambda x: x)
        out = _ais.predict_ais(
            network,
            vol,
            pixel_spacing,
            pixel_spacing,
            slab=slab,
            tta=1,
            tile_size=64,
            tile_overlap=16,
            z_spacing=z_spacing,
        )
    assert seen == [n_slices]
    assert out.shape == vol.shape
    torch.testing.assert_close(out > 0.5, vol > 0.5)


def test_z_resampling_uses_native_normalisation(monkeypatch):
    shapes = []

    def record(x):
        shapes.append(tuple(x.shape))
        return normalize_global_mad(x)

    monkeypatch.setattr(_ais, "normalize_global_mad", record)
    vol = torch.randn(20, 32, 32)
    _ais.predict_ais(CentreSlice(), vol, 20.0, 20.0, slab=False, z_spacing=10.0)
    assert shapes == [(20, 32, 32)]


def test_int8_reinterpreted_as_uint8():
    vol8 = torch.randint(-128, 127, (20, 40, 40), dtype=torch.int8)
    a = _ais.predict_ais(
        Pointwise3dSlab(),
        vol8,
        10.0,
        10.0,
        slab=True,
        tta=1,
        tile_size=64,
        tile_overlap=16,
    )
    b = _ais.predict_ais(
        Pointwise3dSlab(),
        vol8.view(torch.uint8).float(),
        10.0,
        10.0,
        slab=True,
        tta=1,
        tile_size=64,
        tile_overlap=16,
    )
    torch.testing.assert_close(a, b)


class CentreSlab(nn.Module):
    """Like ezm-2d-centre: (N, 5, 640, 640) -> (N, 1, 640, 640); the centre slab."""

    def forward(self, x):
        assert x.shape[1:] == (5, 640, 640)
        return x[:, 2:3].clone()


@pytest.mark.parametrize("tta", [1, 3, 8])
def test_predict_centres_stitches_tiles(tta):
    """A tomogram constant along Z comes back as its contrast-stretched image."""
    image = torch.randn(700, 650)
    vol = image.expand(12, -1, -1)
    out = _centre.predict_centres(CentreSlab(), vol, 10.0, 10.0, tta=tta, batch_size=3)
    low, high = _centre.contrast_limits(vol)
    expected = ((image - low) / (high - low)).clamp(0, 1).expand(12, -1, -1)
    assert out.shape == vol.shape and out.dtype == torch.float32
    torch.testing.assert_close(out, expected, atol=1e-3, rtol=0)


def test_predict_centres_interpolates_between_slabs():
    """Slab centres are 3 nm apart; the slices between them are interpolated."""
    ramp = torch.arange(40.0)[:, None, None].expand(-1, 32, 48).clone()
    ramp[0], ramp[-1] = -1000.0, 1000.0  # keep the stretch off the ramp's ends
    out = _centre.predict_centres(CentreSlab(), ramp, 5.0, 10.0)
    assert out.shape == ramp.shape
    profile = out[:, 16, 24]
    steps = profile[8:30].diff()
    torch.testing.assert_close(steps, steps.mean().expand(21), atol=2e-3, rtol=0)
    assert steps.mean() > 0


def test_run_network_centre_pipeline_ignores_tile_options():
    vol = torch.randn(9, 40, 44)
    out = run_network(
        get_model_spec("flagellar_motor", "centre-2.5d"),
        vol,
        13.3,
        model=CentreSlab(),
        tta=2,
        tile_size=64,
        device="cpu",
    )
    assert out.shape == vol.shape and out.dtype == torch.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


class Pointwise3dSlab(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x)


def test_run_network_with_model_override():
    vol = torch.randn(18, 40, 44)
    out = run_network(
        get_model_spec("ribosome", "sv2-3d"),
        vol,
        10.0,
        model=Pointwise3dSlab(),
        tta=2,
        tile_size=64,
        tile_overlap=16,
        device="cpu",
    )
    assert out.shape == vol.shape and out.dtype == torch.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
@pytest.mark.parametrize(
    ("tile", "expected_tile"),
    [
        # the smaller MPS default, (96, 192, 192), capped at the padded volume
        (None, (96, 192, 96)),
        ((32, 48, 48), (32, 48, 48)),
    ],
)
def test_mps_waits_after_each_call_and_uses_smaller_tiles(
    monkeypatch, tile, expected_tile
):
    syncs, calls, tiles = [], [], []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: syncs.append(1))
    real = _tiled.infer_tiled

    def record(model, volume, tile_size, *args, **kwargs):
        tiles.append(tuple(tile_size))
        return real(model, volume, tile_size, *args, **kwargs)

    monkeypatch.setattr(_tiled, "infer_tiled", record)

    class Counting(Pointwise):
        def forward(self, x):
            calls.append(1)
            return super().forward(x)

    run_network(
        get_model_spec("ribosome", "sv3-3d"),
        torch.randn(70, 170, 40),  # padded to (128, 224, 96)
        10.0,
        tile_size=tile,
        tile_overlap=8,
        device="mps",
        model=Counting(),
    )
    assert len(calls) > 0 and len(syncs) == len(calls)
    assert set(tiles) == {expected_tile}
