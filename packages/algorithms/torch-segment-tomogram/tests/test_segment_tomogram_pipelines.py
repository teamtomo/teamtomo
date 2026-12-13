"""Fast tests: tiling, slab/2.5D windows and test-time augmentation invariants.

Stand-in "networks" that return (a function of) their input make the expected
output of each pipeline known exactly.
"""

import pytest
import torch
from torch import nn

from torch_segment_tomogram import _ais, _tiled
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


def test_predict_ais_resamples_xy_only():
    seen = []

    class Record(SlabIdentity):
        def forward(self, x):
            seen.append(x.shape)
            return torch.sigmoid(x)

    vol = torch.randn(20, 50, 61)
    out = _ais.predict_ais(Record(), vol, 20.0, 10.0, slab=True, tta=1, tile_size=512)
    assert out.shape == vol.shape
    # XY doubled and padded; Z untouched (slabs of 16)
    assert seen[0][-1] == 16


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


def _accelerator():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.skipif(_accelerator() is None, reason="no GPU")
@pytest.mark.parametrize("slab", [True, False])
def test_ais_pipeline_on_accelerator_matches_cpu(slab):
    """Resampling (incl. coordinates built in float64) must also run on GPU/MPS."""
    model = Pointwise3dSlab()
    vol = torch.randn(18, 40, 44)
    kwargs = {"slab": slab, "tta": 2, "tile_size": 64, "tile_overlap": 16}
    cpu = _ais.predict_ais(model, vol, 13.5, 10.0, **kwargs)
    gpu = _ais.predict_ais(model, vol.to(_accelerator()), 13.5, 10.0, **kwargs)
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(_accelerator() is None, reason="no GPU")
def test_tiled_pipeline_on_accelerator_matches_cpu():
    vol = torch.randn(18, 40, 44)
    kwargs = {"tta": 2, "tile_size": (32, 48, 48), "tile_overlap": 8}
    cpu = _tiled.predict_tiled(Pointwise(), vol, 7.0, 10.0, **kwargs)
    gpu = _tiled.predict_tiled(Pointwise(), vol.to(_accelerator()), 7.0, 10.0, **kwargs)
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
@pytest.mark.parametrize(
    ("variant", "tile", "expected_tile"),
    [("sv3-3d", None, (96, 192, 192)), ("sv3-3d", (32, 48, 48), (32, 48, 48))],
)
def test_mps_waits_after_each_call_and_uses_smaller_tiles(
    monkeypatch, variant, tile, expected_tile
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
        get_model_spec("ribosome", variant),
        torch.randn(12, 40, 40),
        10.0,
        tile_size=tile,
        tile_overlap=8,
        device="mps",
        model=Counting(),
    )
    assert len(calls) > 0 and len(syncs) == len(calls)
    # tiles are capped at the padded volume's size, (64, 96, 96) here
    assert tiles[0] == tuple(
        min(e, n) for e, n in zip(expected_tile, (64, 96, 96), strict=True)
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
@pytest.mark.parametrize(("variant", "model"), [("sv2-3d", Pointwise3dSlab())])
def test_mps_waits_after_each_sv2_call(monkeypatch, variant, model):
    syncs = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: syncs.append(1))
    calls = []
    model.register_forward_hook(lambda *_: calls.append(1))
    run_network(
        get_model_spec("ribosome", variant),
        torch.randn(18, 40, 44),
        10.0,
        tile_size=64,
        tile_overlap=16,
        device="mps",
        model=model,
    )
    assert len(calls) > 1 and len(syncs) == len(calls)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_waits_after_each_2p5d_call(monkeypatch):
    syncs, calls = [], []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: syncs.append(1))

    class Centre(nn.Module):
        def forward(self, x):
            calls.append(1)
            return torch.sigmoid(x[:, 8:9])

    run_network(
        get_model_spec("nucleus", "sv2-2.5d"),
        torch.randn(6, 40, 44),
        50.0,
        device="mps",
        model=Centre(),
    )
    assert len(calls) > 1 and len(syncs) == len(calls)
