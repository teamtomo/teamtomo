"""The Mojo decoder against the reference (tifffile + imagecodecs), bit for bit.

Synthetic movies of every compression variant, written by the encoder in
``eerfile.testing``, so that these tests need no download. The slow test
against a real movie is ``test_real_movie.py``.
"""

from __future__ import annotations

import functools
import io
import threading
import time

import numpy as np
import pytest
import tifffile
import torch
from eerfile_test_data import (
    VARIANTS,
    assert_same_values,
    make_movie,
    render_frame_groups,
    render_groups,
)
from teamtomo_mojo_utils.testing import MojoDevices

import eerfile
from eerfile import _io, _mojo_backend, _render, _tiff
from eerfile._mojo_backend import _ops, load_error
from eerfile._tiff import read_layout
from eerfile.testing import FrameEvents, render_events, write_eer

MOJO = MojoDevices(load_error)
DEVICES = [MOJO.param("cpu"), MOJO.param("cuda"), MOJO.param("mps")]
FACTORS = (1, 2, 4, 8)


def reference_frames(path, factor: int = 1) -> np.ndarray:
    """All frames decoded by tifffile + imagecodecs, ``(n, h, w)`` int64."""
    with tifffile.TiffFile(path, superres=factor.bit_length() - 1) as tif:
        a = tif.asarray()
    return a.reshape(-1, *a.shape[-2:]).astype(np.int64)


def reference_groups(path, k: int, factor: int = 1, start=0, stop=None) -> np.ndarray:
    a = reference_frames(path, factor)[start:stop]
    n = len(a) // k
    return a[: n * k].reshape(n, k, *a.shape[1:]).sum(axis=1)


@functools.lru_cache(maxsize=4)
def cached_reference_groups(path, k: int, factor: int) -> np.ndarray:
    """``reference_groups`` of a fixture's movie, which no test rewrites."""
    return reference_groups(path, k, factor)


def max_factor(path) -> int:
    layout = read_layout(path)
    return 2 ** max(layout.horzbits, layout.vertbits)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_encoder_is_the_inverse_of_the_reference_decoder(variant, tmp_path):
    path, frames = make_movie(tmp_path / "m.eer", variant)
    hb = VARIANTS[variant].get("horzbits", 2)
    vb = VARIANTS[variant].get("vertbits", 2)
    for level in range(min(hb, vb) + 1):
        expected = render_events(frames, 24, 96, 2**level, hb, vb)
        np.testing.assert_array_equal(reference_frames(path, 2**level), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("k", [1, 3])
def test_groups_match_reference(movie, device, factor, k, monkeypatch):
    """A CPU output is decoded on the CPU, a GPU output on the GPU."""
    _check_groups(movie, device, factor, k, monkeypatch, on_gpu=device != "cpu")


@pytest.mark.parametrize("device", DEVICES[1:])
@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("k", [1, 3])
def test_gpu_groups_decoded_on_the_cpu(movie, device, factor, k, monkeypatch):
    """A GPU output is decoded on the CPU if the GPU kernels can't run."""
    monkeypatch.setattr(_render, "_gpu_usable", lambda name: False)
    _check_groups(movie, device, factor, k, monkeypatch, on_gpu=False)


def _check_groups(movie, device, factor, k, monkeypatch, on_gpu):
    if factor > max_factor(movie):
        pytest.skip("beyond the sub-pixel resolution of the file")
    launched = []
    render_gpu = _ops.render_gpu
    monkeypatch.setattr(
        _ops, "render_gpu", lambda *a: (launched.append(1), render_gpu(*a))
    )
    got = render_groups(
        movie,
        k,
        super_resolution=factor,
        dtype=torch.int32,
        device=device,
        backend="mojo",
    )
    assert got.device.type == device
    assert bool(launched) == on_gpu
    assert_same_values(got, cached_reference_groups(movie, k, factor))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype",
    [torch.uint8, torch.int16, torch.uint16, torch.int32, torch.float16, torch.float32],
)
def test_output_dtypes(movie, device, dtype):
    if device != "cpu" and dtype == torch.uint16:
        pytest.skip("torch has no uint16 on GPUs")
    expected = reference_groups(movie, 2, 2)
    got = render_groups(
        movie, 2, super_resolution=2, dtype=dtype, device=device, backend="mojo"
    )
    assert got.dtype == dtype
    np.testing.assert_array_equal(got.cpu().to(torch.int64).numpy(), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("band", [1, 5, 32, 96, 200, 10_000])
def test_band_boundaries(movie, device, band, monkeypatch):
    """Bands of any size (checkpoints in the middle of runs, of rows, ...)."""
    # the CPU kernel's bands are whole sensor rows
    monkeypatch.setattr(
        _ops,
        "cpu_band_pixels",
        lambda width, factors: max(1, band // width) * width * factors[0] * factors[1],
    )
    monkeypatch.setattr(_ops, "gpu_band_pixels", lambda factors: band)
    for factor in (1, 4):
        if factor > max_factor(movie):
            continue
        got = render_groups(
            movie,
            2,
            super_resolution=factor,
            dtype=torch.int32,
            device=device,
            backend="mojo",
        )
        np.testing.assert_array_equal(
            got.cpu().numpy(), reference_groups(movie, 2, factor)
        )


# -- frames long enough for the CPU kernel's lanes (several decoded in lockstep)


@pytest.fixture(scope="module", params=list(VARIANTS))
def long_movie(request, tmp_path_factory):
    """41 frames of 64 x 512 pixels, of very different lengths."""
    doses = tuple(np.random.default_rng(1).permutation(np.geomspace(1e-4, 1, 40)))
    path = tmp_path_factory.mktemp("eer") / f"{request.param}.eer"
    return make_movie(path, request.param, 64, 512, doses=(*doses, 0.0))[0]


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("rows", [1, 3, 64])
@pytest.mark.parametrize("k", [1, 2, 7, 41])
def test_lanes_match_reference(long_movie, k, rows, threads, monkeypatch):
    """Lanes that finish at different times, take other frames, and idle."""
    monkeypatch.setattr(
        _ops,
        "cpu_band_pixels",
        lambda width, factors: rows * width * factors[0] * factors[1],
    )
    for factor in (1, 2, 4):
        if factor > max_factor(long_movie):
            continue
        expected = cached_reference_groups(long_movie, k, factor)
        for dtype in (torch.int32, torch.uint8):
            got = render_groups(
                long_movie,
                k,
                super_resolution=factor,
                dtype=dtype,
                batch_size=None,
                backend="mojo",
                threads=threads,
            )
            assert_same_values(got, expected)


@pytest.mark.parametrize("tail", [b"", b"\0\0", b"\xab\xcd\xef\x01"])
def test_lanes_unterminated_streams(tmp_path, tail):
    path, _ = make_movie(
        tmp_path / "m.eer",
        "65001",
        64,
        512,
        doses=(0.02, 0.3, 0.001, 0.05) * 4,
        terminate=False,
        tail=tail,
    )
    try:
        reference_frames(path)
    except Exception:  # runs past the end: corrupt for both (ImcdError)
        with pytest.raises(_ops.DecodeError):
            render_groups(path, 1, backend="mojo", threads=1)
        return
    for k in (1, 16):
        got = render_groups(path, k, dtype=torch.int32, backend="mojo", threads=1)
        np.testing.assert_array_equal(got.numpy(), reference_groups(path, k))


@pytest.mark.parametrize(
    ("k", "dtype"),
    [
        (256, torch.uint8),
        (255, torch.int16),
        (256, torch.uint16),
        (600, torch.int32),
        (600, torch.float32),
    ],
)
def test_more_frames_than_8_bit_counts_hold(tmp_path, k, dtype):
    """Every frame hits every pixel: counts reach ``k`` (and wrap as uint8)."""
    path, frames = make_movie(tmp_path / "m.eer", "65001", 16, 64, doses=(1.0,))
    write_eer(path, frames * k, 16, 64)
    got = render_groups(path, k, dtype=dtype, backend="mojo")
    expected = torch.from_numpy(reference_groups(path, k)).to(dtype)
    assert torch.equal(got, expected)


def test_decoding_writes_inside_its_output_only(tmp_path):
    """Lanes without a frame left idle on a stream of their own."""
    path, _ = make_movie(tmp_path / "m.eer", "65001", 64, 512, doses=(0.01,) * 7)
    for dtype in (torch.uint8, torch.float32):
        for factor in (1, 4):
            shape = (1, 64 * factor, 512 * factor)
            n = int(np.prod(shape))
            memory = torch.full((n + 8192,), 77, dtype=dtype)
            out = memory[4096 : 4096 + n].reshape(shape)
            for _ in eerfile.render_groups(
                path, 7, super_resolution=factor, dtype=dtype, backend="mojo", out=out
            ):
                pass
            assert (memory[:4096] == 77).all()
            assert (memory[4096 + n :] == 77).all()
            np.testing.assert_array_equal(
                out.to(torch.int64).numpy(), reference_groups(path, 7, factor)
            )


@pytest.mark.parametrize("device", DEVICES)
def test_grouping_is_the_sum_of_frames(movie, device):
    frames = render_groups(movie, 1, super_resolution=2, device=device)
    groups = render_groups(movie, 4, super_resolution=2, device=device)
    torch.testing.assert_close(
        groups, frames[:8].reshape(2, 4, *frames.shape[1:]).sum(1)
    )


def test_frame_range_and_incomplete_groups(movie):
    expected = reference_frames(movie)[1:8]
    got = render_groups(
        movie, 3, start=1, stop=8, drop_incomplete=False, dtype=torch.int32
    )
    assert got.shape[0] == 3
    np.testing.assert_array_equal(
        got[:2].numpy(), expected[:6].reshape(2, 3, 24, 96).sum(1)
    )
    np.testing.assert_array_equal(got[2].numpy(), expected[6])
    assert render_groups(movie, 3, start=1, stop=8).shape[0] == 2


@pytest.mark.parametrize("device", DEVICES)
def test_explicit_groups(movie, device):
    groups = [[7, 0, 3], [], [5]]
    got = render_frame_groups(
        movie, groups, super_resolution=2, dtype=torch.int32, device=device
    )
    frames = reference_frames(movie, 2)
    for g, idx in enumerate(groups):
        expected = frames[idx].sum(axis=0) if idx else np.zeros(frames.shape[1:])
        np.testing.assert_array_equal(got[g].cpu().numpy(), expected)


# -- streaming: groups rendered batch_size at a time ---------------------------


def full_stack(path, k, **kwargs) -> torch.Tensor:
    """Every group of ``k`` frames in one launch (as ``render`` gets them)."""
    layout = read_layout(path)
    offsets = _render.group_offsets(layout.n_frames, k, drop_incomplete=False)
    frames = np.arange(offsets[-1], dtype=np.int64)
    return _render.render_groups_from_layout(layout, frames, offsets, **kwargs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch_size", [1, 2, 3, None])
@pytest.mark.parametrize("dtype", [torch.int32, torch.float16, torch.uint8])
def test_stream_matches_full_stack(movie, device, batch_size, dtype):
    """Whatever the batch size, the groups are the full stack's, bit for bit."""
    expected = full_stack(movie, 3, factor=2, dtype=dtype, device=device)
    groups = eerfile.render_groups(
        movie,
        3,
        super_resolution=2,
        drop_incomplete=False,
        batch_size=batch_size,
        dtype=dtype,
        device=device,
    )
    assert len(groups) == 3 and groups.shape == tuple(expected.shape)
    got = list(groups)
    assert len(got) == 3
    for g, group in enumerate(got):
        assert group.shape == expected.shape[1:] and group.dtype == dtype
        assert group.device.type == device
        assert torch.equal(group, expected[g])
    np.testing.assert_array_equal(
        torch.stack(got).cpu().to(torch.int64).numpy(),
        _reference_groups_incomplete(movie, 3, 2),
    )


def _reference_groups_incomplete(path, k, factor):
    a = reference_frames(path, factor)
    return np.stack([a[i : i + k].sum(axis=0) for i in range(0, len(a), k)])


@pytest.mark.parametrize("batch_size", [1, 3])
def test_yielded_groups_stay_valid(movie, batch_size):
    """A group kept past later launches still holds its own values: no launch
    renders into memory of a group that is held."""
    expected = full_stack(movie, 1, dtype=torch.int32)
    groups = eerfile.render_groups(movie, 1, batch_size=batch_size, dtype=torch.int32)
    kept = list(groups)
    for g, group in enumerate(kept):
        assert torch.equal(group, expected[g])
    storage = [group.untyped_storage().data_ptr() for group in kept]
    for g in range(len(kept)):
        for h in range(len(kept)):
            same_launch = g // batch_size == h // batch_size
            assert (storage[g] == storage[h]) == same_launch


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8, torch.float16])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_memory_of_groups_that_are_gone_is_used_again(movie, batch_size, dtype):
    """Two launches' memory is enough for a loop that keeps no group."""
    if load_error("cpu") is not None:
        pytest.skip("needs the Mojo CPU kernels")
    expected = full_stack(movie, 1, dtype=dtype)
    groups = eerfile.render_groups(movie, 1, batch_size=batch_size, dtype=dtype)
    memory = set()
    for g, group in enumerate(groups):
        assert torch.equal(group, expected[g])
        memory.add(group.untyped_storage().data_ptr())
        group.fill_(7)  # what is left there doesn't matter
    assert len(memory) == 2


@pytest.mark.parametrize("keep", [lambda g: g[3:5], lambda g: g.numpy()[::2]])
def test_memory_of_any_view_is_not_used_again(movie, keep):
    """Of every other group a part is kept, as a tensor or a numpy array."""
    expected = full_stack(movie, 1, dtype=torch.int32)
    kept = {}
    groups = eerfile.render_groups(movie, 1, batch_size=1, dtype=torch.int32)
    for g, group in enumerate(groups):
        if g % 2 == 0:
            kept[g] = keep(group)
    del group
    for g, part in kept.items():
        np.testing.assert_array_equal(part, keep(expected[g]))


@pytest.mark.parametrize("frames_per_group, batch_size", [(1, 8), (8, 4), (40, 2)])
def test_automatic_batch_size(tmp_path, frames_per_group, batch_size):
    """About 32 frames on the CPU, in 2 to 8 groups; 8 groups for the reference."""
    if load_error("cpu") is not None:
        pytest.skip("needs the Mojo CPU kernels")
    path, _ = make_movie(tmp_path / "m.eer", "65001", doses=(0.01,) * 80)
    groups = eerfile.render_groups(path, frames_per_group)
    assert groups._batch_size == batch_size
    groups = eerfile.render_groups(path, frames_per_group, backend="reference")
    assert groups._batch_size == 8


def test_stream_resolves_backend_and_arguments_at_the_call(movie, monkeypatch):
    expected = full_stack(movie, 2, dtype=torch.int32)
    with eerfile.use_backend("reference"):
        groups = eerfile.render_groups(movie, 2, dtype=torch.int32)

    def no_mojo(*args, **kwargs):
        raise AssertionError("the Mojo decoder ran")

    monkeypatch.setattr(_render, "_render_on_cpu", no_mojo)
    assert torch.equal(torch.stack(list(groups)), expected)
    with pytest.raises(ValueError, match="batch_size"):
        eerfile.render_groups(movie, 2, batch_size=0)
    with pytest.raises(ValueError, match="super_resolution"):
        eerfile.render_groups(movie, 2, super_resolution=3)  # before any next()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch_size", [1, 3, None])
@pytest.mark.parametrize("dtype", [torch.int32, torch.float32, torch.float16])
def test_out_fills_the_whole_stack(movie, device, batch_size, dtype):
    """With ``out``, each launch renders into its slice of ``out`` and the
    iterator yields views of it: ``out`` ends up the stacked result."""
    kwargs = {
        "super_resolution": 2,
        "drop_incomplete": False,
        "batch_size": batch_size,
        "dtype": dtype,
        "device": device,
    }
    expected = render_groups(movie, 3, **kwargs)
    out = torch.full(expected.shape, 7, dtype=dtype, device=device)
    base = out.untyped_storage().data_ptr()
    groups = eerfile.render_groups(movie, 3, out=out, **kwargs)
    assert groups.shape == tuple(out.shape)
    for g, group in enumerate(groups):
        assert group.untyped_storage().data_ptr() == base  # a view of out
        assert torch.equal(group, expected[g])  # filled when yielded
    assert torch.equal(out, expected)


def test_render_frame_groups_out(movie):
    groups = [[7, 0, 3], [], [5]]
    expected = render_frame_groups(movie, groups, dtype=torch.int32)
    out = torch.full(expected.shape, 7, dtype=torch.int32)
    for _ in eerfile.render_frame_groups(movie, groups, dtype=torch.int32, out=out):
        pass
    assert torch.equal(out, expected)


def test_out_is_checked_at_the_call(movie):
    shape = eerfile.render_groups(movie, 2).shape  # (4, 24, 96), float32
    bad = {
        "shape": torch.empty(shape[0] + 1, *shape[1:]),
        "dtype": torch.empty(shape, dtype=torch.int32),
        "device": torch.empty(shape, device="meta"),
        "not contiguous": torch.empty(shape[::-1]).permute(2, 1, 0),
    }
    for problem, out in bad.items():
        with pytest.raises(ValueError, match=problem):
            eerfile.render_groups(movie, 2, out=out)
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        eerfile.render_groups(movie, 2, out=np.empty(shape, np.float32))


def test_empty_stream(movie):
    groups = eerfile.render_groups(movie, 100)
    assert len(groups) == 0 and groups.shape == (0, 24, 96)
    assert list(groups) == []


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_read_matches_tifffile(movie, factor):
    if factor > max_factor(movie):
        pytest.skip("beyond the sub-pixel resolution of the file")
    level = factor.bit_length() - 1
    with tifffile.TiffFile(movie, superres=level) as tif:
        expected = tif.asarray()
    got = eerfile.read(movie, super_resolution=factor, backend="mojo")
    assert got.dtype == expected.dtype == np.bool_
    np.testing.assert_array_equal(got, expected)
    for start, stop in [(2, 5), (6, None), (3, 4)]:
        with tifffile.TiffFile(movie, superres=level) as tif:
            expected = tif.asarray(key=slice(start, stop))
        got = eerfile.read_frames(
            movie, start, stop, super_resolution=factor, backend="mojo"
        )
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    ("movie", "chunk_size", "dose_per_output_frame"),
    [
        ("65000", None, 1.0),
        ("65001", 1, 2.0),
        ("65002-7-2-2", 2, 3.0),
        ("65002-6-1-3", None, 2.0),
        ("65002-9-3-3", 1, 3.0),
        ("65000", 2, 1.0),
        ("65001", None, 3.0),
        ("65002-7-2-2", 1, 1.0),
        ("65002-6-1-3", 2, 2.0),
        ("65002-9-3-3", None, 1.0),
    ],
    indirect=["movie"],
)
def test_render_matches_reference(movie, chunk_size, dose_per_output_frame):
    # 8 frames at 0.5 e/A^2 each
    kwargs = {"total_fluence": 4.0, "chunk_size": chunk_size}
    expected = eerfile.render(
        movie, dose_per_output_frame, backend="reference", **kwargs
    )
    got = eerfile.render(movie, dose_per_output_frame, backend="mojo", **kwargs)
    assert got.dtype == expected.dtype == np.uint16
    np.testing.assert_array_equal(got, expected)


def test_render_super_resolution(movie):
    if max_factor(movie) < 4:
        pytest.skip("needs 2 bits of sub-pixel position")
    got = eerfile.render(movie, 2.0, total_fluence=4.0, super_resolution=4)
    expected = reference_groups(movie, 4, 4)
    np.testing.assert_array_equal(got, expected.astype(np.uint16))


# -- the end of a frame, and unusual files ---------------------------------------


def _movie_with(tmp_path, **kwargs):
    return make_movie(tmp_path / "m.eer", "65001", **kwargs)[0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "tail", [b"", b"\0\0", b"\xff\xff", b"\xab\xcd\xef\x01", b"\x00\x7f\x80\x01"]
)
def test_unterminated_streams_and_trailing_bytes(tmp_path, device, tail):
    """Streams that stop short of the last pixel, followed by arbitrary bytes
    (which the reference reads as codes, as long as a whole code fits)."""
    path = _movie_with(tmp_path, terminate=False, tail=tail)
    for factor in (1, 4):
        try:
            expected = reference_frames(path, factor)
        except Exception:  # runs past the end: corrupt for both (ImcdError)
            with pytest.raises(_ops.DecodeError):
                render_groups(path, 1, device=device, backend="mojo")
            continue
        got = render_groups(
            path, 1, super_resolution=factor, dtype=torch.int32, device=device
        )
        np.testing.assert_array_equal(got.cpu().numpy(), expected)


def test_integrated_image_and_byte_order(tmp_path):
    image = np.arange(24 * 96, dtype=np.uint16).reshape(24, 96)
    for byteorder in "<>":
        path = _movie_with(tmp_path, integrated_image=image, byteorder=byteorder)
        np.testing.assert_array_equal(
            eerfile.read(path, super_resolution=4, backend="mojo"),
            eerfile.read(path, super_resolution=4, backend="reference"),
        )


def test_classic_tiff(tmp_path):
    """tifffile only reads EER from BigTIFF files; the native reader also
    reads classic TIFF (checked against the events)."""
    path, frames = make_movie(tmp_path / "m.eer", "65000", bigtiff=False)
    got = render_groups(path, 1, super_resolution=4, dtype=torch.uint8)
    np.testing.assert_array_equal(got.numpy(), render_events(frames, 24, 96, 4))


def test_multiple_strips_use_the_reference(tmp_path):
    path = _movie_with(tmp_path, rows_per_strip=8)
    expected = reference_groups(path, 2, 4)
    got = render_groups(path, 2, super_resolution=4, dtype=torch.int32)
    np.testing.assert_array_equal(got.numpy(), expected)
    with pytest.raises(ValueError, match="one strip"):
        render_groups(path, 2, backend="mojo")


@pytest.mark.parametrize("device", DEVICES)
def test_corrupt_frame_raises(tmp_path, device):
    """A run passing the end of the frame: the reference raises too."""
    events = FrameEvents(np.array([5, 20]), np.array([0, 1]), np.array([2, 3]))
    path = tmp_path / "bad.eer"
    write_eer(path, [events, events], 4, 8, 65001)  # frames of 32 pixels...
    # ... rewritten as 4 x 2 pixels (every page's width tag): the runs overshoot
    width_tag = b"\x00\x01\x04\x00\x01" + bytes(7)
    data = path.read_bytes()
    assert data.count(width_tag + b"\x08") == 2
    path.write_bytes(data.replace(width_tag + b"\x08", width_tag + b"\x02"))
    with pytest.raises(Exception, match="OUTPUT_TOO_SMALL"):
        tifffile.imread(path)
    with pytest.raises(_ops.DecodeError, match="corrupt"):
        render_groups(path, 1, device=device, backend="mojo")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("max_whole_file", [0, 1024**3])
def test_file_read_whole_or_per_launch(movie, device, max_whole_file, monkeypatch):
    """In chunks smaller than a frame, for all frames, a range, or any order."""
    monkeypatch.setattr(_io, "MAX_WHOLE_FILE", max_whole_file)
    monkeypatch.setattr(_io, "_CHUNK", 37)
    kwargs = {"dtype": torch.int32, "device": device, "backend": "mojo"}
    frames = reference_frames(movie)
    for start, stop in ((0, None), (2, 7)):
        groups = eerfile.render_groups(
            movie, 2, start=start, stop=stop, batch_size=2, **kwargs
        )
        whole = max_whole_file > 0 and stop is None
        assert (groups._plan.layout.data is not None) == whole
        got = torch.stack(list(groups)).cpu().numpy()
        np.testing.assert_array_equal(got, reference_groups(movie, 2, 1, start, stop))
        assert groups._plan.layout.data is None  # freed after the last launch
    got = render_frame_groups(movie, [[6, 1], [3]], **kwargs).cpu().numpy()
    np.testing.assert_array_equal(got, [frames[6] + frames[1], frames[3]])


@pytest.mark.parametrize("max_whole_file", [0, 1024**3])
def test_launches_wait_for_their_own_frames_only(movie, max_whole_file, monkeypatch):
    """The first group is there before the last bytes of the file are read, and the
    next launch's are being read by then."""
    if load_error("cpu") is not None:
        pytest.skip("needs the Mojo CPU kernels")
    monkeypatch.setattr(_io, "MAX_WHOLE_FILE", max_whole_file)
    monkeypatch.setattr(_io, "_CHUNK", 64)
    expected = full_stack(movie, 2, dtype=torch.int32)
    last = int(read_layout(movie).frame_offsets[-1])
    may_read_last = threading.Event()
    started = []

    class SlowFile(io.FileIO):
        def readinto(self, view):
            started.append(self.tell())
            if self.tell() >= last:
                assert may_read_last.wait(60)
            return super().readinto(view)

    monkeypatch.setattr(
        _io, "open", lambda path, *args, **kwargs: SlowFile(path), raising=False
    )
    groups = eerfile.render_groups(movie, 2, batch_size=1, dtype=torch.int32)
    first = next(groups)
    assert torch.equal(first, expected[0])
    second_starts = int(read_layout(movie).frame_offsets[2])
    deadline = time.monotonic() + 60
    while max(started) < second_starts and time.monotonic() < deadline:
        time.sleep(0.001)
    assert max(started) >= second_starts
    may_read_last.set()
    assert torch.equal(torch.stack([first, *groups]), expected)


@pytest.mark.parametrize("max_whole_file", [0, 1024**3])
def test_reads_that_fail_raise(movie, max_whole_file, monkeypatch):
    """An error on a reading thread reaches the launch that needs the bytes."""
    if load_error("cpu") is not None:
        pytest.skip("needs the Mojo CPU kernels")
    monkeypatch.setattr(_io, "MAX_WHOLE_FILE", max_whole_file)
    monkeypatch.setattr(_io, "_CHUNK", 64)
    last = int(read_layout(movie).frame_offsets[-1])

    class BadFile(io.FileIO):
        def readinto(self, view):
            return 0 if self.tell() >= last else super().readinto(view)

    monkeypatch.setattr(
        _io, "open", lambda path, *args, **kwargs: BadFile(path), raising=False
    )
    groups = eerfile.render_groups(movie, 2, batch_size=1)
    for _ in range(3):
        next(groups)
    with pytest.raises(OSError, match="unexpected end of file"):
        next(groups)


@pytest.mark.parametrize("why", ["no Mojo kernels", "frames in several strips"])
def test_file_not_held_when_tifffile_decodes(tmp_path, why, monkeypatch):
    """When the reference decodes (it reads the file itself), the file is not
    read whole without Mojo CPU kernels, and is dropped once a layout turns out
    to need the reference (frames in several strips are known only after the
    TIFF is parsed)."""
    if why == "no Mojo kernels":
        path, _ = make_movie(tmp_path / "m.eer", "65001")
        monkeypatch.setattr(_mojo_backend, "kernels_available", lambda kind: False)
        monkeypatch.setattr(_mojo_backend, "report_fallback", lambda kind: None)
    else:
        if load_error("cpu") is not None:
            pytest.skip("needs the Mojo CPU kernels")
        path, _ = make_movie(tmp_path / "m.eer", "65001", rows_per_strip=5)
    layouts, reads, decodes = [], [], []

    def parse(*args):
        layouts.append(parse_layout(*args))
        return layouts[-1]

    class Read(_io.Span):
        def __init__(self, *args):
            reads.append(args)
            super().__init__(*args)

    def decode(*args):
        assert all(layout.data is None for layout in layouts)
        decodes.append(args)
        return reference(*args)

    parse_layout, reference = _tiff._read_layout, _render._render_reference
    monkeypatch.setattr(_tiff, "_read_layout", parse)
    monkeypatch.setattr(_io, "Span", Read)
    monkeypatch.setattr(_render, "_render_reference", decode)
    list(eerfile.render_groups(path, 2))
    eerfile.read(path)
    eerfile.render(path, 2.0, total_fluence=4.0)
    assert len(decodes) == 3
    assert bool(reads) == (why != "no Mojo kernels")


def test_invalid_arguments(movie):
    with pytest.raises(ValueError, match="super_resolution"):
        render_groups(movie, 1, super_resolution=3)
    with pytest.raises(ValueError, match="frames_per_group"):
        render_groups(movie, 0)
    with pytest.raises(IndexError):
        render_frame_groups(movie, [[100]])


# -- the reference backend, other output dtypes ----------------------------------


def test_render_reference_backend_runs_no_mojo(movie, monkeypatch):
    """``render(backend="reference")`` decodes with tifffile, whatever the
    process-wide backend (here "auto")."""
    factors = [f for f in (1, 2) if f <= max_factor(movie)]
    expected = {
        f: eerfile.render(movie, 2.0, total_fluence=4.0, super_resolution=f)
        for f in factors
    }

    def no_mojo(*args, **kwargs):
        raise AssertionError("the Mojo decoder ran")

    monkeypatch.setattr(_render, "render_groups_from_layout", no_mojo)
    for f in factors:
        got = eerfile.render(
            movie, 2.0, total_fluence=4.0, super_resolution=f, backend="reference"
        )
        np.testing.assert_array_equal(got, expected[f])


@pytest.mark.parametrize("movie", ["65001"], indirect=True)
@pytest.mark.parametrize("batch_size", [1, None])
@pytest.mark.parametrize("chunk_bytes", [1, None])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bool, torch.float64, torch.int64, torch.int8]
)
def test_other_output_dtypes_match_reference(
    movie, dtype, chunk_bytes, batch_size, monkeypatch
):
    """Dtypes the CPU kernel doesn't write are counted in int32 and converted
    (``chunk_bytes=1``: one group at a time); streamed, they are the reference's
    full stack, bit for bit."""
    if chunk_bytes is not None:
        monkeypatch.setattr(_render, "_CONVERT_CHUNK_BYTES", chunk_bytes)
    expected = full_stack(movie, 3, factor=2, dtype=dtype, backend="reference")
    got = render_groups(
        movie,
        3,
        super_resolution=2,
        dtype=dtype,
        drop_incomplete=False,
        batch_size=batch_size,
        backend="mojo",
    )
    assert got.dtype == expected.dtype == dtype
    if dtype == torch.bool:  # the bytes too: 0 / 1, not event counts
        got, expected = got.view(torch.uint8), expected.view(torch.uint8)
    assert torch.equal(got, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_float16_rounds_past_2048_as_the_reference(tmp_path, device):
    """One pixel hit in every frame: float16 sums past 2048 round, as the
    reference's int64 -> float16 conversion does; they don't stop at 2048."""
    events = FrameEvents(np.array([5]), np.array([0]), np.array([0]))
    path = tmp_path / "hot.eer"
    write_eer(path, [events] * 3001, 4, 8, 65001)
    for k in (2049, 3000, 3001):
        expected = full_stack(path, k, dtype=torch.float16, backend="reference")
        for batch_size in (1, None):
            got = render_groups(
                path,
                k,
                dtype=torch.float16,
                device=device,
                drop_incomplete=False,
                batch_size=batch_size,
            )
            assert torch.equal(got.cpu(), expected)
    assert float(got.flatten()[5]) == 3000.0  # 3001 -> nearest float16


def test_read_frames_and_render_skip_an_integrated_image(tmp_path):
    image = np.arange(24 * 96, dtype=np.uint16).reshape(24, 96)
    path = _movie_with(tmp_path, integrated_image=image)
    for start, stop in [(0, 3), (2, 5), (6, None), (-2, None), (3, 4)]:
        got = eerfile.read_frames(path, start, stop, backend="reference")
        assert got.dtype == np.bool_
        np.testing.assert_array_equal(
            got, eerfile.read_frames(path, start, stop, backend="mojo")
        )
    expected = eerfile.render(path, 1.0, total_fluence=4.0, backend="mojo")
    with eerfile.use_backend("reference"):
        got = eerfile.render(path, 1.0, total_fluence=4.0)
    np.testing.assert_array_equal(got, expected)


def test_reference_super_resolution_checked_and_capped(tmp_path):
    path = _movie_with(tmp_path)  # 2 bits of sub-pixel position on each axis
    for backend in ("reference", "mojo"):
        with pytest.raises(ValueError, match="super_resolution"):
            eerfile.read(path, super_resolution=3, backend=backend)
        with pytest.raises(ValueError, match="super_resolution"):
            eerfile.read_frames(path, 0, 2, super_resolution=3, backend=backend)
        with pytest.raises(ValueError, match="super_resolution"):
            eerfile.render(
                path, 1.0, total_fluence=4.0, super_resolution=3, backend=backend
            )
    # 8x is capped at 4x on each axis, as tifffile renders it
    kwargs = {"total_fluence": 4.0, "super_resolution": 8}
    expected = eerfile.render(path, 1.0, backend="mojo", **kwargs)
    got = eerfile.render(path, 1.0, backend="reference", **kwargs)
    assert got.shape == expected.shape == (4, 96, 384)
    np.testing.assert_array_equal(got, expected)
