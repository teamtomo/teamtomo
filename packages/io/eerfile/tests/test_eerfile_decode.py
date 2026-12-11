"""The Mojo decoder against the reference (tifffile + imagecodecs), bit for bit.

Synthetic movies of every compression variant, written by the encoder in
``eerfile.testing``, so that these tests need no download. The slow test
against a real movie is ``test_real_movie.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
import torch
from eerfile_test_data import VARIANTS, make_movie
from teamtomo_mojo_utils.testing import MojoDevices

import eerfile
from eerfile._mojo_backend import _ops, load_error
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


def max_factor(path) -> int:
    from eerfile._tiff import read_layout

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
def test_groups_match_reference(movie, device, factor, k):
    if factor > max_factor(movie):
        pytest.skip("beyond the sub-pixel resolution of the file")
    expected = reference_groups(movie, k, factor)
    got = eerfile.render_groups(
        movie,
        k,
        super_resolution=factor,
        dtype=torch.int32,
        device=device,
        backend="mojo",
        decode_on="device",
    )
    assert got.device.type == device
    np.testing.assert_array_equal(got.cpu().numpy(), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype",
    [torch.uint8, torch.int16, torch.uint16, torch.int32, torch.float16, torch.float32],
)
def test_output_dtypes(movie, device, dtype):
    if device != "cpu" and dtype == torch.uint16:
        pytest.skip("torch has no uint16 on GPUs")
    expected = reference_groups(movie, 2, 2)
    got = eerfile.render_groups(
        movie, 2, super_resolution=2, dtype=dtype, device=device, backend="mojo"
    )
    assert got.dtype == dtype
    np.testing.assert_array_equal(got.cpu().to(torch.int64).numpy(), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("band", [1, 5, 32, 96, 200, 10_000])
def test_band_boundaries(movie, device, band, monkeypatch):
    """Bands of any size (checkpoints in the middle of runs, of rows, ...)."""
    monkeypatch.setattr(_ops, "cpu_band_pixels", lambda dtype: band)
    monkeypatch.setattr(_ops, "gpu_band_pixels", lambda factors: band)
    for factor in (1, 4):
        if factor > max_factor(movie):
            continue
        got = eerfile.render_groups(
            movie,
            2,
            super_resolution=factor,
            dtype=torch.int32,
            device=device,
            backend="mojo",
            decode_on="device",
        )
        np.testing.assert_array_equal(
            got.cpu().numpy(), reference_groups(movie, 2, factor)
        )


@pytest.mark.parametrize("device", DEVICES)
def test_grouping_is_the_sum_of_frames(movie, device):
    frames = eerfile.render_groups(movie, 1, super_resolution=2, device=device)
    groups = eerfile.render_groups(movie, 4, super_resolution=2, device=device)
    torch.testing.assert_close(
        groups, frames[:8].reshape(2, 4, *frames.shape[1:]).sum(1)
    )


def test_frame_range_and_incomplete_groups(movie):
    expected = reference_frames(movie)[1:8]
    got = eerfile.render_groups(
        movie, 3, start=1, stop=8, drop_incomplete=False, dtype=torch.int32
    )
    assert got.shape[0] == 3
    np.testing.assert_array_equal(
        got[:2].numpy(), expected[:6].reshape(2, 3, 24, 96).sum(1)
    )
    np.testing.assert_array_equal(got[2].numpy(), expected[6])
    assert eerfile.render_groups(movie, 3, start=1, stop=8).shape[0] == 2


@pytest.mark.parametrize("device", DEVICES)
def test_explicit_groups(movie, device):
    groups = [[7, 0, 3], [], [5]]
    got = eerfile.render_frame_groups(
        movie, groups, factor=2, dtype=torch.int32, device=device
    )
    frames = reference_frames(movie, 2)
    for g, idx in enumerate(groups):
        expected = frames[idx].sum(axis=0) if idx else np.zeros(frames.shape[1:])
        np.testing.assert_array_equal(got[g].cpu().numpy(), expected)


def test_out_argument(movie):
    out = torch.full((2, 48, 192), 7.0)
    result = eerfile.render_groups(movie, 4, super_resolution=2, out=out)
    assert result is out
    np.testing.assert_array_equal(out.numpy(), reference_groups(movie, 4, 2))
    with pytest.raises(ValueError, match="out must be"):
        eerfile.render_groups(movie, 4, out=torch.empty(2, 24, 96, dtype=torch.int32))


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


@pytest.mark.parametrize("chunk_size", [None, 1, 2])
@pytest.mark.parametrize("dose_per_output_frame", [1.0, 2.0, 3.0])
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
                eerfile.render_groups(path, 1, device=device, backend="mojo")
            continue
        got = eerfile.render_groups(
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
    got = eerfile.render_groups(path, 1, super_resolution=4, dtype=torch.uint8)
    np.testing.assert_array_equal(got.numpy(), render_events(frames, 24, 96, 4))


def test_multiple_strips_use_the_reference(tmp_path):
    path = _movie_with(tmp_path, rows_per_strip=8)
    expected = reference_groups(path, 2, 4)
    got = eerfile.render_groups(path, 2, super_resolution=4, dtype=torch.int32)
    np.testing.assert_array_equal(got.numpy(), expected)
    with pytest.raises(ValueError, match="one strip"):
        eerfile.render_groups(path, 2, backend="mojo")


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
        eerfile.render_groups(path, 1, device=device, backend="mojo")


def test_invalid_arguments(movie):
    with pytest.raises(ValueError, match="super_resolution"):
        eerfile.render_groups(movie, 1, super_resolution=3)
    with pytest.raises(ValueError, match="frames_per_group"):
        eerfile.render_groups(movie, 0)
    with pytest.raises(IndexError):
        eerfile.render_frame_groups(movie, [[100]])
    with pytest.raises(ValueError, match="decode_on"):
        eerfile.render_groups(movie, 1, device="meta", decode_on="gpu")
