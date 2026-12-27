"""Bit-exact against the reference on a real movie (EMPIAR-10973, Falcon 4).

The tests of the movie are slow: they download 138 MiB once (cached outside the
repository, see conftest). Run them with ``pytest -m slow``. The tests of the
download itself need no network.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import urllib.request

import numpy as np
import pytest
import tifffile
import torch
from eerfile_test_data import (
    DOWNLOAD_TRIES,
    REAL_MOVIE_FLUENCE,
    download_verified,
    render_groups,
)
from teamtomo_mojo_utils.testing import MojoDevices

import eerfile
from eerfile._mojo_backend import load_error

MOJO = MojoDevices(load_error)
DEVICES = [MOJO.param("cpu"), MOJO.param("cuda"), MOJO.param("mps")]


def reference_groups(path, groups, factor):
    """Each group of frame indices decoded by tifffile and summed (int64)."""
    with tifffile.TiffFile(path, superres=factor.bit_length() - 1) as tif:
        out = []
        for g in groups:
            a = tif.asarray(key=list(g))
            out.append(a.reshape(len(g), *a.shape[-2:]).sum(axis=0, dtype=np.int64))
    return np.stack(out)


@pytest.mark.slow
def test_header(real_movie):
    header = eerfile.read_header(real_movie)
    assert header.n_frames == 371
    assert (header.image_height_pixels, header.image_width_pixels) == (4096, 4096)
    assert header.orientation == 2
    assert header == eerfile.EERHeader.from_file(real_movie)


@pytest.mark.slow
@pytest.mark.parametrize("factor", [1, 2, 4])
def test_event_positions(real_movie, factor):
    """Single frames (= every event's position) at each resolution."""
    for start, stop in [(0, 3), (185, 187), (369, 371)]:
        with tifffile.TiffFile(real_movie, superres=factor.bit_length() - 1) as tif:
            expected = tif.asarray(key=slice(start, stop))
        got = eerfile.read_frames(
            real_movie, start, stop, super_resolution=factor, backend="mojo"
        )
        np.testing.assert_array_equal(got, expected)


@pytest.mark.slow
def test_render(real_movie):
    """The whole movie, as eerfile 0.0.4 renders it (41 x 4096 x 4096 uint16)."""
    expected = eerfile.render(
        real_movie, 1.0, total_fluence=REAL_MOVIE_FLUENCE, backend="reference"
    )
    got = eerfile.render(real_movie, 1.0, total_fluence=REAL_MOVIE_FLUENCE)
    assert got.shape == (41, 4096, 4096)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.slow
@pytest.mark.parametrize("batch_size", [1, None])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("factor", "k", "stop"), [(1, 37, None), (2, 9, 36), (4, 4, 12)]
)
def test_groups(real_movie, device, factor, k, stop, batch_size):
    """Streamed one group per launch, or all in one: the reference's sums."""
    n = 371 if stop is None else stop
    groups = [range(i, i + k) for i in range(0, n - k + 1, k)]
    expected = reference_groups(real_movie, groups, factor)
    got = render_groups(
        real_movie,
        k,
        stop=stop,
        super_resolution=factor,
        dtype=torch.int32,
        device=device,
        batch_size=batch_size,
    )
    np.testing.assert_array_equal(got.cpu().numpy(), expected)


_MOVIE = b"stand-in for the movie " * 1024
_MOVIE_SHA256 = hashlib.sha256(_MOVIE).hexdigest()
_URL = "https://x.example/movie.eer"


def _serve(monkeypatch, served: list) -> None:
    """Patch ``urlopen`` to answer each request with the next of ``served``: a
    body, or an exception to raise."""
    answers = iter(served)

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


@pytest.mark.parametrize(
    ("served", "cached"),
    [
        # the server closes the connection early
        ([_MOVIE[:100], _MOVIE], None),
        # ... or a chunked response is cut, which urllib raises
        ([http.client.IncompleteRead(b""), _MOVIE], None),
        # the first two tries fail
        ([_MOVIE[:100]] * 2 + [_MOVIE], None),
        # a cut file in the cache is fetched again
        ([_MOVIE], _MOVIE[:100]),
    ],
    ids=["short", "chunk-cut", "retry", "cached"],
)
def test_download_verified(served, cached, monkeypatch, tmp_path):
    """Only a file with the right sha256 reaches the fixture (no network)."""
    _serve(monkeypatch, served)
    path = tmp_path / "movie.eer"
    if cached is not None:
        path.write_bytes(cached)

    assert download_verified(_URL, path, _MOVIE_SHA256) == path
    assert path.read_bytes() == _MOVIE
    assert list(tmp_path.iterdir()) == [path]


def test_download_verified_gives_up(monkeypatch, tmp_path):
    """When every try fails, the error names the URL and no file is left."""
    _serve(monkeypatch, [_MOVIE[:100]] * DOWNLOAD_TRIES)

    with pytest.raises(OSError, match=r"could not download .*movie\.eer"):
        download_verified(_URL, tmp_path / "movie.eer", _MOVIE_SHA256)
    assert list(tmp_path.iterdir()) == []
