"""The TIFF walk that finds the frames, against tifffile."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from eerfile_test_data import VARIANTS, make_movie

import eerfile
from eerfile import _io
from eerfile._tiff import EERFormatError, read_layout


@pytest.mark.parametrize(
    ("variant", "byteorder", "integrated", "whole"),
    [
        ("65000", "<", False, False),
        ("65000", ">", True, True),
        ("65001", "<", True, False),
        ("65001", ">", False, True),
        ("65002-7-2-2", "<", False, True),
        ("65002-7-2-2", ">", True, False),
        ("65002-6-1-3", "<", True, True),
        ("65002-6-1-3", ">", False, False),
        ("65002-9-3-3", "<", False, False),
        ("65002-9-3-3", ">", True, True),
    ],
)
def test_layout_matches_tifffile(tmp_path, variant, byteorder, integrated, whole):
    image = np.ones((24, 96), np.uint16) if integrated else None
    path, frames = make_movie(
        tmp_path / "m.eer", variant, byteorder=byteorder, integrated_image=image
    )
    layout = read_layout(path) if not whole else _io.load_layout(path)
    assert (layout.data is not None) == whole
    with tifffile.TiffFile(path) as tif:
        pages = tif.series[0].pages
        assert layout.n_frames == len(pages) == len(frames)
        for i, page in enumerate(pages):
            assert layout.frame_offsets[i] == page.dataoffsets[0]
            assert layout.frame_nbytes[i] == page.databytecounts[0]
        assert layout.metadata() == tif.eer_metadata
    assert (layout.height, layout.width) == (24, 96)
    assert layout.compression == VARIANTS[variant]["compression"]
    expected = {65000: (8, 2, 2), 65001: (7, 2, 2)}.get(
        layout.compression,
        tuple(
            VARIANTS[variant].get(k, 2) for k in ("skipbits", "horzbits", "vertbits")
        ),
    )
    assert (layout.skipbits, layout.horzbits, layout.vertbits) == expected
    assert layout.single_strip


@pytest.mark.parametrize("byteorder", "<>")
@pytest.mark.parametrize("integrated", [False, True])
@pytest.mark.parametrize("orientation", [None, 2, 8])
def test_orientation(tmp_path, byteorder, integrated, orientation):
    """The header has the orientation of the frames, which are read as stored."""
    kwargs = {
        "byteorder": byteorder,
        "integrated_image": np.ones((24, 96), np.uint16) if integrated else None,
    }
    path, _ = make_movie(tmp_path / "m.eer", "65001", orientation=orientation, **kwargs)
    expected = 1 if orientation is None else orientation
    header = eerfile.read_header(path)
    assert header.orientation == expected
    assert header == eerfile.EERHeader.from_file(path)

    untagged, _ = make_movie(tmp_path / "untagged.eer", "65001", **kwargs)
    np.testing.assert_array_equal(eerfile.read(path), eerfile.read(untagged))


def test_classic_tiff_and_strips(tmp_path):
    path, _ = make_movie(tmp_path / "m.eer", "65001", bigtiff=False, rows_per_strip=5)
    layout = read_layout(path)
    assert layout.n_frames == 8
    assert not layout.single_strip


def test_read_past_the_end(tmp_path):
    """A file cut short while it is read raises, rather than decoding garbage."""
    (tmp_path / "short").write_bytes(bytes(100))
    with pytest.raises(OSError, match="unexpected end of file"):
        _io.Span(tmp_path / "short", 0, 200).wait()


@pytest.mark.parametrize("read_layout", [read_layout, _io.load_layout])
def test_not_eer(tmp_path, read_layout):
    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, np.zeros((4, 4), np.uint8))
    with pytest.raises(EERFormatError, match="no EER"):
        read_layout(path)
    (tmp_path / "junk").write_bytes(b"not a tiff file at all")
    with pytest.raises(EERFormatError, match="not a TIFF"):
        read_layout(tmp_path / "junk")
    (tmp_path / "empty").touch()
    with pytest.raises(EERFormatError, match="too small"):
        read_layout(tmp_path / "empty")
