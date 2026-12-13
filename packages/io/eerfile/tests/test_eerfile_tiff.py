"""The TIFF walk that finds the frames, against tifffile."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
from eerfile_test_data import VARIANTS, make_movie

from eerfile._tiff import EERFormatError, read_layout


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("byteorder", "<>")
@pytest.mark.parametrize("integrated", [False, True])
def test_layout_matches_tifffile(tmp_path, variant, byteorder, integrated):
    image = np.ones((24, 96), np.uint16) if integrated else None
    path, frames = make_movie(
        tmp_path / "m.eer", variant, byteorder=byteorder, integrated_image=image
    )
    layout = read_layout(path)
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


def test_classic_tiff_and_strips(tmp_path):
    path, _ = make_movie(tmp_path / "m.eer", "65001", bigtiff=False, rows_per_strip=5)
    layout = read_layout(path)
    assert layout.n_frames == 8
    assert not layout.single_strip


def test_not_eer(tmp_path):
    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, np.zeros((4, 4), np.uint8))
    with pytest.raises(EERFormatError, match="no EER"):
        read_layout(path)
    (tmp_path / "junk").write_bytes(b"not a tiff file at all")
    with pytest.raises(EERFormatError, match="not a TIFF"):
        read_layout(tmp_path / "junk")
