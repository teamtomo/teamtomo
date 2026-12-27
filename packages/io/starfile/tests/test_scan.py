import pandas as pd
import pytest
from _starfile_constants import (
    basic_double_quote,
    empty_loop,
    loop_double_quote,
    loop_simple,
    loop_single_quote,
    optimiser_3d,
    pipeline,
    postprocess,
    rln31_style,
    single_line_end_of_multiblock,
    single_line_middle_of_multiblock,
    two_basic_blocks,
    two_single_line_loop_blocks,
)

import starfile
from starfile.scan import ROWS_PER_POSITION


@pytest.mark.parametrize(
    "filename",
    [
        basic_double_quote,
        empty_loop,
        loop_double_quote,
        loop_simple,
        loop_single_quote,
        optimiser_3d,
        pipeline,
        postprocess,
        rln31_style,
        single_line_end_of_multiblock,
        single_line_middle_of_multiblock,
        two_basic_blocks,
        two_single_line_loop_blocks,
    ],
    ids=lambda path: path.stem,
)
def test_scan_agrees_with_read(filename):
    expected = starfile.read(filename, always_dict=True)
    star = starfile.scan(filename)
    assert list(star) == list(expected)
    for name, block in star.items():
        if isinstance(block, dict):
            assert block == expected[name]
        else:
            assert block.columns == list(expected[name].columns)
            assert len(block) == len(expected[name])
            pd.testing.assert_frame_equal(block.read(), expected[name])


@pytest.fixture(params=["\n", "\r\n"], ids=["lf", "crlf"])
def long_file(request, tmp_path):
    """Two loop blocks, the first with blank lines and comments between its rows."""
    n_rows = 2 * ROWS_PER_POSITION + 10
    lines = ["data_long", "", "loop_", "_rlnA #1", "_rlnB #2"]
    for i in range(n_rows):
        lines.append(f"{i} é_{i}.mrc")
        if i % 7 == 0:
            lines += ["", "# comment"]
    lines += ["", "data_next", "", "loop_", "_rlnC #1", "1", "2", ""]
    path = tmp_path / "long.star"
    path.write_bytes(request.param.join(lines).encode())
    return path


@pytest.mark.parametrize(
    "offset, limit",
    [
        (0, 5),
        (3, 0),
        (ROWS_PER_POSITION - 1, 3),
        (ROWS_PER_POSITION, 1),
        (2 * ROWS_PER_POSITION + 5, 100),
        (10 * ROWS_PER_POSITION, 5),
        (17, None),
    ],
)
def test_read_part_of_loop_block(long_file, offset, limit):
    block = starfile.scan(long_file)["long"]
    stop = None if limit is None else offset + limit
    expected = starfile.read(long_file)["long"].iloc[offset:stop]
    df = block.read(offset=offset, limit=limit)
    assert list(df.columns) == ["rlnA", "rlnB"]
    assert df["rlnA"].tolist() == expected["rlnA"].tolist()
    assert df["rlnB"].tolist() == expected["rlnB"].tolist()
    if len(expected) > 0:
        assert df.index.equals(expected.index)


def test_iter_chunks(long_file):
    star = starfile.scan(long_file)
    chunks = list(star["long"].iter_chunks(1000))
    assert [len(chunk) for chunk in chunks] == [1000, 1000, len(star["long"]) - 2000]
    pd.testing.assert_frame_equal(pd.concat(chunks), star["long"].read())


def test_scan_parse_as_string():
    star = starfile.scan(loop_simple, parse_as_string=["rlnCoordinateX"])
    (block,) = star.values()
    df = block.read(limit=1)
    assert isinstance(df["rlnCoordinateX"].iloc[0], str)
    assert isinstance(df["rlnCoordinateY"].iloc[0], float)


def test_scan_invalid_arguments(tmp_path):
    with pytest.raises(FileNotFoundError):
        starfile.scan(tmp_path / "non_existent_file.star")
    (block,) = starfile.scan(loop_simple).values()
    with pytest.raises(ValueError):
        block.read(offset=-1)
    with pytest.raises(ValueError):
        block.read(limit=-1)
    with pytest.raises(ValueError):
        next(block.iter_chunks(0))
