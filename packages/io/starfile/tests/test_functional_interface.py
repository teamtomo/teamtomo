from pathlib import Path

import pytest
from _starfile_constants import loop_simple, test_df

import starfile


def test_read_always_dict():
    data = starfile.read(loop_simple, always_dict=True)
    assert isinstance(data, dict)


def test_read_non_existent_file():
    f = Path("non-existent-file.star")
    assert f.exists() is False

    with pytest.raises(FileNotFoundError):
        starfile.read(f)


def test_generate_string(tmp_path):
    """to_string gives what write writes, apart from the time in the first line."""
    star_string = starfile.to_string(test_df)
    output_file = tmp_path / "test_write.star"
    starfile.write(test_df, output_file)
    written = output_file.read_text()
    assert written.splitlines()[1:] == star_string.splitlines()[1:]
