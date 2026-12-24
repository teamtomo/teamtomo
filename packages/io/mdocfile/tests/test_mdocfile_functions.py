import os
import shutil

import pandas as pd
import pytest

from mdocfile import read, write
from mdocfile.data_models import Mdoc


def test_read_tilt_series_mdoc(tilt_series_mdoc_file):
    df = read(tilt_series_mdoc_file)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (41, 26)
    assert "TiltAngle" in df.columns


def test_read_tilt_series_mdoc_string(tilt_series_mdoc_string):
    df = Mdoc.from_string(tilt_series_mdoc_string).to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (41, 26)
    assert "TiltAngle" in df.columns


def test_read_montage_section_mdoc(montage_section_mdoc_file):
    df = read(montage_section_mdoc_file)
    assert isinstance(df, pd.DataFrame)
    num_rows, num_cols = df.shape
    assert num_rows == 62
    assert num_cols >= 37  # extra fields preserved
    assert "TiltAngle" in df.columns
    assert df["ZValue"].tolist() == list(range(62))
    assert (df["MontSection"] == 0).all()


def test_read_montage_section_multiple_mdoc(montage_section_multiple_mdoc_file):
    df = read(montage_section_multiple_mdoc_file)
    assert isinstance(df, pd.DataFrame)
    num_rows, num_cols = df.shape
    assert num_rows == 90
    assert num_cols >= 36  # extra fields preserved
    # each MontSection comes after its 9 pieces
    assert df["MontSection"].tolist() == [i // 9 for i in range(90)]


def test_read_frame_set_single_mdoc(frame_set_single_mdoc_file):
    df = read(frame_set_single_mdoc_file)
    assert isinstance(df, pd.DataFrame)
    num_rows, num_cols = df.shape
    assert num_rows == 1
    assert num_cols >= 26  # extra fields preserved
    assert df["FrameSet"].tolist() == [0]
    assert df["FrameSet_TiltAngle"].tolist() == [32.984]
    assert "TiltAngle" not in df.columns


def test_read_frame_set_multiple_mdoc(frame_set_multiple_mdoc_file):
    df = read(frame_set_multiple_mdoc_file)
    assert isinstance(df, pd.DataFrame)
    num_rows, num_cols = df.shape
    assert num_rows == 20
    assert num_cols >= 28  # (extra fields preserved)
    assert not df.isna().any(axis=None)
    assert df["ZValue"].tolist() == list(range(20))
    assert (df["TiltAngle"] == 33).all()
    assert (df["FrameSet_TiltAngle"] == 32.986).all()


def test_write_tilt_series_mdoc(tilt_series_mdoc_file):
    tmp_path = "tests/test_data/tmpdir/"
    os.makedirs(tmp_path, exist_ok=True)

    df = read(tilt_series_mdoc_file)
    write(df, f"{tmp_path}/test.mdoc")
    df2 = read(f"{tmp_path}/test.mdoc")

    shutil.rmtree(tmp_path)
    assert df.equals(df2)


def test_write_tilt_series_mdoc_string(tilt_series_mdoc_string):
    tmp_path = "tests/test_data/tmpdir/"
    os.makedirs(tmp_path, exist_ok=True)

    df = Mdoc.from_string(tilt_series_mdoc_string).to_dataframe()
    write(df, f"{tmp_path}/test.mdoc")
    df2 = read(f"{tmp_path}/test.mdoc")

    shutil.rmtree(tmp_path)

    assert df.equals(df2)


@pytest.mark.parametrize(
    "mdoc_file_fixture",
    [
        "frame_set_single_mdoc_file",
        "frame_set_multiple_mdoc_file",
        "montage_section_mdoc_file",
        "montage_section_multiple_mdoc_file",
    ],
)
def test_write_keeps_all_sections(mdoc_file_fixture, request, tmp_path):
    """FrameSet and MontSection sections survive a round trip through a dataframe."""
    mdoc_file = request.getfixturevalue(mdoc_file_fixture)
    df = read(mdoc_file)
    write(df, tmp_path / "test.mdoc")

    sections = Mdoc.from_file(mdoc_file).section_data
    written = Mdoc.from_file(tmp_path / "test.mdoc").section_data
    # a dataframe has one column for a key in both the header and ZValue sections
    shared = {"PixelSpacing", "T"}
    assert [s.model_dump(exclude=shared) for s in written] == [
        s.model_dump(exclude=shared) for s in sections
    ]


def test_write_unprefixed_frame_set(tmp_path):
    """Unprefixed values of a FrameSet row without images are written."""
    df = pd.DataFrame({"FrameSet": [0], "TiltAngle": [3.0], "titles": [[]]})
    write(df, tmp_path / "test.mdoc")
    assert read(tmp_path / "test.mdoc")["FrameSet_TiltAngle"].tolist() == [3.0]


def test_write_concatenated_frame_sets(frame_set_single_mdoc_file, tmp_path):
    """Identical FrameSet sections without images are all written."""
    df = read(frame_set_single_mdoc_file)
    write(pd.concat([df, df]), tmp_path / "test.mdoc")
    assert len(read(tmp_path / "test.mdoc")) == 2
