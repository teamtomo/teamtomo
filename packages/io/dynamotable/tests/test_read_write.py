from pathlib import Path

import pandas as pd
from pandas.testing import assert_series_equal

import dynamotable

test_directory = Path(__file__).parent.absolute() / "data"
simple_table = test_directory / "t_double.tbl"
complex_table = test_directory / "t_complex.tbl"
tomogram_table_map_complex = test_directory / "tmap_complex.doc"


def test_open_simple():
    df = dynamotable.read(simple_table)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (300, 35)
    # the numbers in the first line of the file, by Dynamo's column convention
    first_particle = {
        "tag": 1,
        "dx": 2.5178,
        "dy": -3.523,
        "dz": 2.1043,
        "tdrot": 175.66,
        "tilt": 90.681,
        "narot": -129.51,
        "cc": 0.15858,
        "ymintilt": -60,
        "ymaxtilt": 60,
        "tomo": 1,
        "class": 9,
        "x": 141.28,
        "y": 114.71,
        "z": 163.08,
        "sref": 5,
    }
    assert df.loc[0, list(first_particle)].to_dict() == first_particle


def test_open_complex_w_table_map():
    df = dynamotable.read(complex_table, tomogram_table_map_complex)
    assert "tomo_file" in df.columns
    assert df["tomo_file"][0] == "tomo_ts01.mrc_15.00Apx.mrc"


def test_write_simple(tmp_path):
    df = dynamotable.read(simple_table)
    file_out = tmp_path / "simple_out.tbl"

    dynamotable.write(df, file_out)
    df2 = dynamotable.read(file_out)

    for column in df.columns:
        assert_series_equal(df[column], df2[column])


def test_write_w_table_map(tmp_path):
    df = dynamotable.read(complex_table, tomogram_table_map_complex)
    outfile = tmp_path / "complex_out.tbl"

    dynamotable.write(df, outfile)

    tmap_file = str(outfile).replace(".tbl", ".doc")
    assert Path(tmap_file).exists()

    df2 = dynamotable.read(outfile, tmap_file)
    for column in df.columns:
        assert_series_equal(df[column], df2[column])


def test_write_fills_missing_columns(tmp_path):
    df = pd.DataFrame({"x": [10.5, 20.5, 30.5], "tdrot": [45, 90, 135]})
    dynamotable.write(df, tmp_path / "particles")  # .tbl is appended

    table = dynamotable.read(tmp_path / "particles.tbl")
    assert table.shape == (3, 42)
    filled = {
        "x": [10.5, 20.5, 30.5],
        "tdrot": [45, 90, 135],
        "tag": [1, 2, 3],
        "aligned_value": [1, 1, 1],
    }
    for column, values in filled.items():
        assert table[column].to_list() == values
    assert (table.drop(columns=list(filled)) == 0).all(axis=None)
    assert not (tmp_path / "particles.doc").exists()


def test_write_numbers_tomograms_from_their_files(tmp_path):
    """Without a tomo column, files are numbered in order of first appearance."""
    files = ["b.mrc", "a.mrc", "b.mrc", "c.mrc"]
    table = pd.DataFrame({"tomo_file": files})
    dynamotable.write(table, tmp_path / "out.tbl")
    assert list(table.columns) == ["tomo_file"]  # the caller's table is unchanged

    assert (tmp_path / "out.doc").read_text().split("\n") == [
        "0 b.mrc",
        "1 a.mrc",
        "2 c.mrc",
        "",
    ]
    df = dynamotable.read(tmp_path / "out.tbl", tmp_path / "out.doc")
    assert df["tomo"].to_list() == [0, 1, 0, 2]
    assert df["tomo_file"].to_list() == files
