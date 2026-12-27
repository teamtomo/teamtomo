"""
Test suite for etomofiles package.
"""

import tempfile
from pathlib import Path

import mrcfile
import numpy as np
import pandas as pd
import pytest

import etomofiles
from etomofiles.imod_utils import parse_edf, parse_tilt_com
from etomofiles.io import read
from etomofiles.utils import (
    read_tlt,
    read_xf,
    safe_read_tlt,
    safe_read_xf,
    validate_directory,
)


class TestIO:
    """Test IO functions."""

    @pytest.mark.parametrize(
        ("read_file", "safe_read_file"),
        [(read_tlt, safe_read_tlt), (read_xf, safe_read_xf)],
    )
    @pytest.mark.parametrize(
        ("content", "error"), [(None, FileNotFoundError), ("not a number", ValueError)]
    )
    def test_unreadable_file(self, tmp_path, read_file, safe_read_file, content, error):
        """A missing or malformed file raises, or warns and gives None if safe."""
        file = tmp_path / "TS_001.txt"
        if content is not None:
            file.write_text(content)
        with pytest.raises(error):
            read_file(file)
        with pytest.warns(RuntimeWarning, match="Skipping"):
            assert safe_read_file(file) is None


class TestUtils:
    """Test utility functions."""

    def test_validate_directory_not_a_directory(self):
        """Test directory validation when path is not a directory."""
        with tempfile.NamedTemporaryFile() as tmpfile:
            with pytest.raises(ValueError, match="Path is not a directory"):
                validate_directory(tmpfile.name)


class TestReader:
    """Test main reader functionality."""

    def test_parse_tilt_com_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            (tmpdir / "tilt.com").write_text(
                "TILTFILE foo.tlt\nXAXISTILT -1.65\nTHICKNESS 300\n"
            )
            assert parse_tilt_com(tmpdir) == -1.65

    def test_parse_tilt_com_absent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            assert parse_tilt_com(Path(tmpdir)) is None

    def test_parse_tilt_com_keyword_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            (tmpdir / "tilt.com").write_text("TILTFILE foo.tlt\nTHICKNESS 300\n")
            assert parse_tilt_com(tmpdir) is None

    def test_parse_edf_file_no_edf(self):
        """Test .edf file parsing when no .edf file exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError, match=r"No .edf file found"):
                parse_edf(Path(tmpdir))

    def test_parse_edf_file_missing_dataset_name(self):
        """Test .edf file parsing when DatasetName is missing."""
        edf_content = "Setup.RawImageStackExt=st\n"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            edf_file = tmpdir / "test.edf"

            with open(edf_file, "w") as f:
                f.write(edf_content)

            with pytest.raises(ValueError, match=r"Setup.DatasetName not found"):
                parse_edf(tmpdir)


class TestMainRead:
    """Test main read function."""

    def test_read(self, tmp_path):
        """Every file ends up in its columns, with NaN for images it leaves out."""
        with mrcfile.new(tmp_path / "TS_001.st") as mrc:
            mrc.set_data(np.zeros((4, 2, 2), dtype=np.float32))
        (tmp_path / "TS_001.edf").write_text(
            "Setup.DatasetName=TS_001\n"
            "Setup.RawImageStackExt=st\n"
            "Setup.ImageRotationA=83.9\n"
            "Setup.AxisA.ExcludeProjections=1,3-4\n"
        )
        (tmp_path / "TS_001.rawtlt").write_text("-60.5\n-58.2\n-56.1\n-54.3\n")
        (tmp_path / "TS_001.tlt").write_text("-60.0\n-58.0\n")
        (tmp_path / "TS_001.xf").write_text("1 2 3 4 5 6\n1.1 2.1 3.1 4.1 5.1 6.1\n")
        (tmp_path / "tilt.com").write_text("XAXISTILT -1.65\n")

        with pytest.warns(RuntimeWarning, match=r"Skipping .*TS_001\.xtilt"):
            df = read(tmp_path)

        nan = np.nan
        expected = pd.DataFrame(
            {
                "image_path": [f"TS_001.st[{i}]" for i in range(4)],
                "idx_tilt": [0, 1, 2, 3],
                "tilt_axis_angle": 83.9,
                "rawtlt": [-60.5, -58.2, -56.1, -54.3],
                "tlt": [-60.0, -58.0, nan, nan],
                "xtilt": [nan] * 4,
                "xaxistilt": -1.65,
                "xf_a11": [1.0, 1.1, nan, nan],
                "xf_a12": [2.0, 2.1, nan, nan],
                "xf_a21": [3.0, 3.1, nan, nan],
                "xf_a22": [4.0, 4.1, nan, nan],
                "xf_dx": [5.0, 5.1, nan, nan],
                "xf_dy": [6.0, 6.1, nan, nan],
                "excluded": [True, False, True, True],
            }
        )
        pd.testing.assert_frame_equal(df, expected)

    def test_read_invalid_directory(self):
        """Test read with invalid directory."""
        with pytest.raises(ValueError, match="Directory does not exist"):
            read("/nonexistent/path")


TS_001 = Path(__file__).parent.parent / "test_data" / "TS_001"


class TestWrite:
    """Test writing files, and making the transforms to write."""

    def test_same_bytes_as_imod(self, tmp_path):
        """Files read and written again are the same as those IMOD wrote."""
        out = tmp_path / "out"
        for suffix in (".tlt", ".xtilt"):
            etomofiles.write_tlt(out, read_tlt(TS_001 / f"TS_001{suffix}"))
            assert out.read_bytes() == (TS_001 / f"TS_001{suffix}").read_bytes()

        file = TS_001 / "TS_001.xf"
        etomofiles.write_xf(out, read_xf(file))
        assert out.read_bytes() == file.read_bytes()
        for yx in (False, True):
            etomofiles.write_xf(out, etomofiles.df_to_xf(file, yx=yx), yx=yx)
            assert out.read_bytes() == file.read_bytes()

    def test_images_without_transform_get_identity(self, tmp_path):
        xf = np.array([[[0.0, 1.0, 5.0], [-1.0, 0.0, 6.0]], np.eye(2, 3) * 2])
        etomofiles.write_xf(tmp_path / "a.xf", xf, idx_tilt=[3, 1], n_images=5)
        expected = np.tile(np.eye(2, 3), (5, 1, 1))
        expected[[3, 1]] = xf
        np.testing.assert_array_equal(etomofiles.df_to_xf(tmp_path / "a.xf"), expected)

    @pytest.mark.parametrize(
        ("xf", "kwargs", "match"),
        [
            (np.zeros((2, 3)), {}, "shape"),
            (np.zeros((4, 3, 2)), {}, "shape"),
            (np.full((1, 6), np.nan), {}, "NaN"),
            (np.zeros((2, 6)), {"idx_tilt": [0, 1]}, "together"),
            (np.zeros((2, 6)), {"n_images": 2}, "together"),
            (np.zeros((2, 6)), {"idx_tilt": [0], "n_images": 2}, "2 transforms"),
            (np.zeros((2, 6)), {"idx_tilt": [1, 1], "n_images": 2}, "duplicates"),
            (np.zeros((2, 6)), {"idx_tilt": [0, 2], "n_images": 2}, "between"),
            (np.zeros((2, 6)), {"idx_tilt": [-1, 0], "n_images": 2}, "between"),
        ],
    )
    def test_bad_xf_is_not_written(self, tmp_path, xf, kwargs, match):
        with pytest.raises(ValueError, match=match):
            etomofiles.write_xf(tmp_path / "a.xf", xf, **kwargs)
        assert not (tmp_path / "a.xf").exists()

    @pytest.mark.parametrize("angles", [[1.0, np.nan], [[1.0, 2.0]]])
    def test_bad_tlt_is_not_written(self, tmp_path, angles):
        with pytest.raises(ValueError, match="angles"):
            etomofiles.write_tlt(tmp_path / "a.tlt", angles)
        assert not (tmp_path / "a.tlt").exists()

    def test_alignment_convention(self):
        """The point at the shifts goes to the centre and the tilt axis to y."""
        rotation, shift = 84.0, np.array([30.0, -12.0])
        ((matrix, translation),) = [
            (m[:, :2], m[:, 2]) for m in etomofiles.alignment_to_xf(rotation, [shift])
        ]
        # counterclockwise from y, with x to the right and y up
        axis = np.array([-np.sin(np.deg2rad(84)), np.cos(np.deg2rad(84))])
        np.testing.assert_allclose(matrix @ shift + translation, 0, atol=1e-12)
        np.testing.assert_allclose(
            matrix @ (shift + axis) + translation, [0, 1], atol=1e-12
        )

    @pytest.mark.parametrize("yx", [False, True])
    def test_alignment_round_trip(self, yx):
        rng = np.random.default_rng(0)
        rotation, shifts = rng.uniform(-180, 180, 9), rng.normal(size=(9, 2)) * 100
        xf = etomofiles.alignment_to_xf(rotation, shifts, yx=yx)
        rotation_out, shifts_out = etomofiles.xf_to_alignment(xf, yx=yx)
        np.testing.assert_allclose(rotation_out, rotation)
        np.testing.assert_allclose(shifts_out, shifts)

    def test_alignment_yx_is_the_same_transform(self):
        shifts = np.array([[30.0, -12.0], [1.0, 2.0]])
        xy = etomofiles.alignment_to_xf(84.0, shifts)
        yx = etomofiles.alignment_to_xf(84.0, shifts[:, ::-1], yx=True)
        np.testing.assert_allclose(yx, xy[:, ::-1, [1, 0, 2]])

    def test_alignment_of_imod_file(self):
        """IMOD's matrices are rotations close to the nominal tilt axis (83.9)."""
        xf = etomofiles.df_to_xf(TS_001 / "TS_001.xf")
        rotation, shifts = etomofiles.xf_to_alignment(xf)
        np.testing.assert_allclose(rotation, 84.1, atol=0.2)
        np.testing.assert_allclose(
            etomofiles.alignment_to_xf(rotation, shifts), xf, atol=1e-5
        )

    def test_magnification_does_not_change_alignment(self):
        """The rotation and shifts are those of the matrix without its scale."""
        shifts = np.array([[30.0, -12.0]])
        xf = etomofiles.alignment_to_xf(84.0, shifts) * 1.05
        rotation_out, shifts_out = etomofiles.xf_to_alignment(xf)
        np.testing.assert_allclose(rotation_out, 84.0)
        np.testing.assert_allclose(shifts_out, shifts)


class TestRealDataIntegration:
    """Integration tests using real etomo data files."""

    def test_read_real_etomo_data(self):
        """Test reading real etomo data from test directory."""
        df = read(TS_001)

        # Verify DataFrame structure
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

        expected_columns = [
            "image_path",
            "idx_tilt",
            "tilt_axis_angle",
            "rawtlt",
            "tlt",
            "xtilt",
            "xaxistilt",
            "xf_a11",
            "xf_a12",
            "xf_a21",
            "xf_a22",
            "xf_dx",
            "xf_dy",
            "excluded",
        ]
        assert list(df.columns) == expected_columns

        # Verify data types and content
        assert pd.api.types.is_string_dtype(df["image_path"])
        assert df["idx_tilt"].dtype in ["int64", "int32"]
        assert all(df["image_path"].str.contains("TS_001.st\\[\\d+\\]", regex=True))

        # Verify we have some actual data (not all NaN)
        assert df["rawtlt"].notna().sum() > 0
        assert df["tlt"].notna().sum() > 0
        assert df["xf_a11"].notna().sum() > 0


if __name__ == "__main__":
    pytest.main([__file__])
