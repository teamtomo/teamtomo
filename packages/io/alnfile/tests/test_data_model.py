import pandas as pd

from alnfile.data_model import (
    AlnData,
    PatchAlignmentParameters,
    TiltImageAlignmentParameters,
)
from alnfile.df_utils import local_alignments_to_dataframe


def test_from_file_with_local(file_with_local):
    """Test loading AlnFile from file with local alignment."""
    aln = AlnData.from_file(file_with_local)

    assert isinstance(aln, AlnData)
    assert aln.NumPatches > 0
    assert len(aln.GlobalAlignments) > 0
    assert len(aln.LocalAlignments) > 0
    assert len(aln.DarkFrames) > 0  # This file has dark frames


def test_from_file_no_local(file_no_local):
    """Test loading AlnFile from file without local alignment."""
    aln = AlnData.from_file(file_no_local)

    assert isinstance(aln, AlnData)
    assert aln.NumPatches == 0
    assert len(aln.GlobalAlignments) > 0
    assert len(aln.LocalAlignments) == 0
    assert len(aln.DarkFrames) == 0  # This file has no dark frames


def test_get_local_alignments_no_data(file_no_local):
    """Test getting local alignments as DataFrame when no data exists."""
    aln = AlnData.from_file(file_no_local)
    df = local_alignments_to_dataframe(aln.LocalAlignments)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    expected_cols = [
        "sec_idx",
        "patch_idx",
        "center_x",
        "center_y",
        "shift_x",
        "shift_y",
        "is_reliable",
    ]
    assert list(df.columns) == expected_cols


def test_global_alignment_info_from_string():
    """Test parsing GlobalAlignmentParameters from string."""
    line = "    1   -95.4040    1.00000      9.220    103.933     1.00     1.00     1.00     0.00    -63.20"  # noqa: E501
    info = TiltImageAlignmentParameters.from_string(line)

    assert info.sec == 1
    assert abs(info.rot - (-95.4040)) < 1e-4
    assert abs(info.gmag - 1.00000) < 1e-5
    assert abs(info.tx - 9.220) < 1e-3
    assert abs(info.ty - 103.933) < 1e-3
    assert abs(info.tilt - (-63.20)) < 1e-2


def test_local_alignment_info_from_string():
    """Test parsing LocalAlignmentParameters from string."""
    line = "   0   0 -1537.16  -1363.14     -6.93    -36.22   1.0"
    info = PatchAlignmentParameters.from_string(line)

    assert info.sec_idx == 0
    assert info.patch_idx == 0
    assert abs(info.center_x - (-1537.16)) < 1e-2
    assert abs(info.center_y - (-1363.14)) < 1e-2
    assert abs(info.shift_x - (-6.93)) < 1e-2
    assert abs(info.shift_y - (-36.22)) < 1e-2
    assert abs(info.is_reliable - 1.0) < 1e-1
