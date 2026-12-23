from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

import pandas as pd
import pytest

from mdocfile.data_models import Mdoc, MdocGlobalData, MdocSectionData

GLOBAL_DATA_EXAMPLE = r"""PixelSpacing = 5.4
ImageFile = TS_01.mrc
ImageSize = 924 958
DataMode = 1
"""


def test_global_data_from_lines():
    lines = GLOBAL_DATA_EXAMPLE.split("\n")
    data = MdocGlobalData.from_lines(lines)
    assert isinstance(data, MdocGlobalData)
    assert data.PixelSpacing == 5.4
    assert data.ImageFile == Path("TS_01.mrc")
    assert data.DataMode == 1


SECTION_DATA_EXAMPLE = r"""[ZValue = 0]
TiltAngle = 0.000999877
StagePosition = 20.7936 155.287
StageZ = 163.803
Magnification = 105000
Intensity = 0.00900259
ExposureDose = 0
PixelSpacing = 5.4
SpotSize = 8
Defocus = 2.68083
ImageShift = -0.0108126 -0.121079
RotationAngle = 175.3
ExposureTime = 0.8
Binning = 0.5
CameraIndex = 2
DividedBy2 = 1
MagIndex = 31
MinMaxMean = 5 1403 623.699
TargetDefocus = -4
SubFramePath = D:\DATA\Flo\HGK149_20151130\frames\TS_01_000_0.0.mrc
NumSubFrames = 8
DateTime = 30-Nov-15  15:21:38
"""


def test_section_data_from_lines():
    lines = SECTION_DATA_EXAMPLE.split("\n")
    data = MdocSectionData.from_lines(lines)
    assert isinstance(data, MdocSectionData)
    assert data.TiltAngle == 0.000999877
    assert data.StagePosition == (20.7936, 155.287)
    assert data.StageZ == 163.803
    assert data.Magnification == 105000
    assert data.Intensity == 0.009002590
    assert data.ExposureDose == 0
    assert data.PixelSpacing == 5.4
    assert data.SpotSize == 8
    assert data.Defocus == 2.68083
    assert data.ImageShift == (-0.0108126, -0.121079)
    assert data.RotationAngle == 175.3
    assert data.ExposureTime == 0.8
    assert data.Binning == 0.5
    assert data.CameraIndex == 2
    assert data.DividedBy2 is True
    assert data.MagIndex == 31
    assert data.MinMaxMean == (5, 1403, 623.699)
    assert data.TargetDefocus == -4
    assert data.SubFramePath == PureWindowsPath(
        r"D:\DATA\Flo\HGK149_20151130\frames\TS_01_000_0.0.mrc"
    )
    assert data.NumSubFrames == 8
    assert data.DateTime == "30-Nov-15  15:21:38"


def test_mdoc_from_tilt_series_mdoc_file(tilt_series_mdoc_file):
    mdoc = Mdoc.from_file(tilt_series_mdoc_file)
    assert isinstance(mdoc, Mdoc)
    assert len(mdoc.titles) == 2
    assert mdoc.global_data.PixelSpacing == 5.4
    assert len(mdoc.section_data) == 41


def test_to_string_is_valid_mdoc(tilt_series_mdoc_file):
    mdoc = Mdoc.from_file(tilt_series_mdoc_file)
    with NamedTemporaryFile() as tmp:
        tmp.write(mdoc.to_string().encode())
        tmp.flush()
        mdoc2 = Mdoc.from_file(tmp.name)
    mdoc_dict = mdoc.section_data[0].model_dump()
    mdoc2_dict = mdoc2.section_data[0].model_dump()
    for (k1, v1), (k2, v2) in zip(mdoc_dict.items(), mdoc2_dict.items(), strict=False):
        assert v1 == v2
        assert k1 == k2


@pytest.mark.parametrize(
    "mdoc_file_fixture",
    [
        "frame_set_single_mdoc_file",
        "frame_set_multiple_mdoc_file",
        "montage_section_mdoc_file",
        "montage_section_multiple_mdoc_file",
    ],
)
def test_to_string_keeps_section_headers(mdoc_file_fixture, request):
    """FrameSet and MontSection sections are written with their own header."""
    mdoc_file = request.getfixturevalue(mdoc_file_fixture)
    mdoc = Mdoc.from_file(mdoc_file)
    mdoc_string = mdoc.to_string()
    assert "[ZValue = None]" not in mdoc_string

    with open(mdoc_file) as f:
        headers = [
            line.strip()
            for line in f
            if line.startswith(("[ZValue", "[MontSection", "[FrameSet"))
        ]
    written_headers = [
        line
        for line in mdoc_string.split("\n")
        if line.startswith(("[ZValue", "[MontSection", "[FrameSet"))
    ]
    assert written_headers == headers

    mdoc2 = Mdoc.from_string(mdoc_string)
    assert len(mdoc2.section_data) == len(mdoc.section_data)
    for section, section2 in zip(mdoc.section_data, mdoc2.section_data, strict=False):
        assert section2.ZValue == section.ZValue
        assert section2.MontSection == section.MontSection
        assert section2.FrameSet == section.FrameSet


def test_section_data_from_path():
    some_path = Path("bla.tif")
    section = MdocSectionData(SubFramePath=some_path)
    assert section.SubFramePath == some_path
    assert f"SubFramePath = {some_path}" in section.to_string()


def test_fieldname_alias_mapping():
    """Test that aliased field names are mapped to canonical names."""
    lines = """[ZValue = 0]
TiltAngle = 5.0
FrameDosesAndNumber = 2.5 10 3.0 20
""".split("\n")

    section = MdocSectionData.from_lines(lines)

    # Should be accessible via canonical name
    assert section.FrameDosesAndNumbers is not None
    assert section.FrameDosesAndNumbers == [(2.5, 10), (3.0, 20)]

    # to_string should output the alias FrameDosesAndNumber due to serialize_by_alias
    assert "FrameDosesAndNumber = 2.5 10 3.0 20" in section.to_string()

    # Keeps orig
    section = MdocSectionData.from_lines(
        """[ZValue = 0]
TiltAngle = 5.0
FrameDosesAndNumbers = 2.5 10 3.0 20
""".split("\n")
    )
    # to_string should output the alias FrameDosesAndNumber due to serialize_by_alias
    assert "FrameDosesAndNumbers = 2.5 10 3.0 20" in section.to_string()


def test_extra_fields_round_trip():
    """Test that unknown fields are preserved through full Mdoc round-trip."""
    mdoc_str = """DataMode = 1
ImageFile = test.mrc

[ZValue = 0]
TiltAngle = 5.0
CountsPerElectron = 42.0
UnknownCustomField = some_value
"""

    mdoc = Mdoc.from_string(mdoc_str)

    # Extra fields stored in model_extra
    assert mdoc.section_data[0].model_extra["CountsPerElectron"] == "42.0"
    assert mdoc.section_data[0].model_extra["UnknownCustomField"] == "some_value"

    # Round-trip preserves extra fields
    mdoc2 = Mdoc.from_string(mdoc.to_string())
    assert mdoc2.section_data[0].model_extra["CountsPerElectron"] == "42.0"
    assert mdoc2.section_data[0].model_extra["UnknownCustomField"] == "some_value"


def test_dataframe_alias_mapping():
    """Test that aliased field names work through dataframe round-trip."""
    mdoc_str = """DataMode = 1
ImageFile = test.mrc

[ZValue = 0]
TiltAngle = 5.0
FrameDosesAndNumber = 2.5 10 3.0 20
"""

    mdoc = Mdoc.from_string(mdoc_str)
    df = mdoc.to_dataframe()

    # Dataframe should have the alias it came as
    assert "FrameDosesAndNumber" in df.columns

    # Round-trip through dataframe
    assert Mdoc.from_dataframe(df).section_data[0].FrameDosesAndNumbers == [
        (2.5, 10),
        (3.0, 20),
    ]


def test_dataframe_extra_fields_round_trip():
    """Test that extra fields survive dataframe round-trip."""
    mdoc_str = """DataMode = 1
ImageFile = test.mrc

[ZValue = 0]
TiltAngle = 5.0
CountsPerElectron = 42.0
UnknownCustomField = some_value
"""

    mdoc = Mdoc.from_string(mdoc_str)
    df = mdoc.to_dataframe()

    # Extra fields should be columns in dataframe
    assert "CountsPerElectron" in df.columns
    assert "UnknownCustomField" in df.columns
    assert df["CountsPerElectron"].iloc[0] == "42.0"
    assert df["UnknownCustomField"].iloc[0] == "some_value"

    # Round-trip through dataframe preserves extra fields
    mdoc2 = Mdoc.from_dataframe(df)
    assert mdoc2.section_data[0].model_extra["CountsPerElectron"] == "42.0"
    assert mdoc2.section_data[0].model_extra["UnknownCustomField"] == "some_value"


@pytest.mark.parametrize(
    "header, sections, expected",
    [
        ("", ["PixelSpacing = 2.5", "PixelSpacing = 2.5"], [2.5, 2.5]),
        ("", ["PixelSpacing = 2.5", "PixelSpacing = 2.6"], [2.5, 2.6]),
        ("", ["", "PixelSpacing = 2.6"], [None, 2.6]),
        ("PixelSpacing = 5", ["", ""], [5, 5]),
        ("PixelSpacing = 5", ["PixelSpacing = 2.5", ""], [2.5, 5]),
    ],
)
def test_dataframe_keeps_per_section_global_keys(header, sections, expected):
    """A section's own PixelSpacing is kept, and otherwise taken from the header."""
    mdoc_str = f"DataMode = 1\n{header}\n\n" + "\n\n".join(
        f"[ZValue = {i}]\n{section}" for i, section in enumerate(sections)
    )
    df = Mdoc.from_string(mdoc_str).to_dataframe()
    round_trip = Mdoc.from_string(Mdoc.from_dataframe(df).to_string()).to_dataframe()
    for result in (df, round_trip):
        spacings = [None if pd.isna(v) else v for v in result["PixelSpacing"]]
        assert spacings == expected


def test_to_string_writes_integers_booleans_and_nan_like_serialem(
    montage_section_mdoc_file,
):
    """Values are written in a form IMOD can parse: integer keys without a
    decimal point, booleans as 0/1 and NaN as NaN."""
    mdoc = Mdoc.from_file(montage_section_mdoc_file)
    lines = mdoc.to_string().split("\n")
    assert "Montage = 1" in lines
    assert "PieceCoordinates = 0 3400 0" in lines
    assert "Magnification = 135" in lines
    assert "SpotSize = 7" in lines
    assert "DividedBy2 = 1" in lines
    assert not any(line.endswith(("True", "False")) for line in lines)

    section = MdocSectionData.from_lines(
        """[ZValue = 0]
CameraLength = NaN
FilterSlitAndLoss = NaN NaN
FrameDosesAndNumber = NaN -1
""".split("\n")
    )
    lines = section.to_string().split("\n")
    assert "CameraLength = NaN" in lines
    assert "FilterSlitAndLoss = NaN NaN" in lines
    assert "FrameDosesAndNumber = NaN -1" in lines


def test_empty_subframe_path_is_none():
    """Thermo Fisher Tomography writes 'SubFramePath = ' when no frames were saved."""
    section = MdocSectionData.from_lines(
        """[ZValue = 0]
TiltAngle = 0.00
SubFramePath =
NumSubFrames = 0
""".split("\n")
    )
    assert section.SubFramePath is None
    assert "SubFramePath = ." not in section.to_string()
