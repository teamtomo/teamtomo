import logging
import math
from collections.abc import Sequence
from itertools import pairwise
from os import PathLike
from pathlib import Path, PureWindowsPath
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from mdocfile.utils import find_section_entries, find_title_entries

log = logging.getLogger("mdocfile")

# Sections describing a group of ZValue sections. In a dataframe their values are
# in columns named '<section>_<key>', e.g. 'FrameSet_TiltAngle'.
PARENT_SECTIONS = ("FrameSet", "MontSection")


def _is_missing(value: Any) -> bool:
    """Whether a dataframe cell is empty (None or NaN)."""
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


def _format_value(value: Any) -> str:
    """Consistent formatting of SerialEM mdoc values."""
    # NOTE: booleans written as 0/1
    if isinstance(value, bool):
        return str(int(value))

    # NOTE: NaN values written as 'NaN' (not 'nan' or 'None')
    if isinstance(value, float) and math.isnan(value):
        return "NaN"

    # NOTE: tuples/lists written as space-separated values
    if isinstance(value, tuple | list):
        return " ".join(_format_value(el) for el in value)

    return str(value)


class MdocGlobalData(BaseModel):
    """Data model for global data in a SerialEM mdoc file.

    https://bio3d.colorado.edu/SerialEM/hlp/html/about_formats.htm
    """

    model_config = ConfigDict(extra="allow")

    DataMode: int | None = None
    ImageSize: tuple[int, int] | None = None
    Montage: bool | None = None
    ImageSeries: int | None = None
    ImageFile: Path | None = None
    PixelSpacing: float | None = None
    Voltage: float | None = None
    Version: str | None = None

    @field_validator("ImageSize", mode="before")
    @classmethod
    def multi_number_string_to_tuple(cls, value: Any) -> Any:
        """Split a space-separated string into a tuple of strings."""
        if isinstance(value, str):
            value = tuple(value.split())
        return value

    @classmethod
    def from_lines(cls, lines: list[str]) -> "MdocGlobalData":
        """Create global data from the header lines of an mdoc file."""
        lines = [line for line in lines if len(line) > 0]
        key_value_pairs = [
            line.split("=") for line in lines if not line.startswith("[T =")
        ]
        data: dict[str, Any] = {k.strip(): v.strip() for k, v in key_value_pairs}
        return cls(**data)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "MdocGlobalData":
        """Create global data from the first row of an mdoc dataframe."""
        data = {}
        for k in cls.model_fields.keys():
            if k in df.columns:
                data[k] = df[k].iloc[0]
        return cls(**data)

    def to_string(self) -> str:
        """Generate the string representation of the global data."""
        lines = []
        for k, v in self.model_dump().items():
            if v is None:
                continue
            lines.append(f"{k} = {_format_value(v)}")
        return "\n".join(lines)


class MdocSectionData(BaseModel):
    """Data model for section data in a SerialEM mdoc file.

    https://bio3d.colorado.edu/SerialEM/hlp/html/about_formats.htm
    """

    model_config = ConfigDict(extra="allow", validate_by_name=True)
    _used_aliases: dict = PrivateAttr(default_factory=dict)  # field_name -> alias

    # headers
    ZValue: int | None = None
    MontSection: int | None = None
    FrameSet: int | None = None

    # section data
    TiltAngle: float | None = None
    PieceCoordinates: tuple[int, int, int] | None = None
    StagePosition: tuple[float, float] | None = None
    StageZ: float | None = None
    Magnification: int | None = None
    CameraLength: float | None = None
    MagIndex: int | None = None
    Intensity: float | None = None
    SuperMontCoords: tuple[float, float] | None = None
    PixelSpacing: float | None = None
    ExposureDose: float | None = None
    DoseRate: float | None = None
    SpotSize: int | None = None
    Defocus: float | None = None
    TargetDefocus: float | None = None
    ImageShift: tuple[float, float] | None = None
    RotationAngle: float | None = None
    ExposureTime: float | None = None
    Binning: float | None = None
    UsingCDS: bool | None = None
    CameraIndex: int | None = None
    DividedBy2: bool | None = None
    RotationAndFlip: int | None = None
    LowDoseConSet: int | None = None
    MinMaxMean: tuple[float, float, float] | None = None
    PriorRecordDose: float | None = None
    XedgeDxy: tuple[float, float] | tuple[float, float, float] | None = None
    YedgeDxy: tuple[float, float] | tuple[float, float, float] | None = None
    XedgeDxyVS: tuple[float, float] | tuple[float, float, float] | None = None
    YedgeDxyVS: tuple[float, float] | tuple[float, float, float] | None = None
    StageOffsets: tuple[float, float] | None = None
    AlignedPieceCoords: tuple[float, float] | tuple[float, float, float] | None = None
    AlignedPieceCoordsVS: tuple[float, float] | tuple[float, float, float] | None = None
    SubFramePath: PureWindowsPath | Path | None = None
    NumSubFrames: int | None = None
    FrameDosesAndNumbers: Sequence[tuple[float, int]] | None = Field(
        default=None, validation_alias="FrameDosesAndNumber"
    )
    DateTime: str | None = None
    NavigatorLabel: str | None = None
    FilterSlitAndLoss: tuple[float, float] | None = None
    ChannelName: str | None = None
    MultiShotHoleAndPosition: tuple[int, int] | tuple[int, int, int] | None = None
    CameraPixelSize: float | None = None
    Voltage: float | None = None

    @field_validator(
        "PieceCoordinates",
        "SuperMontCoords",
        "ImageShift",
        "MinMaxMean",
        "StagePosition",
        "XedgeDxy",
        "YedgeDxy",
        "XedgeDxyVS",
        "YedgeDxyVS",
        "StageOffsets",
        "AlignedPieceCoords",
        "AlignedPieceCoordsVS",
        "FilterSlitAndLoss",
        "MultiShotHoleAndPosition",
        mode="before",
    )
    @classmethod
    def multi_number_string_to_tuple(cls, value: Any) -> Any:
        """Split a space-separated string into a tuple of strings."""
        if isinstance(value, str):
            value = tuple(value.split())
        return value

    @field_validator("SubFramePath", mode="before")
    @classmethod
    def empty_path_to_none(cls, value: Any) -> Any:
        """Convert an empty 'SubFramePath =' to None, not the directory '.'."""
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("FrameDosesAndNumbers", mode="before")
    @classmethod
    def parse_frame_doses_and_numbers(cls, value: Any) -> Any:
        """Parse 'dose1 num1 dose2 num2 ...' into [(dose1, num1), ...]."""
        if isinstance(value, str):
            parts = value.split()
            return [
                (float(parts[i]), int(parts[i + 1]))
                for i in range(0, len(parts) - 1, 2)
            ]
        return value

    @classmethod
    def from_lines(cls, lines: list[str]) -> "MdocSectionData":
        """Create section data from the lines of one mdoc section."""
        data: dict[str, Any] = {}
        for line in lines:
            line = line.strip().strip("[]")
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            data[k.strip()] = v.strip()

        # Rename aliased fields and track which were used
        used_aliases = {}
        for field_name, field_info in cls.model_fields.items():
            alias = field_info.validation_alias
            if isinstance(alias, str) and alias in data:
                data[field_name] = data.pop(alias)
                used_aliases[field_name] = alias
                log.warning(f"'{alias}' mapped to '{field_name}'")

        inst = cls(**data)
        inst._used_aliases = used_aliases
        return inst

    @classmethod
    def from_dataframe(
        cls, series: pd.Series, section_fields: Sequence[str] = ()
    ) -> "MdocSectionData":
        """Create ZValue section data from one row of an mdoc dataframe.

        Fields that global data also has (PixelSpacing, Voltage) are left to the
        global data, except those named in ``section_fields``.
        """
        return cls(**cls._own_values(series, section_fields))

    @staticmethod
    def _own_values(
        series: pd.Series, section_fields: Sequence[str] = ()
    ) -> dict[str, Any]:
        """Values of a dataframe row that aren't global or of a parent section.

        Fields named in ``section_fields`` are kept even if global data has them.
        """
        skip = {*MdocGlobalData.model_fields, "titles", *PARENT_SECTIONS}
        skip -= {k for k in section_fields if not _is_missing(series.get(k))}
        prefixes = tuple(f"{name}_" for name in PARENT_SECTIONS)
        return {
            k: v
            for k, v in series.items()
            if k not in skip and not k.startswith(prefixes)
        }

    @classmethod
    def parent_from_dataframe(
        cls, series: pd.Series, parent: str, section_fields: Sequence[str] = ()
    ) -> "MdocSectionData | None":
        """Create the FrameSet or MontSection a dataframe row belongs to, if any.

        Without a ZValue, the row's unprefixed values belong to the parent too.
        """
        if _is_missing(series.get(parent)):
            return None
        data = (
            cls._own_values(series, section_fields)
            if _is_missing(series.get("ZValue"))
            else {}
        )
        prefix = f"{parent}_"
        data |= {
            k.removeprefix(prefix): v
            for k, v in series.items()
            if k.startswith(prefix) and not _is_missing(v)
        }
        data[parent] = series[parent]
        return cls(**{k: v for k, v in data.items() if not _is_missing(v)})

    @property
    def parent_type(self) -> str | None:
        """'FrameSet' or 'MontSection' for such a section, None for a ZValue one."""
        for name in PARENT_SECTIONS:
            if getattr(self, name) is not None:
                return name
        return None

    def to_string(self) -> str:
        """Generate the string representation of the section data."""
        data = self.model_dump()
        # A section is headed by whichever of ZValue, MontSection or FrameSet
        # it was read with, e.g. [MontSection = 0] or [FrameSet = 0].
        header_key = "ZValue"
        for key in ("ZValue", "MontSection", "FrameSet"):
            if data[key] is not None:
                header_key = key
                break
        header_value = data.pop(header_key)
        lines = [f"[{header_key} = {header_value}]"]
        for k, v in data.items():
            if v is None:
                continue

            # Use original fieldname if something was aliased
            output_key = self._used_aliases.get(k, k)

            if k == "FrameDosesAndNumbers" and isinstance(v, list):
                v = " ".join(f"{_format_value(d)} {n}" for d, n in v)
            lines.append(f"{output_key} = {_format_value(v)}")
        return "\n".join(lines)


class Mdoc(BaseModel):
    """Data model for a SerialEM mdoc file."""

    titles: list[str]
    global_data: MdocGlobalData
    section_data: list[MdocSectionData]

    @classmethod
    def from_file(cls, filename: str | PathLike) -> "Mdoc":
        """Create an Mdoc from an mdoc file."""
        with open(filename) as file:
            return cls.from_lines(file.readlines())

    @classmethod
    def from_string(cls, string: str) -> "Mdoc":
        """Create an Mdoc from the contents of an mdoc file."""
        lines = string.split("\n")

        return cls.from_lines(lines)

    @classmethod
    def from_lines(cls, file_lines: list[str]) -> "Mdoc":
        """Create an Mdoc from the lines of an mdoc file."""
        lines = [line.strip() for line in file_lines]
        split_idxs = find_section_entries(lines)
        split_idxs.append(len(lines))

        header_lines = lines[0 : split_idxs[0]]
        title_idxs = find_title_entries(header_lines)

        titles = [header_lines[idx] for idx in title_idxs]
        global_data = MdocGlobalData.from_lines(header_lines)
        section_data = [
            MdocSectionData.from_lines(lines[start_idx:end_idx])
            for start_idx, end_idx in pairwise(split_idxs)
        ]

        # Warn about extra fields
        extra_fields = set(global_data.model_extra or {})
        for s in section_data:
            extra_fields.update(s.model_extra or {})
        if extra_fields:
            log.warning(f"Unknown fields will be preserved: {extra_fields}")

        return cls(titles=titles, global_data=global_data, section_data=section_data)

    def _find_parents(self) -> dict[int, list[int]]:
        """Map the index of each ZValue section to those of its parent sections.

        A FrameSet comes before its ZValue sections, a MontSection after them.
        """
        parents: dict[int, list[int]] = {}
        frame_set: list[int] = []
        montage_pieces: list[int] = []
        for idx, section in enumerate(self.section_data):
            if section.parent_type == "FrameSet":
                frame_set = [idx]
            elif section.parent_type == "MontSection":
                for piece in montage_pieces:
                    parents[piece].append(idx)
                montage_pieces = []
            else:
                parents[idx] = list(frame_set)
                montage_pieces.append(idx)
        return parents

    def to_dataframe(self) -> pd.DataFrame:
        """Convert an Mdoc object to a pandas DataFrame.

        There is one row per ZValue section. The values of the FrameSet or
        MontSection it belongs to are repeated on each of its rows, in columns
        prefixed with 'FrameSet_' or 'MontSection_'. A FrameSet or MontSection
        without ZValue sections gets a row of its own.
        """
        # Collect used aliases across all sections
        used_aliases = {}
        for section in self.section_data:
            used_aliases.update(section._used_aliases)

        def to_columns(section: MdocSectionData) -> dict[str, Any]:
            parent = section.parent_type
            columns = {}
            for k, v in section.model_dump().items():
                name = used_aliases.get(k, k)
                if parent is not None and k != parent:
                    name = f"{parent}_{name}"
                columns[name] = v
            return columns

        parents = self._find_parents()
        merged = {idx for parent_idxs in parents.values() for idx in parent_idxs}
        rows = []
        for idx, section in enumerate(self.section_data):
            if idx in merged:
                continue
            row = to_columns(section)
            for parent_idx in parents.get(idx, []):
                row |= to_columns(self.section_data[parent_idx])
            rows.append(row)
        df = pd.DataFrame(rows)

        # add duplicate copies of global data and mdoc file titles to each row of
        # the dataframe - tidy data is easier to analyse. A section's own value
        # takes precedence over the global one.
        for k, v in self.global_data.model_dump().items():
            df[k] = [v if row.get(k) is None else row[k] for row in rows]
        df["titles"] = [self.titles] * len(df)
        df = df.dropna(axis="columns", how="all")
        return df

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "Mdoc":
        """Convert a suitable pandas dataframe to an Mdoc object.

        The dataframe can be generated by the Mdoc.to_dataframe() method.
        """
        # a field of both models is global only if every row has the same value
        section_fields = [
            k
            for k in MdocGlobalData.model_fields.keys() & MdocSectionData.model_fields
            if k in df.columns and df[k].nunique(dropna=False) > 1
        ]
        global_data = MdocGlobalData.from_dataframe(df.drop(columns=section_fields))
        section_data: list[MdocSectionData] = []
        frame_set = montage = None
        for _, row in df.iterrows():
            row_frame_set = MdocSectionData.parent_from_dataframe(
                row, "FrameSet", section_fields
            )
            row_montage = MdocSectionData.parent_from_dataframe(
                row, "MontSection", section_fields
            )
            has_parent = row_frame_set is not None or row_montage is not None
            is_parent_only = has_parent and _is_missing(row.get("ZValue"))

            # consecutive rows with the same parent share one section in the file
            if montage is not None and (is_parent_only or row_montage != montage):
                section_data.append(montage)
            if row_frame_set is not None and (
                is_parent_only or row_frame_set != frame_set
            ):
                section_data.append(row_frame_set)
            if not is_parent_only:
                section_data.append(MdocSectionData.from_dataframe(row, section_fields))
            frame_set, montage = row_frame_set, row_montage
        if montage is not None:
            section_data.append(montage)
        titles = df["titles"].iloc[0]
        return cls(titles=titles, global_data=global_data, section_data=section_data)

    def to_string(self) -> str:
        """Generate the string representation of the Mdoc data."""
        return "\n\n".join(
            [
                self.global_data.to_string(),
                "\n\n".join(self.titles),
                "\n\n".join(section.to_string() for section in self.section_data),
            ]
        )
