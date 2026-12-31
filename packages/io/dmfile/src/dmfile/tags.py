"""The tags of a DM file: a tree of named values.

A DM3 or DM4 file is a header and one group of tags. A group holds tags, each
with a name, that may be empty, and that are groups or data in turn. All that
describes the tree is big-endian; the data has a byte order of its own, given in
the header. The two versions differ in the width of sizes and counts, 4 or 8
bytes, and in that a DM4 tag says how many bytes it takes.
"""

from __future__ import annotations

import dataclasses
import struct
from typing import Any, Literal

import numpy as np

_GROUP, _DATA = 20, 21
_STRUCT, _STRING, _ARRAY = 15, 18, 20
#: The types of single values, as numpy names them.
_VALUES = {
    2: "i2",
    3: "i4",
    4: "u2",
    5: "u4",
    6: "f4",
    7: "f8",
    8: "?",
    9: "i1",
    10: "u1",
    11: "i8",
    12: "u8",
}
_UINT16 = 4
#: Arrays of more bytes are left in the file.
_LARGE = 64 * 1024
#: More than any struct needs: a larger count is not one.
_LONGEST_DESCRIPTION = 4096


@dataclasses.dataclass(frozen=True)
class ArrayInFile:
    """An array that is left in the file, as images are.

    Attributes
    ----------
    offset
        The byte of the file that it starts at.
    size
        How many values it has.
    dtype
        Their type, with the byte order.
    """

    offset: int
    size: int
    dtype: np.dtype

    @property
    def byte_order(self) -> Literal["<", ">"]:
        """``"<"`` (little-endian, or single bytes) or ``">"``."""
        # numpy gives a struct none: it is that of its fields
        value = self.dtype[0] if self.dtype.names else self.dtype
        return ">" if value.str[0] == ">" else "<"


class TagReader:
    """Reads the tags from the bytes of a file, from the first on.

    ``version``, 3 or 4, is there after `read`.
    """

    version: Literal[3, 4]

    def __init__(self, data: Any) -> None:
        self._data = data
        self._at = 0
        self._order: Literal["<", ">"] = "<"
        self._size_format = ">I"

    def read(self) -> dict[str, Any]:
        """All tags of the file, as nested dicts and lists."""
        try:
            (version,) = self._unpack(">I")
            if version not in (3, 4):
                raise ValueError("not a DM3 or DM4 file")
            self.version = version
            self._size_format = ">Q" if version == 4 else ">I"
            self._size()  # of the file
            (little_endian,) = self._unpack(">I")
            if little_endian not in (0, 1):
                raise ValueError("not a DM3 or DM4 file")
            self._order = "<" if little_endian else ">"
            tags = self._group()
        except (struct.error, RecursionError) as error:
            raise ValueError("the file ends within its tags, or is damaged") from error
        # DigitalMicrograph names all tags at the top
        return tags if isinstance(tags, dict) else _by_position(tags)

    def _unpack(self, format_: str) -> tuple[Any, ...]:
        values = struct.unpack_from(format_, self._data, self._at)
        self._at += struct.calcsize(format_)
        return values

    def _size(self) -> int:
        return int(self._unpack(self._size_format)[0])

    def _skip(self, count: int) -> int:
        """Pass over some bytes, that must be there, and say where they start."""
        start = self._at
        if count > len(self._data) - start:
            raise ValueError("the file ends before its data does")
        self._at += count
        return start

    def _group(self) -> dict[str, Any] | list[Any]:
        """The tags of a group: a list if none has a name, else a dict."""
        self._unpack(">2B")  # sorted? open?
        names: list[str] = []
        values: list[Any] = []
        for _ in range(self._size()):
            kind, length = self._unpack(">BH")
            start = self._skip(length)
            names.append(self._data[start : start + length].decode("latin-1"))
            if self.version == 4:
                self._size()  # of the tag
            if kind == _GROUP:
                values.append(self._group())
            elif kind == _DATA:
                values.append(self._value(names[-1]))
            else:
                raise ValueError(f"damaged: there is no tag type {kind}")
        if names and not any(names):
            return values
        tags: dict[str, Any] = {}
        for i, (name, value) in enumerate(zip(names, values, strict=True)):
            tags[name or str(i)] = value
        return tags

    def _value(self, name: str) -> Any:
        """The data of a tag, after a description of its type."""
        (mark,) = self._unpack(">4s")
        if mark != b"%%%%":
            raise ValueError("damaged: a tag's data does not start where it should")
        count = self._size()
        if not 0 < count <= _LONGEST_DESCRIPTION:
            raise ValueError(f"damaged: a tag's type has {count} parts")
        description = [self._size() for _ in range(count)]
        if description[0] == _STRING and count == 2:
            start = self._skip(description[1])
            return self._data[start : self._at].decode("utf-16-le", "replace")
        if description[0] == _ARRAY and count >= 3:
            return self._array(name, description[1:-1], description[-1])
        dtype = self._dtype(description)
        start = self._skip(dtype.itemsize)
        return np.frombuffer(self._data[start : self._at], dtype).item()

    def _array(self, name: str, description: list[int], size: int) -> Any:
        dtype = self._dtype(description)
        start = self._skip(size * dtype.itemsize)
        if name == "Data" or self._at - start > _LARGE:
            return ArrayInFile(start, size, dtype)
        data = self._data[start : self._at]
        if description[0] == _UINT16:  # how DigitalMicrograph keeps text
            encoding = "utf-16-le" if self._order == "<" else "utf-16-be"
            return data.decode(encoding, "replace").rstrip("\0")
        return np.frombuffer(data, dtype).astype(dtype.newbyteorder("="))

    def _dtype(self, description: list[int]) -> np.dtype:
        """The type of one value: a number, or a struct of numbers."""
        kinds = description
        if description[0] == _STRUCT:
            # the length of its name, how many fields, then two numbers for each:
            # the length of the field's name, and its type
            kinds = description[4::2]
            if len(description) < 3 or len(kinds) != description[2]:
                raise ValueError("damaged: a struct is not described in full")
        elif len(description) != 1:
            raise ValueError(f"damaged: there is no data type {description}")
        if any(kind not in _VALUES for kind in kinds):
            raise ValueError(f"damaged: there is no data type {description}")
        types = [np.dtype(_VALUES[kind]).newbyteorder(self._order) for kind in kinds]
        if description[0] == _STRUCT:
            return np.dtype([(f"f{i}", type_) for i, type_ in enumerate(types)])
        return types[0]


def _by_position(values: list[Any]) -> dict[str, Any]:
    return {str(i): value for i, value in enumerate(values)}
