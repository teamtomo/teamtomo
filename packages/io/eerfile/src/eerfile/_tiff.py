"""Minimal TIFF reader for the layout of an EER file.

An EER movie is a (usually Big)TIFF file with one page (IFD) per EER frame, each
page holding the compressed bitstream of the frame in one strip (compression
65000, 65001 or 65002). Some files start with a page holding an uncompressed
integrated image (compression 1), which is not a frame.

Decoding needs only where each frame's strip lies, the frame geometry and the
code lengths. This module walks the IFD chain once and reads just those tags,
for all frames at once, instead of materialising a page object per frame. The
XML metadata (tags 65001-65006 of the first page) is returned as raw bytes and
parsed with ``tifffile.eer_xml_metadata``, as tifffile does.
"""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass, field

import numpy as np

EER_COMPRESSIONS = (65000, 65001, 65002)

# TIFF field types -> item size in bytes
_TYPE_SIZE = {
    1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2,
    9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8,
}  # fmt: skip
# integer types -> numpy dtype char
_TYPE_INT = {1: "u1", 3: "u2", 4: "u4", 6: "i1", 8: "i2", 9: "i4", 13: "u4"}
_TYPE_INT |= {16: "u8", 17: "i8", 18: "u8"}

# tags read from every page
_WIDTH, _LENGTH, _COMPRESSION, _ORIENTATION = 256, 257, 259, 274
_STRIP_OFFSETS, _ROWS_PER_STRIP, _STRIP_BYTE_COUNTS = 273, 278, 279
# EER tags: XML metadata (65001-65006), code lengths of compression 65002
_XML_TAGS = range(65001, 65007)
_RLE_BITS, _HORZ_BITS, _VERT_BITS = 65007, 65008, 65009


class EERFormatError(ValueError):
    """The file is not an EER movie this reader understands."""


@dataclass
class EERLayout:
    """Where the frames of an EER file are and how they are encoded.

    ``frame_offsets[i]`` / ``frame_nbytes[i]`` locate the compressed bitstream of
    frame ``i`` in the file. Frames stored in more than one strip are not
    described (``single_strip`` is False); the reference decoder reads those.
    """

    path: str
    file_size: int
    width: int
    height: int
    compression: int
    skipbits: int
    horzbits: int
    vertbits: int
    frame_offsets: np.ndarray  # int64 [n_frames]
    frame_nbytes: np.ndarray  # int64 [n_frames]
    single_strip: bool
    orientation: int = 1  # of the first frame, as in `EERHeader`
    metadata_xml: list[bytes] = field(default_factory=list)
    # the file's bytes (and padding), if it was read whole (`_io.load_layout`)
    data: np.ndarray | None = field(default=None, repr=False)

    @property
    def n_frames(self) -> int:
        """Number of EER frames (pages) in the file."""
        return len(self.frame_offsets)

    def metadata(self) -> dict:
        """EER metadata of the first page, parsed as ``tifffile`` parses it."""
        from tifffile.tifffile import eer_xml_metadata

        result: dict = {}
        for xml in self.metadata_xml:
            result.update(eer_xml_metadata(xml.decode()))
        return result


def code_bits(compression: int, tags: dict[int, int]) -> tuple[int, int, int]:
    """(skip, horizontal, vertical) code lengths in bits, as tifffile reads them."""
    if compression == 65002:
        return (
            int(tags.get(_RLE_BITS, 7)),
            int(tags.get(_HORZ_BITS, 2)),
            int(tags.get(_VERT_BITS, 2)),
        )
    if compression == 65001:
        return 7, 2, 2
    return 8, 2, 2


class _Reader:
    """Typed reads of TIFF structures from a memory map or bytes in memory.

    Plain ``struct``: the IFD walk is per frame, so it is kept to a few
    microseconds per IFD.
    """

    def __init__(self, buf: mmap.mmap | memoryview) -> None:
        self.buf = buf
        bo = bytes(buf[:2])
        if bo == b"II":
            self.bo = "<"
        elif bo == b"MM":
            self.bo = ">"
        else:
            raise EERFormatError("not a TIFF file")
        (version,) = struct.unpack_from(self.bo + "H", buf, 2)
        if version == 42:
            self.first_ifd = struct.unpack_from(self.bo + "I", buf, 4)[0]
            self.count = struct.Struct(self.bo + "H")
            self.entry = struct.Struct(self.bo + "HHI4s")
            self.offset = struct.Struct(self.bo + "I")
        elif version == 43:
            self.first_ifd = struct.unpack_from(self.bo + "Q", buf, 8)[0]
            self.count = struct.Struct(self.bo + "Q")
            self.entry = struct.Struct(self.bo + "HHQ8s")
            self.offset = struct.Struct(self.bo + "Q")
        else:
            raise EERFormatError(f"not a TIFF file (version {version})")
        self.value_size = self.offset.size

    def ifd(self, offset: int) -> tuple[dict[int, tuple[int, int, bytes]], int]:
        """The IFD at ``offset``: ``{tag: (type, count, value field)}``.

        Also returns the offset of the next IFD.
        """
        (n,) = self.count.unpack_from(self.buf, offset)
        start = offset + self.count.size
        end = start + n * self.entry.size
        entries = {
            tag: (typ, count, value)
            for tag, typ, count, value in self.entry.iter_unpack(self.buf[start:end])
        }
        (nxt,) = self.offset.unpack_from(self.buf, end)
        return entries, nxt

    def value(self, entry: tuple[int, int, bytes]) -> bytes:
        """Raw bytes of a tag's value (inline or at its offset)."""
        typ, count, field = entry
        size = _TYPE_SIZE.get(typ, 1) * count
        if size <= self.value_size:
            return field[:size]
        (off,) = self.offset.unpack(field)
        return bytes(self.buf[off : off + size])

    def ints(self, entry: tuple[int, int, bytes]) -> list[int]:
        """Integer values of a tag."""
        kind = _TYPE_INT.get(entry[0])
        if kind is None:
            raise EERFormatError("expected an integer tag")
        raw = self.value(entry)
        size = int(kind[1])
        return list(struct.unpack(f"{self.bo}{len(raw) // size}{_STRUCT[kind]}", raw))


# numpy-style integer kind -> struct format char
_STRUCT = {"u1": "B", "u2": "H", "u4": "I", "u8": "Q", "i1": "b", "i2": "h"}
_STRUCT |= {"i4": "i", "i8": "q"}


def read_layout(path: str | os.PathLike, data: np.ndarray | None = None) -> EERLayout:
    """Parse the IFD chain of an EER file into an `EERLayout`.

    ``data`` is the whole file, if it is in memory already, followed by the
    padding of ``_io``; it is kept in the layout.
    """
    path = os.fspath(path)
    if data is not None:
        from ._io import PAD

        size = len(data) - PAD
        if size < 16:
            raise EERFormatError(f"{path} is too small to be a TIFF file")
        layout = _read_layout(path, size, _Reader(memoryview(data)[:size]))
        layout.data = data
        return layout
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        if size < 16:
            raise EERFormatError(f"{path} is too small to be a TIFF file")
        buf = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        return _read_layout(path, size, _Reader(buf))
    finally:
        buf.close()


def _read_layout(path: str, size: int, r: _Reader) -> EERLayout:
    offsets: list[int] = []
    nbytes: list[int] = []
    single_strip = True
    geometry: tuple[int, int, int] | None = None
    bits: tuple[int, int, int] | None = None
    orientation = 1  # the TIFF default
    xml: list[bytes] = []
    first = True
    offset = r.first_ifd
    seen: set[int] = set()
    while offset and offset not in seen:
        if offset >= size:
            raise EERFormatError(f"IFD offset {offset} is beyond the end of {path}")
        seen.add(offset)
        page, nxt = r.ifd(offset)
        if first:
            # metadata is read from the first page, as tifffile does
            for code in _XML_TAGS:
                if code in page:
                    v = r.value(page[code])
                    if v.startswith(b"<metadata>"):
                        xml.append(v)
            first = False
        compression = r.ints(page[_COMPRESSION])[0] if _COMPRESSION in page else 1
        if compression not in EER_COMPRESSIONS:
            if offsets:
                raise EERFormatError(
                    f"page {len(seen) - 1} of {path} has compression {compression}, "
                    "not EER"
                )
            # an integrated (uncompressed) image before the frames
            offset = nxt
            continue
        width = r.ints(page[_WIDTH])[0]
        length = r.ints(page[_LENGTH])[0]
        if geometry is None:
            geometry = (width, length, compression)
            eer = {
                code: r.ints(page[code])[0]
                for code in (_RLE_BITS, _HORZ_BITS, _VERT_BITS)
                if code in page
            }
            bits = code_bits(compression, eer)
            if _ORIENTATION in page:
                orientation = r.ints(page[_ORIENTATION])[0]
        elif geometry != (width, length, compression):
            raise EERFormatError(f"the frames of {path} differ in shape or encoding")
        strip_offsets = r.ints(page[_STRIP_OFFSETS])
        strip_counts = r.ints(page[_STRIP_BYTE_COUNTS])
        if len(strip_offsets) != 1:
            single_strip = False
        offsets.append(strip_offsets[0])
        nbytes.append(sum(strip_counts))
        offset = nxt
    if geometry is None or bits is None:
        raise EERFormatError(f"{path} has no EER-compressed frames")
    frame_offsets = np.asarray(offsets, dtype=np.int64)
    frame_nbytes = np.asarray(nbytes, dtype=np.int64)
    if np.any(frame_offsets + frame_nbytes > size):
        raise EERFormatError(f"a frame of {path} extends beyond the end of the file")
    return EERLayout(
        path=path,
        file_size=size,
        width=geometry[0],
        height=geometry[1],
        compression=geometry[2],
        skipbits=bits[0],
        horzbits=bits[1],
        vertbits=bits[2],
        frame_offsets=frame_offsets,
        frame_nbytes=frame_nbytes,
        single_strip=single_strip,
        orientation=orientation,
        metadata_xml=xml,
    )
