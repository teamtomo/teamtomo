"""The TIFF structure of an EER file: where its frames are, and their encoding.

An EER movie is a (usually Big)TIFF file with one page per frame, each holding
the compressed bitstream of the frame in one strip (compression 65000, 65001 or
65002). Some files start with a page holding an uncompressed, integrated image,
which is not a frame. Only the tags that locate and describe the bitstreams are
read, and the XML metadata of the first page.
"""

from std.collections import Set

from .files import FileWindow

comptime _WIDTH = 256
comptime _LENGTH = 257
comptime _COMPRESSION = 259
comptime _STRIP_OFFSETS = 273
comptime _ORIENTATION = 274
comptime _STRIP_BYTE_COUNTS = 279
comptime _FIRST_XML = 65001
comptime _LAST_XML = 65006
comptime _RLE_BITS = 65007
comptime _HORZ_BITS = 65008
comptime _VERT_BITS = 65009


@fieldwise_init
struct EERLayout(Copyable, Movable):
    """Where the frames of an EER file are, and how they are encoded."""

    var file_size: Int
    var height: Int
    var width: Int
    var compression: Int
    var skipbits: Int
    """Bits of a run length."""
    var horzbits: Int
    """Bits of an event's horizontal position within its pixel."""
    var vertbits: Int
    """Bits of an event's vertical position within its pixel."""
    var orientation: Int
    """TIFF orientation tag of the first frame, 1 (top left) if it has none."""
    var frame_offsets: List[Int]
    """Where the bitstream of each frame starts in the file."""
    var frame_sizes: List[Int]
    """Bytes in the bitstream of each frame."""
    var metadata_xml: List[String]

    def n_frames(self) -> Int:
        return len(self.frame_offsets)


@fieldwise_init
struct _Entry(Copyable, Movable):
    """One tag of a page."""

    var tag: Int
    var type: Int
    var count: Int
    var value_at: Int  # in the file


def _type_size(type: Int) -> Int:
    """Bytes per item of a TIFF field type; 1 if it is not known."""
    if type in (3, 8):
        return 2
    if type in (4, 9, 11, 13):
        return 4
    if type in (5, 10, 12, 16, 17, 18):
        return 8
    return 1


struct _Tiff(Movable):
    var file: FileWindow
    var big_endian: Bool
    var offset_size: Int  # 4 in a classic TIFF file, 8 in a BigTIFF one
    var first_page: Int

    def __init__(out self, var file: FileWindow) raises:
        self.file = file^
        if self.file.size < 16:
            raise Error(self.file.path, " is too small to be a TIFF file")
        var order = self.file.uint(0, 2, True)
        if order != 0x4949 and order != 0x4D4D:  # II, MM
            raise Error(self.file.path, " is not a TIFF file")
        self.big_endian = order == 0x4D4D
        var version = self.file.uint(2, 2, self.big_endian)
        if version != 42 and version != 43:
            raise Error(
                self.file.path, " is not a TIFF file (version ", version, ")"
            )
        self.offset_size = 4 if version == 42 else 8
        self.first_page = self.file.uint(
            self.offset_size, self.offset_size, self.big_endian
        )

    def uint(mut self, offset: Int, width: Int) raises -> Int:
        return self.file.uint(offset, width, self.big_endian)

    def page(mut self, offset: Int) raises -> Tuple[List[_Entry], Int]:
        """The tags of the page at `offset`, and where the next page is."""
        var count_size = 2 if self.offset_size == 4 else 8
        var entry_size = 4 + 2 * self.offset_size
        var n = self.uint(offset, count_size)
        var at = offset + count_size
        # in one read; also refuses an absurd count before it is looped over
        if n < 0 or n > self.file.size // entry_size:
            raise Error(self.file.path, " has a damaged page")
        _ = self.file.locate(at, n * entry_size + self.offset_size)
        var entries = List[_Entry](capacity=n)
        for _ in range(n):
            var type = self.uint(at + 2, 2)
            var count = self.uint(at + 4, self.offset_size)
            var value_at = at + 4 + self.offset_size
            # a value too long for its field is elsewhere, and the field says
            # where
            if count > self.offset_size // _type_size(type):
                value_at = self.uint(value_at, self.offset_size)
            entries.append(_Entry(self.uint(at, 2), type, count, value_at))
            at += entry_size
        return entries^, self.uint(at, self.offset_size)

    def integer(
        mut self, entries: List[_Entry], tag: Int, default: Optional[Int] = None
    ) raises -> Int:
        """The first value of an integer tag."""
        for entry in entries:
            if entry.tag == tag:
                if entry.type not in (1, 3, 4, 13, 16, 18) or entry.count < 1:
                    raise Error(
                        "tag ", tag, " of ", self.file.path, " is no integer"
                    )
                return self.uint(entry.value_at, _type_size(entry.type))
        if not default:
            raise Error("a frame of ", self.file.path, " has no tag ", tag)
        return default.value()

    def count(self, entries: List[_Entry], tag: Int) -> Int:
        for entry in entries:
            if entry.tag == tag:
                return entry.count
        return 0

    def into_file(deinit self) -> FileWindow:
        return self.file^

    def xml(mut self, entries: List[_Entry]) raises -> List[String]:
        """The tags of a page that hold `<metadata>` XML."""
        var found = List[String]()
        for entry in entries:
            if _FIRST_XML <= entry.tag <= _LAST_XML:
                var at = self.file.locate(entry.value_at, entry.count)
                var text = String(
                    from_utf8_lossy=Span(self.file.bytes)[at : at + entry.count]
                )
                if text.startswith("<metadata>"):
                    found.append(text^)
        return found^


def _code_bits(
    mut tiff: _Tiff, entries: List[_Entry], compression: Int
) raises -> Tuple[Int, Int, Int]:
    """Bits of a run length, and of a horizontal and a vertical position."""
    if compression == 65000:
        return 8, 2, 2
    if compression == 65001:
        return 7, 2, 2
    return (
        tiff.integer(entries, _RLE_BITS, 7),
        tiff.integer(entries, _HORZ_BITS, 2),
        tiff.integer(entries, _VERT_BITS, 2),
    )


def read_layout(var file: FileWindow) raises -> Tuple[EERLayout, FileWindow]:
    """The layout of an EER file, and the file back, with what it has read."""
    var tiff = _Tiff(file^)
    var path = tiff.file.path
    var size = tiff.file.size
    var layout = EERLayout(
        size, 0, 0, 0, 0, 0, 0, 1, List[Int](), List[Int](), List[String]()
    )
    var n_pages = 0
    var seen = Set[Int]()
    var at = tiff.first_page
    while at != 0 and at not in seen:
        seen.add(at)
        var page = tiff.page(at)
        ref entries = page[0]
        if n_pages == 0:
            layout.metadata_xml = tiff.xml(entries)
        n_pages += 1
        at = page[1]
        var compression = tiff.integer(entries, _COMPRESSION, 1)
        if not 65000 <= compression <= 65002:
            if layout.n_frames() > 0:
                raise Error(
                    "page ",
                    n_pages - 1,
                    " of ",
                    path,
                    " has compression ",
                    compression,
                    ", which is not EER",
                )
            continue  # an integrated image before the frames
        var width = tiff.integer(entries, _WIDTH)
        var height = tiff.integer(entries, _LENGTH)
        if layout.n_frames() == 0:
            layout.width = width
            layout.height = height
            layout.compression = compression
            var bits = _code_bits(tiff, entries, compression)
            layout.skipbits = bits[0]
            layout.horzbits = bits[1]
            layout.vertbits = bits[2]
            layout.orientation = tiff.integer(entries, _ORIENTATION, 1)
        elif (
            width != layout.width
            or height != layout.height
            or compression != layout.compression
        ):
            raise Error("the frames of ", path, " differ in shape or encoding")
        if tiff.count(entries, _STRIP_OFFSETS) != 1:
            raise Error(
                "the frames of ",
                path,
                " are in several strips, which is not",
                " supported",
            )
        var offset = tiff.integer(entries, _STRIP_OFFSETS)
        var n_bytes = tiff.integer(entries, _STRIP_BYTE_COUNTS)
        if offset < 0 or n_bytes < 0 or offset > size - n_bytes:
            raise Error("a frame of ", path, " is beyond the end of the file")
        layout.frame_offsets.append(offset)
        layout.frame_sizes.append(n_bytes)
    if layout.n_frames() == 0:
        raise Error(path, " has no EER-compressed frames")
    _check_encoding(path, layout)
    return layout^, tiff^.into_file()


def _check_encoding(path: String, layout: EERLayout) raises:
    """The decoder's own limits: a code in one load, a pixel in 31 bits."""
    var bits = (layout.skipbits, layout.horzbits, layout.vertbits)
    if (
        not 1 <= bits[0] <= 16
        or not 0 <= bits[1] <= 8
        or not 0 <= bits[2] <= 8
        or layout.height < 1
        or layout.width < 1
        or layout.height >= (1 << 31) // layout.width
    ):
        raise Error(
            path,
            " has unsupported frames: ",
            layout.height,
            " x ",
            layout.width,
            " pixels, codes of ",
            bits[0],
            " + ",
            bits[1],
            " + ",
            bits[2],
            " bits",
        )
