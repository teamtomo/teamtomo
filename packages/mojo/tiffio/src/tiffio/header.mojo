"""The structure of a TIFF file: its pages, and where their strips are.

A TIFF file is a chain of pages, each described by a directory of tags: numbers or
text, by the number of the tag. BigTIFF files differ in the width of offsets and
counts, 8 bytes and not 4 (or 2).
"""

from std.math import ceildiv

from .strings import BytePtr
from .strips import DEFLATE, FIELDS, LZW, NONE, OLD_DEFLATE, read_bytes

comptime REDUCED = 254
comptime IMAGE_WIDTH = 256
comptime IMAGE_HEIGHT = 257
comptime BITS = 258
comptime COMPRESSION = 259
comptime FILL_ORDER = 266
comptime DESCRIPTION = 270
comptime OFFSETS = 273
comptime ORIENTATION = 274
comptime SAMPLES = 277
comptime ROWS = 278
comptime BYTE_COUNTS = 279
comptime X_RESOLUTION = 282
comptime Y_RESOLUTION = 283
comptime RESOLUTION_UNIT = 296
comptime PREDICTOR = 317
comptime TILE_WIDTH = 322
comptime FORMAT = 339

comptime LARGEST_PIXEL = 1e5  # Angstroms: larger ones are of a screen
comptime MOST_UNPACKED = 4096  # more than a byte of LZW or deflate can stand for


struct TIFFHeader(Copyable, Movable):
    """What a TIFF file says about its images, which are all alike."""

    var n_images: Int
    var height: Int
    var width: Int
    var dtype: DType
    var value_bytes: Int
    var compression: Int  # TIFF's number: 1 is none, 5 LZW, 8 or 32946 deflate
    var pixel_size: Optional[List[Float64]]  # in Angstroms, along y and x
    var orientation: Int  # TIFF's number. It is not applied
    var description: String
    var differences: Bool  # whether rows hold differences between neighbours
    var rows_per_strip: Int
    var big_endian: Bool

    def __init__(out self, page: _Page, mut file: _Bytes) raises:
        """What one page says."""
        if page.has(TILE_WIDTH):
            raise Error("images stored as tiles can't be read, only as strips")
        if page.int(file, SAMPLES, 1) != 1:
            raise Error("images with several values per pixel can't be read")
        if page.int(file, FILL_ORDER, 1) != 1:
            raise Error(
                "images with the bits of each byte reversed can't be read"
            )
        self.n_images = 1
        self.height = page.int(file, IMAGE_HEIGHT)
        self.width = page.int(file, IMAGE_WIDTH)
        if self.height < 1 or self.width < 1:
            raise Error("damaged: an image has no size")
        var bits = page.int(file, BITS, 1)
        self.dtype = _dtype(page.int(file, FORMAT, 1), bits)
        self.value_bytes = bits // 8
        self.compression = page.int(file, COMPRESSION, 1)
        if self.compression not in (NONE, LZW, DEFLATE, OLD_DEFLATE):
            raise Error(
                "images compressed by method ",
                self.compression,
                " can't be read",
            )
        var predictor = 1
        if self.compression != NONE:
            predictor = page.int(file, PREDICTOR, 1)
        if predictor != 1 and predictor != 2:
            raise Error("images with predictor ", predictor, " can't be read")
        self.differences = predictor == 2
        self.rows_per_strip = min(
            page.int(file, ROWS, self.height), self.height
        )
        if self.rows_per_strip < 1:
            raise Error("damaged: its strips have no rows")
        self.orientation = page.int(file, ORIENTATION, 1)
        self.description = page.text(file, DESCRIPTION)
        self.big_endian = file.big_endian
        self.pixel_size = None
        var unit = page.int(file, RESOLUTION_UNIT, 2)
        var y = page.ratio(file, Y_RESOLUTION)
        var x = page.ratio(file, X_RESOLUTION)
        if (unit == 2 or unit == 3) and x > 0 and y > 0:
            var angstroms = 2.54e8 if unit == 2 else 1e8  # an inch, or a cm
            if angstroms / min(x, y) < LARGEST_PIXEL:
                var sizes: List[Float64] = [angstroms / y, angstroms / x]
                self.pixel_size = sizes^

    def is_like(self, other: Self) -> Bool:
        """Whether images are stored in the same way."""
        return (
            self.height == other.height
            and self.width == other.width
            and self.dtype == other.dtype
            and self.compression == other.compression
            and self.differences == other.differences
            and self.rows_per_strip == other.rows_per_strip
        )


def _dtype(format: Int, bits: Int) raises -> DType:
    if format == 1 and bits == 8:
        return DType.uint8
    elif format == 1 and bits == 16:
        return DType.uint16
    elif format == 1 and bits == 32:
        return DType.uint32
    elif format == 2 and bits == 8:
        return DType.int8
    elif format == 2 and bits == 16:
        return DType.int16
    elif format == 2 and bits == 32:
        return DType.int32
    elif format == 3 and bits == 16:
        return DType.float16
    elif format == 3 and bits == 32:
        return DType.float32
    elif format == 3 and bits == 64:
        return DType.float64
    raise Error(
        "values of ", bits, " bits, of format ", format, ", can't be read"
    )


struct _Bytes(Movable):
    """An open file, read through a window that moves to the bytes asked for."""

    var fd: Int
    var size: Int
    var big_endian: Bool
    var _window: List[UInt8]
    var _start: Int

    comptime WINDOW = 64 * 1024

    def __init__(out self, fd: Int, size: Int):
        self.fd = fd
        self.size = size
        self.big_endian = False
        self._window = List[UInt8]()
        self._start = 0

    def uint(mut self, offset: Int, width: Int) raises -> Int:
        """The unsigned integer of `width` bytes at `offset`."""
        if offset < 0 or offset > self.size - width:
            raise Error("the file ends before its tags do")
        if offset < self._start or offset + width > self._start + len(
            self._window
        ):
            var n = min(Self.WINDOW, self.size - offset)
            self._window = List[UInt8](unsafe_uninit_length=n)
            self._start = offset
            var into = BytePtr(
                unsafe_from_address=Int(self._window.unsafe_ptr())
            )
            if not read_bytes(self.fd, offset, n, into):
                raise Error("the file can't be read")
        var at = offset - self._start
        var value = UInt64(0)
        for i in range(width):
            var byte = self._window[
                at + (i if self.big_endian else width - 1 - i)
            ]
            value = value << 8 | UInt64(byte)
        if value >> 63 != 0:
            raise Error("damaged: a number is too large")
        return Int(value)


@fieldwise_init
struct _Entry(Copyable, Movable):
    """Where the values of a tag are."""

    var tag: Int
    var type: Int
    var count: Int
    var offset: Int


struct _Page(Movable):
    """The tags of one page."""

    var entries: List[_Entry]
    var next_page: Int

    def __init__(out self, mut file: _Bytes, at: Int, big: Bool) raises:
        self.entries = List[_Entry]()
        var wide = 8 if big else 4
        var size = 20 if big else 12
        var count = file.uint(at, 8 if big else 2)
        var first = at + (8 if big else 2)
        if count > (file.size - first) // size:
            raise Error("the file ends before its tags do")
        for i in range(count):
            var entry = first + i * size
            var type = file.uint(entry + 2, 2)
            var n = file.uint(entry + 4, wide)
            var offset = entry + 4 + wide
            if n > file.size:
                raise Error("the file ends before its tags do")
            if n * _type_size(type) > wide:
                offset = file.uint(offset, wide)
            self.entries.append(_Entry(file.uint(entry, 2), type, n, offset))
        self.next_page = file.uint(first + count * size, wide)

    def has(self, tag: Int) -> Bool:
        return self._find(tag) >= 0

    def _find(self, tag: Int) -> Int:
        # the last, if there are several
        for i in reversed(range(len(self.entries))):
            if self.entries[i].tag == tag:
                return i
        return -1

    def count(self, tag: Int) -> Int:
        var i = self._find(tag)
        return self.entries[i].count if i >= 0 else 0

    def int(
        self,
        mut file: _Bytes,
        tag: Int,
        default: Optional[Int] = None,
        index: Int = 0,
    ) raises -> Int:
        """One of the values of a tag."""
        var i = self._find(tag)
        if i < 0:
            if not default:
                raise Error("damaged: a page lacks tag ", tag)
            return default.value()
        ref entry = self.entries[i]
        if index >= entry.count or entry.type not in (1, 3, 4, 13, 16, 18):
            raise Error("damaged: tag ", tag, " is not a number")
        var width = _type_size(entry.type)
        return file.uint(entry.offset + index * width, width)

    def ratio(self, mut file: _Bytes, tag: Int) raises -> Float64:
        """A tag that is a fraction, or 0."""
        var i = self._find(tag)
        if i < 0 or self.entries[i].type != 5 or self.entries[i].count < 1:
            return 0
        var offset = self.entries[i].offset
        var below = file.uint(offset + 4, 4)
        if below == 0:
            return 0
        return Float64(file.uint(offset, 4)) / Float64(below)

    def text(self, mut file: _Bytes, tag: Int) raises -> String:
        var bytes = List[UInt8]()
        var i = self._find(tag)
        if i >= 0 and self.entries[i].type == 2:
            for j in range(self.entries[i].count):
                var byte = file.uint(self.entries[i].offset + j, 1)
                if byte == 0:
                    break
                bytes.append(UInt8(byte))
        return String(from_utf8_lossy=bytes)


def _type_size(type: Int) -> Int:
    """The bytes of a value of a type; 1 for one that isn't known."""
    if type in (3, 8):
        return 2
    elif type in (4, 9, 11, 13):
        return 4
    elif type in (5, 10, 12, 16, 17, 18):
        return 8
    return 1


def read_structure(
    fd: Int, file_size: Int
) raises -> Tuple[TIFFHeader, List[Int64]]:
    """The header of an open file, and its strips as `read_strips` takes them.
    """
    var file = _Bytes(fd, file_size)
    if file_size < 8:
        raise Error("not a TIFF file")
    var mark = file.uint(0, 2)
    if mark != 0x4949 and mark != 0x4D4D:
        raise Error("not a TIFF file")
    file.big_endian = mark == 0x4D4D
    var version = file.uint(2, 2)
    if version != 42 and version != 43:
        raise Error("not a TIFF file")
    var big = version == 43
    var at = file.uint(8, 8) if big else file.uint(4, 4)

    var header: Optional[TIFFHeader] = None
    var table = List[Int64]()
    var n_images = 0
    var n_pages = 0
    while at != 0:
        n_pages += 1
        if n_pages > file_size // 6:  # the least that a page takes
            raise Error("damaged: its pages don't end")
        var page = _Page(file, at, big)
        at = page.next_page
        if page.int(file, REDUCED, 0) & 1:  # a small picture of another page
            continue
        var here = TIFFHeader(page, file)
        if not header:
            header = here.copy()
        elif not here.is_like(header.value()):
            raise Error(
                "its images are not all alike: image ", n_images, " differs"
            )
        _add_strips(page, file, here, n_images, table)
        n_images += 1
    if not header:
        raise Error("the file holds no image")
    var found = header.take()
    found.n_images = n_images
    _check_all_have_pages(found)
    return found^, table^


def _check_all_have_pages(header: TIFFHeader) raises:
    """Refuse the files whose later images only their own programs can find."""
    var n = 1
    if header.description.startswith("ImageJ="):
        for line in header.description.split("\n"):
            if line.startswith("images="):
                n = Int(String(line.removeprefix("images=")).strip())
    if n > header.n_images or '"truncated": true' in header.description:
        raise Error("only the first of its images are described as TIFF does")


def _add_strips(
    page: _Page,
    mut file: _Bytes,
    header: TIFFHeader,
    image: Int,
    mut table: List[Int64],
) raises:
    var rows = header.rows_per_strip
    var n_strips = ceildiv(header.height, rows)
    if page.count(OFFSETS) < n_strips or (
        header.compression != NONE and page.count(BYTE_COUNTS) < n_strips
    ):
        raise Error("damaged: image ", image, " lacks some of its strips")
    for i in range(n_strips):
        var first_row = i * rows
        var n_rows = min(rows, header.height - first_row)
        var count = n_rows * header.width
        var size = count * header.value_bytes
        var offset = page.int(file, OFFSETS, index=i)
        # some writers leave the sizes out, or wrong, where they can be told
        var packed = size
        if header.compression != NONE:
            packed = page.int(file, BYTE_COUNTS, index=i)
        if offset > file.size - packed:
            raise Error("the file ends before its data does")
        if size > packed * MOST_UNPACKED:
            raise Error("damaged: a strip is too short for its image")
        table.append(Int64(offset))
        table.append(Int64(packed))
        table.append(Int64((image * header.height + first_row) * header.width))
        table.append(Int64(count))
