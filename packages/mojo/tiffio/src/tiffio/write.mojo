"""`write_tiff`: images to a TIFF file."""

from std.math import ceildiv
from std.sys import num_physical_cores, size_of

from max.algorithm import parallelize

from .file import MAX_THREADS, TIFFArray, descriptor
from .header import (
    BITS,
    BYTE_COUNTS,
    COMPRESSION,
    FORMAT,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    OFFSETS,
    RESOLUTION_UNIT,
    ROWS,
    SAMPLES,
    X_RESOLUTION,
    Y_RESOLUTION,
)
from .lzw import LZWPacker
from .pack_deflate import Deflater
from .strings import BytePtr, most_packed
from .strips import DEFLATE, LZW, NONE, I64Ptr, pack_strips, write_bytes

comptime STRIP = 256 * 1024  # bytes of an image in a strip
comptime DATA_START = 16  # after the header
comptime PHOTOMETRIC = 262
comptime SHORT = 3
comptime LONG = 4
comptime RATIONAL = 5
comptime LONG8 = 16


def write_tiff[
    dtype: DType
](
    path: String,
    images: TIFFArray[dtype],
    *,
    compression: String = "lzw",
    pixel_size: Float64 = 0,
    threads: Optional[Int] = None,
) raises:
    """Write images to a BigTIFF file, replacing it.

    Args:
        path: The file.
        images: The images.
        compression: "lzw", which suits frames of counted electrons; "deflate",
            which suits floating point numbers and images of many values; or "none".
        pixel_size: The size of a pixel in Angstroms, if it is known.
        threads: At most this many threads pack the images; by default, one per
            physical core up to 16.
    """
    comptime assert (
        dtype.is_integral() or dtype.is_floating_point()
    ), "only numbers can be written"
    var method: Int
    if compression == "lzw":
        method = LZW
    elif compression == "deflate":
        method = DEFLATE
    elif compression == "none":
        method = NONE
    else:
        raise Error("compression is lzw, deflate or none, not ", compression)
    if len(images.data) == 0:
        raise Error("a TIFF file can't be empty")
    if threads and threads.value() < 1:
        raise Error("threads must be at least 1, not ", threads.value())
    var n_threads = threads.or_else(min(MAX_THREADS, num_physical_cores()))

    var row_bytes = images.width * size_of[Scalar[dtype]]()
    var image_bytes = images.height * row_bytes
    var rows = min(images.height, max(1, STRIP // row_bytes))
    var strip_bytes = rows * row_bytes
    var per_image = ceildiv(images.height, rows)
    var n_strips = images.n_images * per_image
    var offsets = List[Int64](length=n_strips, fill=0)
    var sizes = List[Int64](length=n_strips, fill=0)

    with open(path, "w") as file:
        var fd = descriptor(file)
        var at = DATA_START
        # a few strips per thread at a time, so that little is held in memory
        var batch = min(n_strips, 4 * n_threads)
        var room = most_packed(strip_bytes)
        var packed = List[UInt8](unsafe_uninit_length=batch * room)
        var into = BytePtr(unsafe_from_address=Int(packed.unsafe_ptr()))
        var source = BytePtr(unsafe_from_address=Int(images.data.unsafe_ptr()))
        var all_sizes = I64Ptr(unsafe_from_address=Int(sizes.unsafe_ptr()))
        for first in range(0, n_strips, batch):
            var n = min(batch, n_strips - first)

            def pack_strip(
                i: Int,
            ) {
                imm first,
                imm per_image,
                imm image_bytes,
                imm strip_bytes,
                imm room,
                imm method,
                imm source,
                imm into,
                imm all_sizes,
            }:
                var strip = first + i
                var from_row = strip % per_image * strip_bytes
                var size = min(strip_bytes, image_bytes - from_row)
                var start = source.unsafe_offset(
                    strip // per_image * image_bytes + from_row
                )
                var to = into.unsafe_offset(i * room)
                var its_size = all_sizes.unsafe_offset(strip)
                if method == LZW:
                    var packer = LZWPacker()
                    _ = pack_strips(packer, start, size, size, to, its_size)
                elif method == DEFLATE:
                    var packer = Deflater()
                    _ = pack_strips(packer, start, size, size, to, its_size)
                else:
                    its_size[] = Int64(size)

            if method == NONE or n_threads == 1:
                for i in range(n):
                    pack_strip(i)
            else:
                parallelize(pack_strip, n, min(n_threads, n))
            for i in range(n):
                var strip = first + i
                var data = into.unsafe_offset(i * room)
                if method == NONE:
                    data = source.unsafe_offset(
                        strip // per_image * image_bytes
                        + strip % per_image * strip_bytes
                    )
                if not write_bytes(fd, at, Int(sizes[strip]), data):
                    raise Error("could not write ", path)
                offsets[strip] = Int64(at)
                at += Int(sizes[strip])
        _ = packed^  # used by address only: keep it alive until here

        var format = 3 if dtype.is_floating_point() else (
            2 if dtype.is_signed() else 1
        )
        at += -at % 8
        var pages = _Numbers()
        for n in range(images.n_images):
            _add_page(
                pages,
                at,
                [
                    (IMAGE_WIDTH, LONG, images.width),
                    (IMAGE_HEIGHT, LONG, images.height),
                    (BITS, SHORT, 8 * size_of[Scalar[dtype]]()),
                    (COMPRESSION, SHORT, method),
                    (PHOTOMETRIC, SHORT, 1),  # 0 is black
                    (OFFSETS, LONG8, n * per_image),
                    (SAMPLES, SHORT, 1),  # one value per pixel
                    (ROWS, LONG, rows),
                    (BYTE_COUNTS, LONG8, n * per_image),
                    (X_RESOLUTION, RATIONAL, 0),
                    (Y_RESOLUTION, RATIONAL, 0),
                    (RESOLUTION_UNIT, SHORT, 3 if pixel_size > 0 else 1),
                    (FORMAT, SHORT, format),
                ],
                offsets,
                sizes,
                per_image,
                pixel_size,
                is_last=n == images.n_images - 1,
            )
        # last, so that a file that is cut short is not taken for a whole one
        var header = _Numbers()
        header.add(0x4949, 2)  # little-endian
        header.add(43, 2)  # BigTIFF, of offsets of 8 bytes
        header.add(8, 2)
        header.add(0, 2)
        header.add(at, 8)
        if not pages.write(fd, at) or not header.write(fd, 0):
            raise Error("could not write ", path)


struct _Numbers(Movable):
    """Bytes to write: little-endian integers."""

    var bytes: List[UInt8]

    def __init__(out self):
        self.bytes = List[UInt8]()

    def add(mut self, value: Int, width: Int):
        for i in range(width):
            self.bytes.append(UInt8((value >> (8 * i)) & 255))

    def write(mut self, fd: Int, offset: Int) -> Bool:
        var source = BytePtr(unsafe_from_address=Int(self.bytes.unsafe_ptr()))
        return write_bytes(fd, offset, len(self.bytes), source)


def _add_page(
    mut pages: _Numbers,
    start: Int,
    tags: List[Tuple[Int, Int, Int]],
    offsets: List[Int64],
    sizes: List[Int64],
    per_image: Int,
    pixel_size: Float64,
    *,
    is_last: Bool,
):
    """Add the directory of a page, and the tables of its strips after it.

    `tags` are numbers, types and values: of `OFFSETS` and `BYTE_COUNTS`, the
    first strip. `start` is the byte of the file that the first page is at.
    """
    var tables = start + len(pages.bytes) + 8 + 20 * len(tags) + 8
    pages.add(len(tags), 8)
    for tag in tags:
        pages.add(tag[0], 2)
        pages.add(tag[1], 2)
        if tag[0] == OFFSETS or tag[0] == BYTE_COUNTS:
            ref table = offsets if tag[0] == OFFSETS else sizes
            pages.add(per_image, 8)
            if per_image == 1:
                pages.add(Int(table[tag[2]]), 8)
            else:
                var place = 0 if tag[0] == OFFSETS else 8 * per_image
                pages.add(tables + place, 8)
        elif tag[1] == RATIONAL:
            pages.add(1, 8)
            # pixels in a centimetre, as a fraction of 32-bit integers
            var resolution = 1e8 / pixel_size if pixel_size > 0 else 1.0
            var below = 1
            while resolution * Float64(below) * 10 < 4e9 and below < 100000000:
                below *= 10
            pages.add(Int(round(resolution * Float64(below))), 4)
            pages.add(below, 4)
        else:
            pages.add(1, 8)
            pages.add(tag[2], 8)
    var first = tags[5][2]
    var n_tables = 0 if per_image == 1 else 2
    pages.add(0 if is_last else tables + n_tables * 8 * per_image, 8)
    if n_tables == 2:
        for i in range(first, first + per_image):
            pages.add(Int(offsets[i]), 8)
        for i in range(first, first + per_image):
            pages.add(Int(sizes[i]), 8)
