"""`TIFFFile`: the images of a file."""

from std.math import ceildiv
from std.os import SEEK_END
from std.sys import num_physical_cores, size_of

from max.algorithm import parallelize

from .header import TIFFHeader, read_structure
from .lzw import FIRST_PIECE, measure_pieces, piece_bits, unpack_pieces
from .strings import BytePtr
from .strips import (
    FIELDS,
    I64Ptr,
    LZW,
    NONE,
    PADDING,
    Packing,
    Ptr,
    read_bytes,
    read_strips,
)

# The most bytes of an image that a thread reads at a time. Of less data it is down
# to a quarter, to keep all threads busy.
comptime CHUNK = 4 * 1024 * 1024
comptime LARGE_STRIP = 1024 * 1024  # packed bytes that several threads may unpack
comptime BLOCK = 1024 * 1024  # bytes of a large strip that a thread converts
comptime MAX_THREADS = 16


struct TIFFArray[dtype: DType](Copyable, Movable, Sized):
    """Images of one shape, in one block of memory: image, row, column."""

    var data: List[Scalar[Self.dtype]]
    var n_images: Int
    var height: Int
    var width: Int

    def __init__(out self, n_images: Int, height: Int, width: Int):
        """Images whose pixels are yet to be written."""
        self.data = List[Scalar[Self.dtype]](
            unsafe_uninit_length=n_images * height * width
        )
        self.n_images = n_images
        self.height = height
        self.width = width

    def __len__(self) -> Int:
        return self.n_images

    def __getitem__(
        ref self, image: Int, row: Int, column: Int
    ) -> ref[self.data[0]] Scalar[Self.dtype]:
        assert (
            0 <= image < self.n_images
            and 0 <= row < self.height
            and 0 <= column < self.width
        ), "pixel out of range"
        return self.data[(image * self.height + row) * self.width + column]

    def image(
        ref self, index: Int
    ) -> Span[Scalar[Self.dtype], origin_of(self.data[0])]:
        """The pixels of one image, row by row."""
        var size = self.height * self.width
        return Span(self.data)[index * size : (index + 1) * size]


struct TIFFFile(Copyable, Movable, Writable):
    """A TIFF file, of which only the tags are read at first.

    var movie = TIFFFile("movie.tif")
    print(movie.header.n_images)
    var frames = movie.read()  # float32
    """

    var path: String
    var header: TIFFHeader
    var _table: List[Int64]  # the strips of all images

    def __init__(out self, path: String) raises:
        self.path = path
        try:
            with open(path, "r") as file:
                var size = Int(file.seek(0, SEEK_END))
                var found = read_structure(descriptor(file), size)
                self.header = found[0].copy()
                self._table = found[1].copy()
        except error:
            raise Error(path, ": ", error)

    def read[
        dtype: DType = DType.float32
    ](
        self,
        start: Int = 0,
        stop: Optional[Int] = None,
        *,
        threads: Optional[Int] = None,
    ) raises -> TIFFArray[dtype]:
        """Read images `start` to `stop`: by default, all.

        Parameters:
            dtype: The type to read them as: float32, or the type that they are
                stored as, `header.dtype`.

        Args:
            start: The first image.
            stop: The image after the last.
            threads: At most this many threads read; by default, one per physical
                core up to 16.
        """
        var last = stop.or_else(self.header.n_images)
        if not 0 <= start <= last <= self.header.n_images:
            raise Error(
                "images ",
                start,
                " to ",
                last,
                " are not in ",
                self.path,
                ", which has ",
                self.header.n_images,
            )
        if threads and threads.value() < 1:
            raise Error("threads must be at least 1, not ", threads.value())
        var n_threads = threads.or_else(min(MAX_THREADS, num_physical_cores()))
        var stored = self.header.dtype
        if stored == DType.uint8:
            return self._read[DType.uint8, dtype](start, last, n_threads)
        elif stored == DType.int8:
            return self._read[DType.int8, dtype](start, last, n_threads)
        elif stored == DType.uint16:
            return self._read[DType.uint16, dtype](start, last, n_threads)
        elif stored == DType.int16:
            return self._read[DType.int16, dtype](start, last, n_threads)
        elif stored == DType.uint32:
            return self._read[DType.uint32, dtype](start, last, n_threads)
        elif stored == DType.int32:
            return self._read[DType.int32, dtype](start, last, n_threads)
        elif stored == DType.float16:
            return self._read[DType.float16, dtype](start, last, n_threads)
        elif stored == DType.float64:
            return self._read[DType.float64, dtype](start, last, n_threads)
        return self._read[DType.float32, dtype](start, last, n_threads)

    def _read[
        stored: DType, dtype: DType
    ](self, start: Int, stop: Int, threads: Int) raises -> TIFFArray[dtype]:
        comptime if stored != dtype and dtype != DType.float32:
            raise Error(self.path, " holds ", stored, ", not ", dtype)
        else:
            ref h = self.header
            var images = TIFFArray[dtype](stop - start, h.height, h.width)
            var image_size = h.height * h.width
            var per_image = ceildiv(h.height, h.rows_per_strip)
            var n_strips = (stop - start) * per_image
            # the places of their values are counted from the first image read
            var table = Ptr[DType.int64](
                unsafe_from_address=Int(self._table.unsafe_ptr())
            ).unsafe_offset(start * per_image * FIELDS)
            var into = Ptr[dtype](
                unsafe_from_address=Int(images.data.unsafe_ptr())
                - start * image_size * size_of[Scalar[dtype]]()
            )
            var packing = Packing(
                h.compression, h.differences, h.big_endian, h.width
            )
            var strip_bytes = h.rows_per_strip * h.width * h.value_bytes
            var total = (stop - start) * image_size * h.value_bytes
            var chunk = min(CHUNK, max(CHUNK // 4, total // (8 * threads)))
            var at_once = max(1, chunk // strip_bytes)
            var n_chunks = ceildiv(n_strips, at_once)
            var results = List[Int](length=n_chunks, fill=-1)
            var damaged = results.unsafe_ptr()
            with open(self.path, "r") as file:
                var fd = descriptor(file)

                def read_chunk(
                    i: Int,
                ) {
                    imm fd,
                    imm table,
                    imm at_once,
                    imm n_strips,
                    imm packing,
                    imm into,
                    imm damaged,
                }:
                    damaged[unsafe_offset=i] = read_strips[stored, dtype](
                        fd,
                        table,
                        i * at_once,
                        min((i + 1) * at_once, n_strips),
                        packing,
                        into,
                    )

                var largest = 0
                for i in range(n_strips):
                    largest = max(
                        largest, Int(table[unsafe_offset=FIELDS * i + 1])
                    )
                if (
                    h.compression == LZW
                    and n_strips < threads
                    and largest >= LARGE_STRIP
                ):
                    results = [
                        _read_large_strips[stored, dtype](
                            fd, table, n_strips, packing, into, threads
                        )
                    ]
                elif threads == 1 or n_chunks <= 1:
                    for i in range(n_chunks):
                        read_chunk(i)
                else:
                    parallelize(read_chunk, n_chunks, min(threads, n_chunks))
            for strip in results:
                if strip >= 0:
                    raise Error(
                        self.path,
                        ": image ",
                        start + strip // per_image,
                        " is damaged, or cut short",
                    )
            return images^

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "TIFFFile(",
            self.path,
            ": ",
            self.header.n_images,
            " x ",
            self.header.height,
            " x ",
            self.header.width,
            " ",
            self.header.dtype,
            ")",
        )


def _read_large_strips[
    stored: DType, dtype: DType
](
    fd: Int,
    table: I64Ptr,
    n_strips: Int,
    packing: Packing,
    into: Ptr[dtype],
    threads: Int,
) -> Int:
    """Read strips of LZW one by one, each on several threads if it has pieces that
    can be unpacked on their own: -1, or the first that is damaged."""
    comptime size = size_of[Scalar[stored]]()
    var is_direct = stored == dtype and not (
        packing.differences or (packing.swap and size > 1)
    )
    for i in range(n_strips):
        var offset = Int(table[unsafe_offset=FIELDS * i])
        var n_packed = Int(table[unsafe_offset=FIELDS * i + 1])
        var count = Int(table[unsafe_offset=FIELDS * i + 3])
        var values = into.unsafe_offset(Int(table[unsafe_offset=FIELDS * i + 2]))
        var packed = List[UInt8](unsafe_uninit_length=n_packed + PADDING)
        var source = BytePtr(unsafe_from_address=Int(packed.unsafe_ptr()))
        if not _read_bytes(fd, offset, n_packed, source, threads):
            return i
        var scratch = List[UInt8](
            unsafe_uninit_length=0 if is_direct else count * size + PADDING
        )
        var unpacked = BytePtr(
            unsafe_from_address=Int(values) if is_direct else Int(
                scratch.unsafe_ptr()
            )
        )
        if not _unpack_pieces(
            source, n_packed, unpacked, count * size, threads
        ):
            var whole = List[Int64](length=FIELDS, fill=0)
            whole[1] = Int64(n_packed)
            whole[3] = Int64(count)
            var damaged = read_strips[stored, dtype](
                fd,
                I64Ptr(unsafe_from_address=Int(whole.unsafe_ptr())),
                0,
                1,
                packing,
                values,
                Int(source),
            )
            _ = whole^
            if damaged != -1:
                return i
        elif not is_direct:
            var unpacked_as = packing
            unpacked_as.compression = NONE
            var at_once = (
                max(1, BLOCK // (packing.width * size)) * packing.width
            )
            var memory = Int(unpacked)

            def finish(
                k: Int,
            ) {
                imm fd,
                imm at_once,
                imm count,
                imm unpacked_as,
                imm values,
                imm memory,
            }:
                var first = k * at_once
                var n = min(at_once, count - first)
                var block = List[Int64](length=FIELDS, fill=0)
                block[0] = Int64(first * size)
                block[1] = Int64(n * size)
                block[2] = Int64(first)
                block[3] = Int64(n)
                _ = read_strips[stored, dtype](
                    fd,
                    I64Ptr(unsafe_from_address=Int(block.unsafe_ptr())),
                    0,
                    1,
                    unpacked_as,
                    values,
                    memory,
                )
                _ = block^

            parallelize(finish, ceildiv(count, at_once), threads)
        _ = packed^  # used by address only: keep them alive until here
        _ = scratch^
    return -1


def _read_bytes(
    fd: Int, offset: Int, count: Int, into: BytePtr, threads: Int
) -> Bool:
    """Read bytes of a file on several threads; False if they aren't there."""
    var n_chunks = ceildiv(count, CHUNK)
    var results = List[Bool](length=n_chunks, fill=False)
    var is_read = results.unsafe_ptr()

    def read_chunk(
        i: Int,
    ) {imm fd, imm offset, imm count, imm into, imm is_read}:
        var start = i * CHUNK
        is_read[unsafe_offset=i] = read_bytes(
            fd,
            offset + start,
            min(CHUNK, count - start),
            into.unsafe_offset(start),
        )

    parallelize(read_chunk, n_chunks, threads)
    return _all(results)


def _unpack_pieces(
    source: BytePtr, size: Int, into: BytePtr, limit: Int, threads: Int
) -> Bool:
    """Unpack a strip of LZW on several threads.

    False if it has to be unpacked from its start: it is damaged, or doesn't have
    pieces of equal size.
    """
    var bits = piece_bits(source, size)
    if bits == 0:
        return False
    var n = ceildiv(size * 8 - FIRST_PIECE, bits)
    var at_once = ceildiv(n, 4 * threads)
    var n_ranges = ceildiv(n, at_once)
    var ends = List[Int64](length=n + 1, fill=0)  # of each piece, after a 0
    var places = I64Ptr(unsafe_from_address=Int(ends.unsafe_ptr()))
    var results = List[Bool](length=n_ranges, fill=False)
    var is_good = results.unsafe_ptr()

    def measure(
        i: Int,
    ) {
        imm source,
        imm size,
        imm bits,
        imm n,
        imm at_once,
        imm places,
        imm is_good,
    }:
        is_good[unsafe_offset=i] = measure_pieces(
            source,
            size,
            bits,
            i * at_once,
            min((i + 1) * at_once, n),
            places.unsafe_offset(1),
        )

    def unpack(
        i: Int,
    ) {
        imm source,
        imm size,
        imm bits,
        imm n,
        imm at_once,
        imm places,
        imm into,
        imm is_good,
    }:
        is_good[unsafe_offset=i] = unpack_pieces(
            source,
            size,
            bits,
            i * at_once,
            min((i + 1) * at_once, n),
            places,
            into,
        )

    parallelize(measure, n_ranges, threads)
    if not _all(results):
        return False
    for i in range(n):
        ends[i + 1] += ends[i]
    if Int(ends[n]) != limit:
        return False
    parallelize(unpack, n_ranges, threads)
    _ = ends^  # used by address only: keep it alive until here
    return _all(results)


def _all(results: List[Bool]) -> Bool:
    for result in results:
        if not result:
            return False
    return True


def descriptor(file: FileHandle) -> Int:
    """The number by which the system knows an open file."""
    return Int(file._get_raw_fd()._value)
