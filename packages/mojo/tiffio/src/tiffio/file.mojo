"""`TIFFFile`: the images of a file."""

from std.math import ceildiv
from std.os import SEEK_END
from std.sys import num_physical_cores, size_of

from max.algorithm import parallelize

from .header import TIFFHeader, read_structure
from .strips import FIELDS, I64Ptr, Packing, Ptr, read_strips

comptime CHUNK = 1024 * 1024  # bytes of an image that a thread reads at a time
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
                var found = read_structure(_descriptor(file), size)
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
            var at_once = max(1, CHUNK // strip_bytes)
            var n_chunks = ceildiv(n_strips, at_once)
            var results = List[Int](length=n_chunks, fill=-1)
            var damaged = results.unsafe_ptr()
            with open(self.path, "r") as file:
                var fd = _descriptor(file)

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

                if threads == 1 or n_chunks <= 1:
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


def _descriptor(file: FileHandle) -> Int:
    """The number by which the system knows an open file."""
    return Int(file._get_raw_fd()._value)
