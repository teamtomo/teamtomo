"""`EERFile`: an EER movie, its metadata, and its frames rendered to images."""

from std.math import ceildiv
from std.sys import num_physical_cores

from max.gpu.host import DeviceBuffer, DeviceContext

from .cpu import index_all, render_all
from .decode import BytePtr, DecodeParams, I64Ptr, U32Ptr
from .files import PADDING, FileWindow, read_span
from .gpu import launch_render
from .header import EERHeader
from .images import DeviceImageStack, ImageStack
from .tiff import EERLayout, read_layout

# output pixels a CPU work item adds events into, in one byte each: few enough to
# stay in the core's cache while the frames of a group are summed
comptime _CPU_BAND_OUTPUT_PIXELS = 64 * 1024
# sensor pixels a GPU thread decodes: ~60 events at typical doses, and few enough
# checkpoints (8 bytes per band and frame)
comptime _GPU_BAND_PIXELS = 4096


struct EERFile(Movable, Writable):
    """An EER (electron event representation) movie.

    Opening one reads its structure and metadata. `render` then reads and decodes
    the frames it needs, on the CPU's cores or on a GPU, and sums them in groups:

        var movie = EERFile("movie.eer")
        var images = movie.render(frames_per_group=20)

    Images are in the order of the sensor's rows and columns; `orientation()` says
    how the file asks for them to be shown.
    """

    var path: String
    var header: EERHeader
    var layout: EERLayout
    var _bytes: List[UInt8]  # the whole file, padded; empty if it stays on disk

    def __init__(out self, path: String, *, in_memory: Bool = False) raises:
        """Open a movie.

        Args:
            path: The file.
            in_memory: Read the whole file now, and keep it. Faster if all of
                its frames are rendered, from a slow disk, or more than once.
        """
        var read = read_layout(FileWindow(path, whole=in_memory))
        self.path = path
        self.layout = read[0].copy()
        self.header = EERHeader(self.layout.metadata_xml)
        self._bytes = read[1].bytes.copy() if in_memory else List[UInt8]()

    def n_frames(self) -> Int:
        return self.layout.n_frames()

    def height(self) -> Int:
        """Sensor pixels."""
        return self.layout.height

    def width(self) -> Int:
        """Sensor pixels."""
        return self.layout.width

    def orientation(self) -> Int:
        """TIFF orientation (1 to 8) of the frames, which is not applied."""
        return self.layout.orientation

    def max_super_resolution(self) -> Int:
        """The finest super-resolution that the events' positions allow."""
        return 1 << min(self.layout.horzbits, self.layout.vertbits)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "EERFile(",
            self.path,
            ": ",
            self.n_frames(),
            " frames of ",
            self.height(),
            " x ",
            self.width(),
            ")",
        )

    def event_counts(self) raises -> List[Int]:
        """The number of electron events in each frame."""
        var batch = _Batch(self, _consecutive(1, 0, self.n_frames(), True))
        var p = self._params(batch, 1, _CPU_BAND_OUTPUT_PIXELS, None)
        batch.index(self.path, p)
        var counts = List[Int](capacity=self.n_frames())
        for count in batch.status:
            counts.append(Int(count))
        return counts^

    # -----------------------------------------------------------------------
    # on the CPU
    # -----------------------------------------------------------------------

    def render[
        dtype: DType = DType.float32
    ](
        self,
        frames_per_group: Int,
        *,
        super_resolution: Int = 1,
        start: Int = 0,
        stop: Optional[Int] = None,
        drop_incomplete: Bool = True,
        threads: Optional[Int] = None,
    ) raises -> ImageStack[dtype]:
        """The sums of consecutive groups of frames, as counts of electrons.

        Parameters:
            dtype: float32, int32, int16, uint16 or uint8. The integers wrap.

        Args:
            frames_per_group: Frames summed into each image.
            super_resolution: 1 for the sensor's pixels; 2 or 4 to split each
                into 2 x 2 or 4 x 4, by the events' positions within it.
            start: The first frame.
            stop: One past the last frame; by default, all of them.
            drop_incomplete: Leave out the last group if it has fewer frames.
            threads: At most this many; by default, one per physical core.
        """
        return self.render[dtype](
            _consecutive(
                frames_per_group,
                start,
                self._stop(start, stop),
                drop_incomplete,
            ),
            super_resolution=super_resolution,
            threads=threads,
        )

    def render[
        dtype: DType = DType.float32
    ](
        self,
        groups: List[List[Int]],
        *,
        super_resolution: Int = 1,
        threads: Optional[Int] = None,
    ) raises -> ImageStack[dtype]:
        """The sum of the frames of each group, given by their indices."""
        comptime assert (
            dtype == DType.float32
            or dtype == DType.int32
            or dtype == DType.int16
            or dtype == DType.uint16
            or dtype == DType.uint8
        ), "images are float32, int32, int16, uint16 or uint8"
        self._check_super_resolution(super_resolution)
        var batch = _Batch(self, groups)
        var images = ImageStack[dtype](
            len(groups),
            self.height() * super_resolution,
            self.width() * super_resolution,
        )
        if batch.n_frames() == 0:
            for ref pixel in images.data:
                pixel = 0
            return images^
        var p = self._params(
            batch,
            super_resolution,
            max(_CPU_BAND_OUTPUT_PIXELS, self.width() * super_resolution**2),
            threads,
        )
        batch.index(self.path, p)
        var out = Pointer[Scalar[dtype], UntrackedOrigin[mut=True]](
            unsafe_from_address=Int(images.data.unsafe_ptr())
        )
        if p.superres():
            batch.render[True](p, out)
        else:
            batch.render[False](p, out)
        return images^

    # -----------------------------------------------------------------------
    # on a GPU
    # -----------------------------------------------------------------------

    def render[
        dtype: DType = DType.float32
    ](
        self,
        ctx: DeviceContext[],
        frames_per_group: Int,
        *,
        super_resolution: Int = 1,
        start: Int = 0,
        stop: Optional[Int] = None,
        drop_incomplete: Bool = True,
    ) raises -> DeviceImageStack[dtype]:
        """The sums of consecutive groups of frames, rendered on a GPU.

        As on the CPU, but for `dtype`, which is float32 or int32. The images stay
        in the memory of the GPU: `to_host` copies them.
        """
        return self.render[dtype](
            ctx,
            _consecutive(
                frames_per_group,
                start,
                self._stop(start, stop),
                drop_incomplete,
            ),
            super_resolution=super_resolution,
        )

    def render[
        dtype: DType = DType.float32
    ](
        self,
        ctx: DeviceContext[],
        groups: List[List[Int]],
        *,
        super_resolution: Int = 1,
    ) raises -> DeviceImageStack[dtype]:
        """The sum of the frames of each group, rendered on a GPU."""
        comptime assert (
            dtype == DType.float32 or dtype == DType.int32
        ), "images rendered on a GPU are float32 or int32"
        self._check_super_resolution(super_resolution)
        var batch = _Batch(self, groups)
        var height = self.height() * super_resolution
        var width = self.width() * super_resolution
        var buffer = ctx.enqueue_create_buffer[dtype](
            max(1, len(groups) * height * width)
        )
        buffer.enqueue_fill(0)
        if batch.n_frames() > 0:
            var p = self._params(
                batch,
                super_resolution,
                _GPU_BAND_PIXELS * super_resolution**2,
                None,
            )
            batch.index(self.path, p)
            if p.superres():
                batch.render_on[True](ctx, p, buffer)
            else:
                batch.render_on[False](ctx, p, buffer)
        return DeviceImageStack(ctx, buffer^, len(groups), height, width)

    # -----------------------------------------------------------------------

    def _stop(self, start: Int, stop: Optional[Int]) raises -> Int:
        var last = stop.or_else(self.n_frames())
        if not 0 <= start <= last <= self.n_frames():
            raise Error(
                "frames ",
                start,
                " to ",
                last,
                " are not in ",
                self.path,
                ", which has ",
                self.n_frames(),
            )
        return last

    def _check_super_resolution(self, factor: Int) raises:
        if factor < 1 or factor & (factor - 1) != 0:
            raise Error("super_resolution must be 1, 2 or 4, not ", factor)
        if factor > self.max_super_resolution():
            raise Error(
                "super_resolution ",
                factor,
                " is finer than the events of ",
                self.path,
                ", which allow ",
                self.max_super_resolution(),
            )

    def _params(
        self,
        batch: _Batch,
        super_resolution: Int,
        band_output_pixels: Int,
        threads: Optional[Int],
    ) raises -> DecodeParams:
        if threads and threads.value() < 1:
            raise Error("threads must be at least 1, not ", threads.value())
        var level = 0
        while 1 << level < super_resolution:
            level += 1
        var n_pixels = self.height() * self.width()
        var band = _band_pixels(
            self.width(), n_pixels, band_output_pixels // super_resolution**2
        )
        return DecodeParams(
            n_frames=Int64(batch.n_frames()),
            n_groups=Int64(len(batch.group_starts) - 1),
            width=Int64(self.width()),
            n_pixels=Int64(n_pixels),
            skipbits=Int64(self.layout.skipbits),
            horzbits=Int64(self.layout.horzbits),
            vertbits=Int64(self.layout.vertbits),
            hshift=Int64(self.layout.horzbits - level),
            vshift=Int64(self.layout.vertbits - level),
            hsize=Int64(super_resolution),
            vsize=Int64(super_resolution),
            band=Int64(band),
            n_bands=Int64(ceildiv(n_pixels, band)),
            zero_output=1,
            threads=Int64(threads.or_else(num_physical_cores())),
        )


def _band_pixels(width: Int, n_pixels: Int, wanted: Int) -> Int:
    """About `wanted` sensor pixels: whole rows, or an equal part of one."""
    var band = max(1, wanted)
    if band >= width:
        return min(band // width * width, n_pixels)
    while width % band != 0:
        band -= 1
    return band


def _consecutive(
    frames_per_group: Int, start: Int, stop: Int, drop_incomplete: Bool
) raises -> List[List[Int]]:
    if frames_per_group < 1:
        raise Error(
            "frames_per_group must be at least 1, not ", frames_per_group
        )
    var groups = List[List[Int]]()
    for first in range(start, stop, frames_per_group):
        var last = min(first + frames_per_group, stop)
        if drop_incomplete and last - first < frames_per_group:
            break
        groups.append([frame for frame in range(first, last)])
    return groups^


struct _Batch(Movable):
    """The compressed frames of some groups, and what decoding them needs.

    Used within a method of its movie, which so outlives it.
    """

    var frame_ids: List[Int]
    var group_starts: List[Int64]
    var table: List[Int64]  # (offset in the data, byte count) of each frame
    var checkpoints: List[UInt32]
    var status: List[Int64]
    var _read: List[UInt8]  # the data, unless the movie is in memory
    var _in_memory: Optional[BytePtr]
    var n_bytes: Int

    def __init__(out self, movie: EERFile, groups: List[List[Int]]) raises:
        self.frame_ids = List[Int]()
        self.group_starts = [0]
        for group in groups:
            for frame in group:
                if not 0 <= frame < movie.n_frames():
                    raise Error(
                        "frame ",
                        frame,
                        " is not in ",
                        movie.path,
                        ", which has ",
                        movie.n_frames(),
                    )
                self.frame_ids.append(frame)
            self.group_starts.append(Int64(len(self.frame_ids)))
        # not those of the first and last frame: some files store them backwards
        var first = movie.layout.file_size
        var last = 0
        for frame in self.frame_ids:
            var offset = movie.layout.frame_offsets[frame]
            first = min(first, offset)
            last = max(last, offset + movie.layout.frame_sizes[frame])
        self.table = List[Int64](capacity=2 * len(self.frame_ids))
        for frame in self.frame_ids:
            self.table.append(Int64(movie.layout.frame_offsets[frame] - first))
            self.table.append(Int64(movie.layout.frame_sizes[frame]))
        self.checkpoints = List[UInt32]()
        self.status = List[Int64](length=len(self.frame_ids), fill=0)
        self.n_bytes = max(0, last - first) + PADDING
        self._read = List[UInt8]()
        self._in_memory = None
        if len(self.frame_ids) == 0:
            pass
        elif len(movie._bytes) > 0:
            self._in_memory = BytePtr(
                unsafe_from_address=Int(movie._bytes.unsafe_ptr()) + first
            )
        else:
            self._read = read_span(movie.path, first, last)

    def n_frames(self) -> Int:
        return len(self.frame_ids)

    def data(self) -> BytePtr:
        """The compressed frames. Valid for as long as the batch is used."""
        if self._in_memory:
            return self._in_memory.value()
        return BytePtr(unsafe_from_address=Int(self._read.unsafe_ptr()))

    def index(mut self, path: String, p: DecodeParams) raises:
        """Find the checkpoints, and count the events."""
        self.checkpoints = List[UInt32](
            unsafe_uninit_length=self.n_frames() * Int(p.n_bands + 1) * 2
        )
        if self.n_frames() == 0:
            return
        var failed = index_all(
            self.data(),
            _i64(self.table),
            p,
            U32Ptr(unsafe_from_address=Int(self.checkpoints.unsafe_ptr())),
            _i64(self.status),
        )
        if failed == 0:
            return
        for i in range(self.n_frames()):
            if self.status[i] < 0:
                raise Error(
                    failed,
                    " frame(s) of ",
                    path,
                    " are corrupt, e.g. frame ",
                    self.frame_ids[i],
                )

    def render[
        superres: Bool, dtype: DType
    ](
        mut self,
        p: DecodeParams,
        out_ptr: Pointer[Scalar[dtype], UntrackedOrigin[mut=True]],
    ):
        render_all[superres, dtype](
            self.data(),
            _i64(self.table),
            _i64(self.group_starts),
            p,
            U32Ptr(unsafe_from_address=Int(self.checkpoints.unsafe_ptr())),
            out_ptr,
        )

    def render_on[
        superres: Bool, dtype: DType
    ](
        mut self,
        ctx: DeviceContext[],
        p: DecodeParams,
        images: DeviceBuffer[dtype],
    ) raises:
        """Copy the batch to a GPU and render it there, before returning."""
        var frame_group = List[Int64](capacity=self.n_frames())
        for g in range(len(self.group_starts) - 1):
            for _ in range(self.group_starts[g], self.group_starts[g + 1]):
                frame_group.append(Int64(g))
        var d_data = ctx.enqueue_create_buffer[DType.uint8](self.n_bytes)
        ctx.enqueue_copy(d_data, self.data())
        var d_table = _upload(ctx, self.table)
        var d_frame_group = _upload(ctx, frame_group)
        var d_checkpoints = _upload(ctx, self.checkpoints)
        launch_render[superres, dtype](
            ctx,
            None,
            BytePtr(unsafe_from_address=Int(d_data.unsafe_ptr())),
            I64Ptr(unsafe_from_address=Int(d_table.unsafe_ptr())),
            I64Ptr(unsafe_from_address=Int(d_frame_group.unsafe_ptr())),
            U32Ptr(unsafe_from_address=Int(d_checkpoints.unsafe_ptr())),
            Pointer[Scalar[dtype], UntrackedOrigin[mut=True]](
                unsafe_from_address=Int(images.unsafe_ptr())
            ),
            p,
        )
        # the copies read host memory, and the kernel the buffers, by address
        ctx.synchronize()
        _ = d_data^
        _ = d_table^
        _ = d_frame_group^
        _ = d_checkpoints^
        _ = frame_group^


def _i64(mut values: List[Int64]) -> I64Ptr:
    return I64Ptr(unsafe_from_address=Int(values.unsafe_ptr()))


def _upload[
    dtype: DType
](ctx: DeviceContext[], values: List[Scalar[dtype]]) raises -> DeviceBuffer[
    dtype
]:
    var buffer = ctx.enqueue_create_buffer[dtype](len(values))
    ctx.enqueue_copy(buffer, values.unsafe_ptr())
    return buffer^
