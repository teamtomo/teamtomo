"""Synthetic EER movies, written from events that the tests know."""

from std.testing import assert_equal

from eerfile import ImageStack

comptime HEIGHT = 40
comptime WIDTH = 56
comptime N_FRAMES = 11
comptime SKIP_BITS = 7
comptime RUN_ONLY = 127  # a code that advances 127 pixels, without an event


@fieldwise_init
struct Event(ImplicitlyCopyable, Movable):
    var pixel: Int  # row by row
    var h: Int  # position in the pixel, in quarters
    var v: Int


def random_frames(n_frames: Int, one_in: Int) -> List[List[Event]]:
    """Frames with an event on about one pixel in `one_in`, always the same."""
    var state: UInt64 = 12345
    var frames = List[List[Event]]()
    for _ in range(n_frames):
        var events = List[Event]()
        for pixel in range(HEIGHT * WIDTH):
            state = state * 6364136223846793005 + 1442695040888963407
            var bits = Int(state >> 40)
            if bits // 16 % one_in == 0:
                events.append(Event(pixel, bits & 3, bits >> 2 & 3))
        frames.append(events^)
    return frames^


struct _Bits:
    """A bitstream, least significant bit first."""

    var bytes: List[UInt8]
    var n: Int

    def __init__(out self):
        self.bytes = List[UInt8]()
        self.n = 0

    def write(mut self, value: Int, count: Int):
        for i in range(count):
            if self.n % 8 == 0:
                self.bytes.append(0)
            self.bytes[self.n // 8] |= UInt8((value >> i & 1) << (self.n % 8))
            self.n += 1


def encode(events: List[Event], n_pixels: Int) -> List[UInt8]:
    """A frame in compression 65001: 7-bit runs, 2 + 2 bits of position."""
    var stream = _Bits()
    var next_pixel = 0
    for event in events:
        var run = event.pixel - next_pixel
        while run >= RUN_ONLY:
            stream.write(RUN_ONLY, SKIP_BITS)
            run -= RUN_ONLY
        stream.write(run, SKIP_BITS)
        stream.write(event.h ^ 2, 2)
        stream.write(event.v ^ 2, 2)
        next_pixel = event.pixel + 1
    var rest = n_pixels - next_pixel
    while rest >= RUN_ONLY:
        stream.write(RUN_ONLY, SKIP_BITS)
        rest -= RUN_ONLY
    stream.write(rest, SKIP_BITS)
    stream.write(0, 4)
    return stream.bytes.copy()


struct _Tiff:
    var bytes: List[UInt8]
    var big_endian: Bool

    def __init__(out self, big_endian: Bool):
        self.bytes = List[UInt8]()
        self.big_endian = big_endian

    def uint(mut self, value: Int, size: Int):
        for i in range(size):
            var shift = size - 1 - i if self.big_endian else i
            self.bytes.append(UInt8(value >> (8 * shift) & 255))

    def set_uint(mut self, at: Int, value: Int, size: Int):
        for i in range(size):
            var shift = size - 1 - i if self.big_endian else i
            self.bytes[at + i] = UInt8(value >> (8 * shift) & 255)


def write_movie(
    path: String,
    streams: List[List[UInt8]],
    *,
    big_tiff: Bool = True,
    big_endian: Bool = False,
    metadata: String = "",
) raises:
    """An EER file of already encoded frames."""
    var size = 8 if big_tiff else 4  # of an offset
    var tiff = _Tiff(big_endian)
    tiff.uint(0x4D4D if big_endian else 0x4949, 2)
    tiff.uint(43 if big_tiff else 42, 2)
    if big_tiff:
        tiff.uint(8, 2)
        tiff.uint(0, 2)
    var link = len(tiff.bytes)  # where the offset of the next page goes
    tiff.uint(0, size)
    var xml_at = len(tiff.bytes)
    for byte in metadata.as_bytes():
        tiff.bytes.append(byte)
    for i in range(len(streams)):
        var at = len(tiff.bytes)
        for byte in streams[i]:
            tiff.bytes.append(byte)
        # tag, type (3: 16 bits, 4: 32 bits, 7: bytes), count, value
        var tags: List[Tuple[Int, Int, Int, Int]] = [
            (256, 4, 1, WIDTH),
            (257, 4, 1, HEIGHT),
            (259, 3, 1, 65001),
            (273, 4, 1, at),
            (274, 3, 1, 2),
            (279, 4, 1, len(streams[i])),
        ]
        if i == 0 and metadata.byte_length() > 0:
            tags.append((65001, 7, metadata.byte_length(), xml_at))
        tiff.set_uint(link, len(tiff.bytes), size)
        tiff.uint(len(tags), 8 if big_tiff else 2)
        for tag in tags:
            tiff.uint(tag[0], 2)
            tiff.uint(tag[1], 2)
            tiff.uint(tag[2], size)
            var value_size = 2 if tag[1] == 3 else (4 if tag[1] == 4 else size)
            tiff.uint(tag[3], value_size)
            tiff.uint(0, size - value_size)
        link = len(tiff.bytes)
        tiff.uint(0, size)
    with open(path, "w") as file:
        file.write_bytes(tiff.bytes)


def write_frames(path: String, frames: List[List[Event]]) raises:
    var streams = List[List[UInt8]]()
    for events in frames:
        streams.append(encode(events, HEIGHT * WIDTH))
    write_movie(path, streams)


def assert_shows[
    dtype: DType
](
    images: ImageStack[dtype],
    frames: List[List[Event]],
    groups: List[List[Int]],
    factor: Int,
) raises:
    """The images are the events of the groups' frames, and nothing else."""
    var expected = ImageStack[dtype](
        len(groups), HEIGHT * factor, WIDTH * factor
    )
    for ref pixel in expected.data:
        pixel = 0
    for g in range(len(groups)):
        for frame in groups[g]:
            for event in frames[frame]:
                var row = event.pixel // WIDTH * factor + event.v * factor // 4
                var column = (
                    event.pixel % WIDTH * factor + event.h * factor // 4
                )
                expected[g, row, column] += 1
    assert_equal(images.n_images, expected.n_images)
    assert_equal(images.height, expected.height)
    assert_equal(images.width, expected.width)
    var n_wrong = 0
    for i in range(len(expected.data)):
        n_wrong += Int(images.data[i] != expected.data[i])
    assert_equal(n_wrong, 0)
