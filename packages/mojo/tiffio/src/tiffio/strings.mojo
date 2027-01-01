"""Repeating bytes that were written before, as LZW and deflate do."""

comptime BytePtr = Pointer[UInt8, UntrackedOrigin[mut=True]]
comptime WIDE = 16


@always_inline
def repeat(into: BytePtr, at: Int, start: Int, length: Int, limit: Int):
    """Write at `at` the `length` bytes that start at `start`, before `at`.

    They may reach past `at`: then what was just written is repeated. Up to `WIDE`
    bytes more are written, but none from `limit` on.
    """
    if at + length + WIDE > limit:
        for i in range(length):
            into[unsafe_offset=at + i] = into[unsafe_offset=start + i]
        return
    var to = at
    var left = length
    var distance = at - start
    # what repeats every few bytes also repeats every twice as many
    while distance < WIDE and left > distance:
        _copy(into, start, to)
        to += distance
        left -= distance
        distance *= 2
    var done = 0
    while done < left:
        _copy(into, start + done, to + done)
        done += WIDE


@always_inline
def _copy(into: BytePtr, source: Int, to: Int):
    into.unsafe_offset(to).unsafe_store(
        into.unsafe_offset(source).unsafe_load[width=WIDE]()
    )


trait Packer(Movable):
    """A way to pack bytes."""

    def pack(mut self, source: BytePtr, size: Int, into: BytePtr) -> Int:
        """Pack `size` bytes, and return into how many."""
        ...


def most_packed(size: Int) -> Int:
    """The most bytes that a `Packer` makes of `size` bytes, whatever they are.
    """
    return 2 * size + 512
