"""The values in the text of structure files."""

from std.ffi import external_call

from .names import BytePtr

comptime NL = UInt8(10)
comptime PLAIN = 0  # a value without quotes
comptime QUOTED = 1  # in quotes, or between lines that start with a semicolon
comptime END = 2  # of the text
comptime NAN = Float64(0) / Float64(0)


@fieldwise_init
struct Token(ImplicitlyCopyable, Movable):
    """Where a value is, without its quotes."""

    var start: Int
    var stop: Int
    var kind: Int

    @always_inline
    def size(self) -> Int:
        return self.stop - self.start


def line_end(text: BytePtr, start: Int, size: Int) -> Int:
    """Where the line break after `start` is, or the end of the text."""
    if start >= size:
        return size
    var at = external_call["memchr", Int](
        text.unsafe_offset(start), Int32(NL), size - start
    )
    return at - Int(text) if at != 0 else size


@always_inline
def next_token(text: BytePtr, mut at: Int, size: Int) -> Token:
    """The next value of mmCIF text from `at` on, which then is after it."""
    while True:
        while at < size and text[unsafe_offset=at] <= 32:
            at += 1
        if at >= size:
            return Token(size, size, END)
        if text[unsafe_offset=at] != 35:  # a comment
            break
        at = line_end(text, at, size)
    var start = at
    var first = text[unsafe_offset=at]
    if first == 34 or first == 39:  # " '
        at += 1
        while at < size and text[unsafe_offset=at] != NL:
            if text[unsafe_offset=at] == first and (
                text[unsafe_offset=at + 1] <= 32
            ):
                at += 1
                return Token(start + 1, at - 1, QUOTED)
            at += 1
        return Token(start + 1, at, QUOTED)
    if first == 59 and (start == 0 or text[unsafe_offset=start - 1] == NL):
        # ; starts text of several lines, and a line that starts with one ends it
        var stop = line_end(text, start, size)
        while stop + 1 < size and text[unsafe_offset=stop + 1] != 59:
            stop = line_end(text, stop + 1, size)
        at = min(stop + 2, size)
        return Token(start + 1, stop, QUOTED)
    while text[unsafe_offset=at] > 32 and at < size:
        at += 1
    return Token(start, at, PLAIN)


@always_inline
def is_missing(text: BytePtr, token: Token) -> Bool:
    """Whether a value is . or ?, for one that isn't given."""
    if token.size() != 1 or token.kind != PLAIN:
        return False
    var byte = text[unsafe_offset=token.start]
    return byte == 46 or byte == 63


def starts_with(text: BytePtr, at: Int, size: Int, word: StringSpan) -> Bool:
    """Whether the text at `at` is a word in lower case, whatever its own is."""
    var bytes = word.as_bytes()
    if at + len(bytes) > size:
        return False
    for i in range(len(bytes)):
        var byte = text[unsafe_offset=at + i]
        if byte >= 65 and byte <= 90:
            byte += 32
        if byte != bytes[i]:
            return False
    return True


def ends_values(text: BytePtr, token: Token) -> Bool:
    """Whether a token is a name or a word of mmCIF, rather than a value."""
    if token.kind != PLAIN:
        return token.kind == END
    var first = text[unsafe_offset=token.start]
    if first == 95:  # _
        return True
    if first != 108 and first != 76 and first != 100 and first != 68:  # l d
        if first != 115 and first != 83 and first != 103 and first != 71:  # s g
            return False
    return (
        starts_with(text, token.start, token.stop, "data_")
        or starts_with(text, token.start, token.stop, "save_")
        or (
            token.size() == 5
            and starts_with(text, token.start, token.stop, "loop_")
        )
        or (
            token.size() == 5
            and starts_with(text, token.start, token.stop, "stop_")
        )
        or (
            token.size() == 7
            and starts_with(text, token.start, token.stop, "global_")
        )
    )


@always_inline
def parse_int(text: BytePtr, start: Int, stop: Int, mut value: Int64) -> Bool:
    """Set `value` to an integer; False if the text isn't one."""
    var at = start
    var is_negative = at < stop and text[unsafe_offset=at] == 45
    if at < stop and (is_negative or text[unsafe_offset=at] == 43):
        at += 1
    if at == stop or stop - at > 18:
        return False
    var number = Int64(0)
    while at < stop:
        var digit = text[unsafe_offset=at] - 48
        if digit > 9:
            return False
        number = number * 10 + Int64(digit)
        at += 1
    value = -number if is_negative else number
    return True


@always_inline
def parse_float(
    text: BytePtr, start: Int, stop: Int, mut value: Float64
) -> Bool:
    """Set `value` to the nearest double of a number, which may be followed by its
    uncertainty, as in 1.25(3); False if the text isn't one.

    Up to 15 digits are m / 10^k, of two integers that doubles hold, and one
    division that rounds correctly.
    """
    var at = start
    var is_negative = at < stop and text[unsafe_offset=at] == 45
    if at < stop and (is_negative or text[unsafe_offset=at] == 43):
        at += 1
    var number = Int64(0)
    var digits = 0
    var scale = Float64(1)
    var after_point = False
    while at < stop:
        var byte = text[unsafe_offset=at]
        if byte >= 48 and byte <= 57:
            number = number * 10 + Int64(byte - 48)
            digits += 1
            if digits > 15:
                return _parse_any_float(text, start, stop, value)
            if after_point:
                scale *= 10
        elif byte == 46 and not after_point:
            after_point = True
        else:
            break
        at += 1
    if digits == 0:
        return False
    if at < stop and text[unsafe_offset=at] != 40:  # (
        return _parse_any_float(text, start, stop, value)
    value = Float64(number)
    if after_point:
        value /= scale
    if is_negative:
        value = -value
    return True


@no_inline
def _parse_any_float(
    text: BytePtr, start: Int, stop: Int, mut value: Float64
) -> Bool:
    var end = start
    while end < stop and text[unsafe_offset=end] != 40:
        end += 1
    try:
        value = atof(string(text, start, end))
        return True
    except:
        return False


def string(text: BytePtr, start: Int, stop: Int) -> String:
    return String(
        from_utf8_lossy=Span[UInt8, MutUntrackedOrigin](
            unsafe_ptr=text.unsafe_offset(start), length=max(0, stop - start)
        )
    )


def line_number(text: BytePtr, at: Int) -> Int:
    var number = 1
    for i in range(at):
        number += Int(text[unsafe_offset=i] == NL)
    return number
