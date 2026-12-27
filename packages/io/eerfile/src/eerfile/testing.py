"""Write synthetic EER files: the inverse of the decoder, for tests and benchmarks.

An EER frame is a little-endian bitstream (least significant bit first) of
fixed-length codes, each ``skipbits`` (+ ``horzbits + vertbits``) bits long:

- the first ``skipbits`` of a code are a run length ``skip``: the number of
  pixels without an event before the next one;
- ``skip == 2**skipbits - 1`` (all ones) only advances by that many pixels: no
  event follows, and the code is just ``skipbits`` long;
- otherwise an event follows at the pixel reached, and the code carries its
  sub-pixel position: ``horzbits`` then ``vertbits`` bits, each stored XORed
  with its bit count (so with 2 bits, position ``p`` is stored as ``p ^ 2``).

Pixels are counted in row-major order over the strip, and the pixel after an
event is the next one counted. A frame ends when the run length reaches the end
of the strip exactly (``pixel == height * width``), or when the bitstream ends.

>>> import numpy as np
>>> from eerfile.testing import random_events, write_eer
>>> rng = np.random.default_rng(0)
>>> frames = [random_events(rng, 64, 64, dose=0.05) for _ in range(10)]
>>> write_eer("movie.eer", frames, height=64, width=64)  # doctest: +SKIP
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

# compression code -> (skipbits, horzbits, vertbits); 65002 carries its own
FIXED_BITS = {65000: (8, 2, 2), 65001: (7, 2, 2)}


@dataclass
class FrameEvents:
    """The electron events of one frame.

    ``pixel`` holds the sensor pixel (row-major index) of each event, strictly
    increasing; ``sub_h`` / ``sub_v`` the horizontal / vertical sub-pixel
    position of each, in ``[0, 2**horzbits)`` / ``[0, 2**vertbits)``.
    """

    pixel: np.ndarray
    sub_h: np.ndarray
    sub_v: np.ndarray


def random_events(
    rng: np.random.Generator,
    height: int,
    width: int,
    dose: float,
    horzbits: int = 2,
    vertbits: int = 2,
) -> FrameEvents:
    """Events at ``dose`` per pixel (at most one per pixel), uniform positions."""
    n = height * width
    hit = rng.random(n) < dose
    pixel = np.flatnonzero(hit).astype(np.int64)
    return FrameEvents(
        pixel=pixel,
        sub_h=rng.integers(0, 2**horzbits, len(pixel)),
        sub_v=rng.integers(0, 2**vertbits, len(pixel)),
    )


def encode_frame(
    events: FrameEvents,
    n_pixels: int,
    skipbits: int = 7,
    horzbits: int = 2,
    vertbits: int = 2,
    terminate: bool = True,
    tail: bytes = b"",
) -> bytes:
    """The EER bitstream of ``events`` in a strip of ``n_pixels`` pixels.

    ``terminate`` ends the stream with a run reaching ``n_pixels`` exactly (as
    the cameras do); without it the stream just ends after the last event. The
    result is padded with zero bits to an even number of bytes, then ``tail``
    (arbitrary trailing bytes, which a decoder may read as codes) is appended.
    """
    pixel = np.asarray(events.pixel, dtype=np.int64)
    if len(pixel) and (
        np.any(np.diff(pixel) <= 0) or pixel[0] < 0 or pixel[-1] >= n_pixels
    ):
        raise ValueError("event pixels must be strictly increasing and in range")
    mask = (1 << skipbits) - 1
    nbits = skipbits + horzbits + vertbits
    gaps = np.diff(pixel, prepend=-1) - 1
    n_cont = gaps // mask
    counts = n_cont + 1
    total = int(counts.sum())
    values = np.full(total, mask, dtype=np.int64)
    lengths = np.full(total, skipbits, dtype=np.int64)
    at = np.cumsum(counts) - 1
    h = (np.asarray(events.sub_h, dtype=np.int64) ^ horzbits) & ((1 << horzbits) - 1)
    v = (np.asarray(events.sub_v, dtype=np.int64) ^ vertbits) & ((1 << vertbits) - 1)
    values[at] = (gaps % mask) | (h << skipbits) | (v << (skipbits + horzbits))
    lengths[at] = nbits
    if terminate:
        rest = n_pixels - (int(pixel[-1]) + 1 if len(pixel) else 0)
        conts, rem = divmod(rest, mask)
        tail_values = [mask] * conts
        tail_lengths = [skipbits] * conts
        if rem or not conts:
            # a final run reaching the end (its sub-pixel bits are never read)
            tail_values.append(rem)
            tail_lengths.append(nbits)
        values = np.concatenate([values, tail_values])
        lengths = np.concatenate([lengths, tail_lengths])
    stream = _pack_codes(values, lengths)
    if len(stream) % 2:
        stream += b"\0"
    return stream + tail


def _pack_codes(values: np.ndarray, lengths: np.ndarray) -> bytes:
    """Concatenate codes LSB-first into bytes (zero-padded to a byte)."""
    n_bits = int(lengths.sum())
    bits = np.zeros(n_bits + (-n_bits) % 8, dtype=np.uint8)
    starts = np.cumsum(lengths) - lengths
    for j in range(int(lengths.max()) if len(lengths) else 0):
        sel = j < lengths
        bits[starts[sel] + j] = (values[sel] >> j) & 1
    return np.packbits(bits, bitorder="little").tobytes()


def render_events(
    frames: Sequence[FrameEvents],
    height: int,
    width: int,
    factor: int = 1,
    horzbits: int = 2,
    vertbits: int = 2,
) -> np.ndarray:
    """``(n, height * factor, width * factor)`` uint8 images of the events.

    Independent of any decoder: the expected output of rendering ``frames`` at
    super-resolution ``factor`` (1 = sensor pixels), i.e. each event's sub-pixel
    position truncated to ``factor`` sub-pixels per pixel.
    """
    out = np.zeros((len(frames), height * factor, width * factor), dtype=np.uint8)
    for i, f in enumerate(frames):
        row, col = np.divmod(np.asarray(f.pixel), width)
        h = np.asarray(f.sub_h) >> (horzbits - int(np.log2(factor)))
        v = np.asarray(f.sub_v) >> (vertbits - int(np.log2(factor)))
        np.add.at(out[i], (row * factor + v, col * factor + h), 1)
    return out


def eer_metadata_xml(items: dict[str, object]) -> bytes:
    """``<metadata><item name="...">...</item>...</metadata>`` as written by EPU."""
    body = "".join(f'<item name="{k}">{v}</item>' for k, v in items.items())
    return f"<metadata>{body}</metadata>".encode()


def write_eer(
    path: str | os.PathLike,
    frames: Sequence[FrameEvents],
    height: int,
    width: int,
    compression: int = 65001,
    *,
    skipbits: int | None = None,
    horzbits: int = 2,
    vertbits: int = 2,
    metadata: dict[str, object] | None = None,
    bigtiff: bool = True,
    byteorder: str = "<",
    rows_per_strip: int | None = None,
    integrated_image: np.ndarray | None = None,
    orientation: int | None = None,
    terminate: bool = True,
    tail: bytes = b"",
) -> None:
    """Write ``frames`` as an EER movie (one TIFF page per frame).

    ``compression`` 65000 / 65001 fix the code lengths (8 / 7 run-length bits,
    2 + 2 sub-pixel bits); 65002 writes ``skipbits`` / ``horzbits`` /
    ``vertbits`` to tags 65007-65009. ``metadata`` is written as the XML of tag
    65001 (``numberOfFrames`` and the sensor size are filled in when missing).
    ``rows_per_strip`` splits each frame into strips of that many rows, each an
    independent bitstream. ``integrated_image`` (uint16 ``(height, width)``) is
    written as an uncompressed first page, as some EPU versions do, with
    orientation 1. ``orientation`` is the orientation tag of the frames.
    """
    if compression in FIXED_BITS:
        skipbits, horzbits, vertbits = FIXED_BITS[compression]
    elif compression == 65002:
        skipbits = 7 if skipbits is None else skipbits
    else:
        raise ValueError(f"not an EER compression: {compression}")
    rows = height if rows_per_strip is None else rows_per_strip
    meta = {
        "numberOfFrames": len(frames),
        "sensorImageHeight": height,
        "sensorImageWidth": width,
    } | dict(metadata or {})
    strips: list[list[bytes]] = []
    for f in frames:
        frame_strips = []
        pixel = np.asarray(f.pixel)
        for r0 in range(0, height, rows):
            lo, hi = r0 * width, min(height, r0 + rows) * width
            sel = (pixel >= lo) & (pixel < hi)
            part = FrameEvents(pixel[sel] - lo, f.sub_h[sel], f.sub_v[sel])
            frame_strips.append(
                encode_frame(
                    part, hi - lo, skipbits, horzbits, vertbits, terminate, tail
                )
            )
        strips.append(frame_strips)
    _write_tiff(
        os.fspath(path),
        strips,
        height,
        width,
        rows,
        compression,
        (skipbits, horzbits, vertbits),
        eer_metadata_xml(meta),
        bigtiff,
        byteorder,
        integrated_image,
        orientation,
    )


def _write_tiff(
    path: str,
    strips: list[list[bytes]],
    height: int,
    width: int,
    rows: int,
    compression: int,
    bits: tuple[int, int, int],
    xml: bytes,
    bigtiff: bool,
    bo: str,
    integrated: np.ndarray | None,
    orientation: int | None,
) -> None:
    """A minimal (Big)TIFF writer: data first, then the IFD chain."""
    off_t, off_size, entry_size = ("Q", 8, 20) if bigtiff else ("I", 4, 12)
    count_t = "Q" if bigtiff else "H"
    out = bytearray()
    out += b"II" if bo == "<" else b"MM"
    out += struct.pack(bo + "H", 43 if bigtiff else 42)
    if bigtiff:
        out += struct.pack(bo + "HHQ", 8, 0, 0)
    else:
        out += struct.pack(bo + "I", 0)
    first_ifd_at = len(out) - off_size

    # (offsets, bytecounts, compression) of every page, data written first
    pages: list[tuple[list[int], list[int], int]] = []
    if integrated is not None:
        data = np.ascontiguousarray(integrated, dtype=bo + "u2").tobytes()
        pages.append(([len(out)], [len(data)], 1))
        out += data
    for frame in strips:
        offs, counts = [], []
        for s in frame:
            offs.append(len(out))
            counts.append(len(s))
            out += s
        pages.append((offs, counts, compression))

    long_t = 16 if bigtiff else 4  # LONG8 or LONG
    prev_next_at = first_ifd_at
    for i, (offs, counts, comp) in enumerate(pages):
        entries: list[tuple[int, int, int, bytes]] = [
            (256, 4, 1, struct.pack(bo + "I", width)),
            (257, 4, 1, struct.pack(bo + "I", height)),
            (259, 3, 1, struct.pack(bo + "H", comp)),
            (262, 3, 1, struct.pack(bo + "H", 1)),
            (273, long_t, len(offs), struct.pack(bo + off_t * len(offs), *offs)),
            (278, 4, 1, struct.pack(bo + "I", rows if comp != 1 else height)),
            (279, long_t, len(counts), struct.pack(bo + off_t * len(counts), *counts)),
        ]
        if comp == 1:
            entries.append((258, 3, 1, struct.pack(bo + "H", 16)))
        page_orientation = 1 if comp == 1 else orientation
        if page_orientation is not None:
            entries.append((274, 3, 1, struct.pack(bo + "H", page_orientation)))
        if i == 0:
            entries.append((65001, 7, len(xml), xml))
        if comp == 65002:
            for code, n_bits in zip((65007, 65008, 65009), bits, strict=True):
                entries.append((code, 3, 1, struct.pack(bo + "H", n_bits)))
        entries.sort()
        # word-align the IFD
        if len(out) % 2:
            out += b"\0"
        ifd_at = len(out)
        struct.pack_into(bo + off_t, out, prev_next_at, ifd_at)
        n = len(entries)
        ifd_size = struct.calcsize(bo + count_t) + n * entry_size + off_size
        out += bytes(ifd_size)
        extra_at = len(out)
        pos = ifd_at + struct.calcsize(bo + count_t)
        struct.pack_into(bo + count_t, out, ifd_at, n)
        for tag, typ, count, value in entries:
            struct.pack_into(bo + "HH", out, pos, tag, typ)
            struct.pack_into(bo + off_t, out, pos + 4, count)
            if len(value) <= off_size:
                out[pos + 4 + off_size : pos + 4 + off_size + len(value)] = value
            else:
                struct.pack_into(bo + off_t, out, pos + 4 + off_size, extra_at)
                out += value
                if len(out) % 2:
                    out += b"\0"
                extra_at = len(out)
            pos += entry_size
        prev_next_at = ifd_at + ifd_size - off_size
    with open(path, "wb") as fh:
        fh.write(out)
