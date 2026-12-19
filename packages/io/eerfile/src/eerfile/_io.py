"""Read the compressed bytes of an EER file into memory, in parallel.

There is one way to read, tuned for a movie that is read once, from a cold page
cache: chunks of the file on several threads, into one buffer. When a call uses
the whole movie, the whole file is read first and its TIFF structure is parsed
from that buffer (:func:`load_layout`): walking the IFD chain on disk takes one
small read per frame, each waiting for the one before, and on a cold file that
costs about as much as reading all of it. Otherwise (some of the frames, or a
file over :data:`MAX_WHOLE_FILE`) each launch reads the span of its frames.

The decoders read a frame's bitstream with wide (up to 8-byte) loads, so the
buffer they get extends :data:`PAD` bytes past the last frame.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ._tiff import EERLayout, read_layout

PAD = 16
# largest file read whole: bounds the memory held for the compressed frames
MAX_WHOLE_FILE = 1024**3
_CHUNK = 8 * 1024 * 1024
_READERS = 8


@dataclass
class FrameData:
    """Compressed frames in memory: ``buffer[offsets[i] : offsets[i] + nbytes[i]]``.

    ``buffer`` extends at least :data:`PAD` bytes past every frame.
    """

    buffer: np.ndarray  # uint8
    offsets: np.ndarray  # int64, into `buffer`
    nbytes: np.ndarray  # int64

    def table(self) -> np.ndarray:
        """``[n, 2]`` int64 (offset, byte count) of each frame, for the kernels."""
        return np.ascontiguousarray(np.stack([self.offsets, self.nbytes], axis=1))


def load_layout(path: str | os.PathLike) -> EERLayout:
    """The layout of an EER file, with the file's bytes in ``layout.data``.

    A file over :data:`MAX_WHOLE_FILE` is left on disk (``data`` is None).
    """
    size = os.stat(path).st_size
    if size > MAX_WHOLE_FILE:
        return read_layout(path)
    return read_layout(path, read_span(path, 0, size))


def load_frames(layout: EERLayout, frames: np.ndarray) -> FrameData:
    """The compressed bitstreams of ``frames`` (indices into the layout)."""
    frames = np.asarray(frames, dtype=np.int64)
    offsets = layout.frame_offsets[frames]
    nbytes = layout.frame_nbytes[frames]
    if len(frames) == 0:
        return FrameData(np.zeros(PAD, np.uint8), offsets, nbytes)
    # not those of the first and last frame: some files store frames backwards
    lo = int(offsets.min())
    hi = int((offsets + nbytes).max())
    if layout.data is not None:
        buffer = layout.data[lo : hi + PAD]
    else:
        buffer = read_span(layout.path, lo, hi)
    return FrameData(buffer, offsets - lo, nbytes)


def read_span(path: str | os.PathLike, lo: int, hi: int) -> np.ndarray:
    """Bytes ``lo`` to ``hi`` of a file, and :data:`PAD` zeros after them."""
    size = hi - lo
    buffer = np.empty(size + PAD, dtype=np.uint8)
    buffer[size:] = 0
    view = memoryview(buffer)

    def read(start: int) -> None:
        stop = min(size, start + _CHUNK)
        # a file object per chunk: `os.preadv` does not exist on Windows
        with open(path, "rb", buffering=0) as fh:
            fh.seek(lo + start)
            while start < stop:
                n = fh.readinto(view[start:stop])
                if not n:
                    raise OSError(f"unexpected end of file in {os.fspath(path)!r}")
                start += n

    starts = range(0, size, _CHUNK)
    if len(starts) <= 1:
        for start in starts:
            read(start)
    else:
        with ThreadPoolExecutor(min(_READERS, len(starts))) as pool:
            list(pool.map(read, starts))
    return buffer
