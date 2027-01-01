"""Read the compressed bytes of an EER file into memory, in parallel.

Files are read in chunks on several threads, into one buffer. When a call uses
the whole movie, the whole file is read, and its TIFF structure is parsed from
that buffer (`load_layout`): walking the IFD chain on disk takes one small read
per frame, each waiting for the one before, and on a cold file that costs about
as much as reading all of it. Otherwise (some of the frames, or a file over
`MAX_WHOLE_FILE`) the span of a launch's frames is read.

A stream of several launches doesn't wait for the whole file (``ahead``): the IFD
chain is walked on disk while the file is read, and each launch waits only for the
chunks that hold its frames (`Span.wait`).

The decoders read a frame's bitstream with wide (up to 8-byte) loads, so the
buffer they get extends `PAD` bytes past the last frame.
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

    ``buffer`` extends at least `PAD` bytes past every frame. It may still be being
    read: call `wait` before using it.
    """

    buffer: np.ndarray  # uint8
    offsets: np.ndarray  # int64, into `buffer`
    nbytes: np.ndarray  # int64
    span: Span | None = None  # that `buffer` is bytes `lo` to `hi` of
    lo: int = 0
    hi: int = 0

    def wait(self) -> None:
        """Return once the frames are in ``buffer``."""
        if self.span is not None:
            self.span.wait(self.lo, self.hi)

    def table(self) -> np.ndarray:
        """``[n, 2]`` int64 (offset, byte count) of each frame, for the kernels."""
        return np.ascontiguousarray(np.stack([self.offsets, self.nbytes], axis=1))


class Span:
    """Bytes ``lo`` to ``hi`` of a file, and `PAD` zeros after them.

    Several threads read them into ``buffer``, in order, from the moment this is
    made.
    """

    def __init__(self, path: str | os.PathLike, lo: int, hi: int) -> None:
        size = hi - lo
        self.buffer = np.empty(size + PAD, dtype=np.uint8)
        self.buffer[size:] = 0
        view = memoryview(self.buffer)
        chunk = self._chunk = _CHUNK

        def read(start: int) -> None:
            stop = min(size, start + chunk)
            # a file object per chunk: `os.preadv` does not exist on Windows
            with open(path, "rb", buffering=0) as fh:
                fh.seek(lo + start)
                while start < stop:
                    n = fh.readinto(view[start:stop])
                    if not n:
                        raise OSError(f"unexpected end of file in {os.fspath(path)!r}")
                    start += n

        starts = range(0, size, chunk)
        pool = ThreadPoolExecutor(min(_READERS, max(1, len(starts))))
        self._reads = [pool.submit(read, start) for start in starts]
        pool.shutdown(wait=False)  # its threads end after the last chunk

    def wait(self, lo: int = 0, hi: int | None = None) -> None:
        """Return once bytes ``lo`` to ``hi`` of ``buffer`` are read.

        Raises the error of a read that failed.
        """
        last = None if hi is None else -(-hi // self._chunk)
        for read in self._reads[lo // self._chunk : last]:
            read.result()

    def cancel(self) -> None:
        """Don't read the chunks that no thread has started on."""
        for read in self._reads:
            read.cancel()


def load_layout(path: str | os.PathLike, ahead: bool = False) -> EERLayout:
    """The layout of an EER file, with the file's bytes in ``layout.data``.

    With ``ahead``, they may still be being read when this returns. A file over
    `MAX_WHOLE_FILE` is left on disk (``data`` is None).
    """
    size = os.stat(path).st_size
    if size > MAX_WHOLE_FILE:
        return read_layout(path)
    data = Span(path, 0, size)
    try:
        if ahead:
            layout = read_layout(path)
        else:
            data.wait()
            layout = read_layout(path, data.buffer)
    except BaseException:
        data.cancel()
        raise
    layout.data = data
    return layout


def load_frames(layout: EERLayout, frames: np.ndarray) -> FrameData:
    """The compressed bitstreams of ``frames`` (indices into the layout).

    They may still be being read: see `FrameData.wait`.
    """
    frames = np.asarray(frames, dtype=np.int64)
    offsets = layout.frame_offsets[frames]
    nbytes = layout.frame_nbytes[frames]
    if len(frames) == 0:
        return FrameData(np.zeros(PAD, np.uint8), offsets, nbytes)
    # not those of the first and last frame: some files store frames backwards
    lo = int(offsets.min())
    hi = int((offsets + nbytes).max())
    if layout.data is not None:
        buffer = layout.data.buffer[lo : hi + PAD]
        return FrameData(buffer, offsets - lo, nbytes, layout.data, lo, hi)
    span = Span(layout.path, lo, hi)
    return FrameData(span.buffer, offsets - lo, nbytes, span, 0, hi - lo)
