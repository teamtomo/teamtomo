"""Get the compressed frames of an EER file into memory, in one buffer.

The decoders read a frame's bitstream with wide (up to 8-byte) loads, so the
buffer they get must extend at least :data:`PAD` bytes past the last frame.
Three ways to fill it:

* ``"mmap"`` -- map the file and hand the decoder the mapping itself, with no
  copy: the kernel's threads fault the pages in (in parallel) as they decode.
  Used when the frames end at least ``PAD`` bytes before the end of the file.
* ``"read"`` -- one ``readinto`` of the span holding the frames.
* ``"pread"`` -- the span read in parallel chunks (``os.preadv`` on threads),
  which can help with a cold page cache on fast storage.

The span read is the bytes from the first to the end of the last requested
frame (EER frames are stored back to back, so little else is read).
"""

from __future__ import annotations

import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from ._tiff import EERLayout

PAD = 16
IOMode = Literal["auto", "mmap", "read", "pread"]
_PREAD_CHUNK = 8 * 1024 * 1024


@dataclass
class FrameData:
    """Compressed frames in memory: ``buffer[offsets[i] : offsets[i] + nbytes[i]]``.

    ``buffer`` is padded by at least :data:`PAD` readable bytes. ``keepalive``
    holds what the buffer's memory belongs to (a memory map).
    """

    buffer: np.ndarray  # uint8
    offsets: np.ndarray  # int64, into `buffer`
    nbytes: np.ndarray  # int64
    keepalive: object = None

    def table(self) -> np.ndarray:
        """``[n, 2]`` int64 (offset, byte count) of each frame, for the kernels."""
        return np.ascontiguousarray(np.stack([self.offsets, self.nbytes], axis=1))


def load_frames(
    layout: EERLayout, frames: np.ndarray, mode: IOMode = "auto"
) -> FrameData:
    """The compressed bitstreams of ``frames`` (indices into the layout)."""
    frames = np.asarray(frames, dtype=np.int64)
    offs = layout.frame_offsets[frames]
    nbytes = layout.frame_nbytes[frames]
    if len(frames) == 0:
        return FrameData(np.zeros(PAD, np.uint8), offs, nbytes)
    lo = int(offs.min())
    hi = int((offs + nbytes).max())
    if mode == "auto":
        mode = "mmap"
    if mode == "mmap" and hi + PAD <= layout.file_size:
        with open(layout.path, "rb") as fh:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        # no madvise: threads decode many frames at once, and SEQUENTIAL
        # (and WILLNEED) made a cold read slower on macOS (210 / 150 ms vs
        # 135 ms for 140 MB)
        buf = np.frombuffer(mm, dtype=np.uint8)
        return FrameData(buf, offs, nbytes, keepalive=mm)
    buf = np.empty(hi - lo + PAD, dtype=np.uint8)
    buf[hi - lo :] = 0
    with open(layout.path, "rb", buffering=0) as fh:
        if mode == "pread":
            _pread_parallel(fh.fileno(), buf, lo, hi - lo)
        else:
            fh.seek(lo)
            view = memoryview(buf)[: hi - lo]
            got = 0
            while got < hi - lo:
                n = fh.readinto(view[got:])
                if not n:
                    raise OSError(f"unexpected end of file in {layout.path}")
                got += n
    return FrameData(buf, offs - lo, nbytes)


def _pread_parallel(fd: int, buf: np.ndarray, start: int, size: int) -> None:
    """Fill ``buf[:size]`` from ``fd`` at ``start``, in parallel chunks."""
    view = memoryview(buf)

    def read(chunk: int) -> None:
        a = chunk * _PREAD_CHUNK
        b = min(size, a + _PREAD_CHUNK)
        got = 0
        while a + got < b:
            n = os.preadv(fd, [view[a + got : b]], start + a + got)
            if not n:
                raise OSError("unexpected end of file")
            got += n

    n_chunks = (size + _PREAD_CHUNK - 1) // _PREAD_CHUNK
    with ThreadPoolExecutor(min(16, max(1, n_chunks))) as pool:
        list(pool.map(read, range(n_chunks)))
