"""Launch the Mojo EER decoder on CPU or GPU.

Both take the compressed frames in one buffer (see ``eerfile._io``), a table
of (offset, byte count) per frame, ordered by group, and the CSR offsets of the
groups in it, and write ``out[g]`` = the sum of group ``g``'s frames rendered at
the requested super-resolution (see ``_mojo/eer_cpu.mojo``).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from ._kernels import cpu_kernels, device_session, gpu_kernels

# output dtypes the CPU kernel writes directly -> kernel code (`OUT_*` in
# _mojo/eer_decode.mojo). It adds 8-bit counts into the output, so these are the
# dtypes whose sums match the reference's (exact, or wrapping as its integer
# conversion does); any other dtype (float16, which stops counting at 2048,
# bool, float64, ...) is rendered as int32 counts and converted.
OUT_DTYPES: dict[torch.dtype, int] = {
    torch.uint8: 0,
    torch.int16: 1,
    torch.uint16: 1,
    torch.int32: 2,
    torch.float32: 4,
}

# output pixels a CPU work item accumulates into (one band of one group), in one
# byte each: few enough to stay in the core's cache while the group's frames are
# added
_CPU_BAND_PIXELS = 64 * 1024
# sensor pixels a GPU thread decodes (one band of one frame): ~60 events at
# typical doses, and few enough checkpoints (8 bytes per band and frame)
_GPU_BAND_SENSOR_PIXELS = 4096


class EerParams(NamedTuple):
    """Scalar parameters of a decode (read by NAME on the Mojo side)."""

    n_frames: int
    n_groups: int
    width: int
    n_pixels: int
    skipbits: int
    horzbits: int
    vertbits: int
    hshift: int
    vshift: int
    hsize: int
    vsize: int
    band: int
    n_bands: int
    out_dtype: int
    zero_output: int
    threads: int


class DecodeError(ValueError):
    """A frame's bitstream is corrupt (a run passes the end of the frame)."""


def band_pixels(width: int, n_pixels: int, out_pixels_per_band: int, sr: int) -> int:
    """Sensor pixels per band: a multiple of ``width`` or a divisor of it."""
    band = max(1, out_pixels_per_band // sr)
    if band >= width:
        return min((band // width) * width, n_pixels)
    while width % band:
        band -= 1
    return band


def params(
    *,
    n_frames: int,
    n_groups: int,
    height: int,
    width: int,
    bits: tuple[int, int, int],
    factors: tuple[int, int],
    dtype: torch.dtype,
    band_pixels_out: int,
    zero_output: bool,
    threads: int | None = None,
) -> EerParams:
    """Launch parameters; ``factors`` = (horizontal, vertical) super-resolution."""
    skipbits, horzbits, vertbits = bits
    hsize, vsize = factors
    n_pixels = height * width
    band = band_pixels(width, n_pixels, band_pixels_out, hsize * vsize)
    return EerParams(
        n_frames=n_frames,
        n_groups=n_groups,
        width=width,
        n_pixels=n_pixels,
        skipbits=skipbits,
        horzbits=horzbits,
        vertbits=vertbits,
        hshift=horzbits - (hsize.bit_length() - 1),
        vshift=vertbits - (vsize.bit_length() - 1),
        hsize=hsize,
        vsize=vsize,
        band=band,
        n_bands=-(-n_pixels // band),
        out_dtype=OUT_DTYPES[dtype],
        zero_output=int(zero_output),
        threads=torch.get_num_threads() if threads is None else max(1, threads),
    )


def _raise_failed(status: np.ndarray, frame_ids: np.ndarray) -> None:
    bad = frame_ids[np.flatnonzero(status < 0)]
    raise DecodeError(
        f"{len(bad)} EER frame(s) are corrupt (a run passes the end of the "
        f"frame), e.g. frame {int(bad[0])}"
    )


def render_cpu(
    buffer: np.ndarray,
    table: np.ndarray,
    group_offsets: np.ndarray,
    frame_ids: np.ndarray,
    out: torch.Tensor,
    p: EerParams,
) -> np.ndarray:
    """Decode on CPU into ``out`` (contiguous, CPU); returns per-frame event counts.

    ``p.band`` is chosen by the caller (see :func:`params`).
    """
    table = np.ascontiguousarray(table, dtype=np.int64)
    group_offsets = np.ascontiguousarray(group_offsets, dtype=np.int64)
    checkpoints = np.empty((p.n_frames, p.n_bands + 1, 2), dtype=np.uint32)
    status = np.zeros(p.n_frames, dtype=np.int64)
    addrs = (
        buffer.ctypes.data,
        table.ctypes.data,
        group_offsets.ctypes.data,
        checkpoints.ctypes.data,
        status.ctypes.data,
        out.data_ptr(),
    )
    failed = int(cpu_kernels().render(addrs, p))  # type: ignore[attr-defined]
    if failed:
        _raise_failed(status, frame_ids)
    return status


def cpu_band_pixels(width: int, factors: tuple[int, int]) -> int:
    """Output pixels per CPU band: whole sensor rows, as the kernel requires."""
    return max(_CPU_BAND_PIXELS, width * factors[0] * factors[1])


def gpu_band_pixels(factors: tuple[int, int]) -> int:
    """Output pixels per GPU thread at super-resolution ``factors``."""
    return _GPU_BAND_SENSOR_PIXELS * factors[0] * factors[1]


def index_cpu(
    buffer: np.ndarray, table: np.ndarray, frame_ids: np.ndarray, p: EerParams
) -> tuple[np.ndarray, np.ndarray]:
    """The index pass on CPU: (checkpoints, per-frame event counts)."""
    table = np.ascontiguousarray(table, dtype=np.int64)
    checkpoints = np.empty((p.n_frames, p.n_bands + 1, 2), dtype=np.uint32)
    status = np.zeros(p.n_frames, dtype=np.int64)
    addrs = (
        buffer.ctypes.data,
        table.ctypes.data,
        checkpoints.ctypes.data,
        status.ctypes.data,
    )
    failed = int(cpu_kernels().index(addrs, p))  # type: ignore[attr-defined]
    if failed:
        _raise_failed(status, frame_ids)
    return checkpoints, status


# output dtypes the GPU kernel accumulates into directly (atomically)
GPU_DTYPES = (torch.int32, torch.float32)


def render_gpu(
    buffer: torch.Tensor,
    table: torch.Tensor,
    frame_group: torch.Tensor,
    checkpoints: torch.Tensor,
    out: torch.Tensor,
    p: EerParams,
) -> None:
    """The render pass on ``out.device`` (CUDA / MPS); all tensors there.

    ``out`` (int32 or float32, see :data:`GPU_DTYPES`) must be zeroed.
    """
    from ._gpu import device_index, prepare_launch

    device = out.device
    bufs = (buffer, table, frame_group, checkpoints, out)
    addrs = prepare_launch(device, bufs)
    session = device_session(device_index(device))
    gpu_kernels().render_gpu(session, bufs, p, addrs)  # type: ignore[attr-defined]
