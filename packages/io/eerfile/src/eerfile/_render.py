"""Decode, render and group-sum EER frames into a torch tensor.

:func:`render_groups` is the engine behind every public reading function. It
reads the frame layout from the TIFF structure (``_tiff``), gets the
compressed frames into memory (``_io``) and hands them to the Mojo decoder,
or to the reference decoder (tifffile + imagecodecs) when that can't run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from . import backend as _backend
from ._io import PAD, FrameData, IOMode, load_frames
from ._tiff import EERLayout, read_layout

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    from ._mojo_backend import _ops

# Where the decoding of an output on a GPU runs (see _decode_on_device).
DecodeOn = str  # "auto" | "cpu" | "device"


def superres_level(factor: int) -> int:
    """``log2(factor)``, tifffile's ``superres``; ``factor`` must be 1, 2, 4, ..."""
    if factor < 1 or factor & (factor - 1):
        raise ValueError(f"super_resolution must be 1, 2, 4, ...; got {factor}")
    return factor.bit_length() - 1


def super_resolution_factors(layout: EERLayout, factor: int) -> tuple[int, int]:
    """(horizontal, vertical) factors for a requested ``factor``, as tifffile.

    ``factor`` must be a power of two; each axis is capped at the sub-pixel
    resolution its code carries (``2**horzbits`` / ``2**vertbits``).
    """
    level = superres_level(factor)
    return 2 ** min(layout.horzbits, level), 2 ** min(layout.vertbits, level)


def group_offsets(n: int, frames_per_group: int, drop_incomplete: bool) -> np.ndarray:
    """CSR offsets of consecutive groups of ``frames_per_group`` of ``n`` frames."""
    if frames_per_group < 1:
        raise ValueError(f"frames_per_group must be >= 1, got {frames_per_group}")
    n_groups = n // frames_per_group if drop_incomplete else -(-n // frames_per_group)
    return np.minimum(np.arange(n_groups + 1) * frames_per_group, n).astype(np.int64)


def _use_mojo(name: str, layout: EERLayout, device: torch.device) -> bool:
    """Whether this call runs the Mojo decoder (raises if required but unusable)."""
    if name == "reference":
        return False
    from ._mojo_backend import kernels_available, load_error, report_fallback

    if not layout.single_strip:
        if name == "mojo":
            raise ValueError(
                f"the Mojo decoder reads frames stored in one strip only; "
                f"{layout.path} has frames in several (use the reference backend)"
            )
        return False
    if name == "mojo":
        error = load_error("cpu")
        if error is not None:
            raise error
        return True
    if kernels_available("cpu"):
        return True
    report_fallback("cpu")
    return False


def render_groups_from_layout(
    layout: EERLayout,
    frames: np.ndarray,
    offsets: np.ndarray,
    *,
    factor: int = 1,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    backend: str | None = None,
    io: IOMode = "auto",
    decode_on: DecodeOn = "auto",
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Group ``g`` = sum of ``frames[offsets[g]:offsets[g + 1]]`` (frame indices)."""
    device = torch.device(device)
    hs, vs = super_resolution_factors(layout, factor)
    n_groups = len(offsets) - 1
    shape = (n_groups, layout.height * vs, layout.width * hs)
    if out is not None and (
        tuple(out.shape) != shape or out.dtype != dtype or not out.is_contiguous()
    ):
        raise ValueError(f"out must be a contiguous {dtype} tensor of shape {shape}")
    frames = np.ascontiguousarray(frames, dtype=np.int64)
    if len(frames) and (frames.min() < 0 or frames.max() >= layout.n_frames):
        raise IndexError(f"frame index out of range [0, {layout.n_frames})")
    name = _backend.resolve(backend)
    if not _use_mojo(name, layout, device):
        result = _render_reference(layout, frames, offsets, factor, dtype, threads)
        if out is not None:
            return out.copy_(result)
        return result.to(device)

    from ._mojo_backend import _ops

    bits = (layout.skipbits, layout.horzbits, layout.vertbits)
    on_gpu = device.type != "cpu" and _decode_on_device(name, device, decode_on)
    # the GPU path uploads one contiguous copy: read it so, not via a mmap
    data = load_frames(layout, frames, "read" if on_gpu and io == "auto" else io)
    if on_gpu:
        p = _ops.params(
            n_frames=len(frames),
            n_groups=n_groups,
            height=layout.height,
            width=layout.width,
            bits=bits,
            factors=(hs, vs),
            dtype=dtype if dtype in _ops.GPU_DTYPES else torch.int32,
            band_pixels_out=_ops.gpu_band_pixels((hs, vs)),
            zero_output=False,
            threads=threads,
        )
        return _render_on_device(data, frames, offsets, shape, dtype, device, p, out)

    target: torch.Tensor
    if out is None or out.device.type != "cpu":
        target = torch.empty(shape, dtype=dtype)
    else:
        target = out
    _render_on_cpu(data, frames, offsets, layout, (hs, vs), threads, target)
    if out is not None:
        if target is not out:
            out.copy_(target)
        return out
    return target.to(device)


# bytes of int32 counts rendered at once for an output dtype the CPU kernel
# doesn't write directly (see `_ops.OUT_DTYPES`), before their conversion
_CONVERT_CHUNK_BYTES = 256 * 1024 * 1024


def _render_on_cpu(
    data: FrameData,
    frames: np.ndarray,
    offsets: np.ndarray,
    layout: EERLayout,
    factors: tuple[int, int],
    threads: int | None,
    target: torch.Tensor,
) -> None:
    """Decode on the CPU into ``target`` (contiguous, on the CPU, any dtype).

    The kernel writes the dtypes of ``_ops.OUT_DTYPES`` directly. Any other is
    rendered as int32 counts, a few groups at a time, and converted as the
    reference converts its int64 sums (``float16`` rounds above 2048, ``bool``
    is True where there is an event, ...).
    """
    from ._mojo_backend import _ops

    table = data.table()

    def launch(g0: int, g1: int, dst: torch.Tensor) -> None:
        f0, f1 = int(offsets[g0]), int(offsets[g1])
        p = _ops.params(
            n_frames=f1 - f0,
            n_groups=g1 - g0,
            height=layout.height,
            width=layout.width,
            bits=(layout.skipbits, layout.horzbits, layout.vertbits),
            factors=factors,
            dtype=dst.dtype,
            band_pixels_out=_ops.cpu_band_pixels(dst.dtype),
            zero_output=True,
            threads=threads,
        )
        if p.n_frames == 0:
            dst.zero_()
        else:
            _ops.render_cpu(
                data.buffer,
                table[f0:f1],
                offsets[g0 : g1 + 1] - f0,
                frames[f0:f1],
                dst,
                p,
            )

    n_groups = len(offsets) - 1
    if target.dtype in _ops.OUT_DTYPES:
        launch(0, n_groups, target)
        return
    plane_bytes = 4 * target.shape[1] * target.shape[2]
    per_chunk = max(1, _CONVERT_CHUNK_BYTES // max(plane_bytes, 1))
    for g0 in range(0, n_groups, per_chunk):
        g1 = min(n_groups, g0 + per_chunk)
        counts = torch.empty((g1 - g0, *target.shape[1:]), dtype=torch.int32)
        launch(g0, g1, counts)
        target[g0:g1].copy_(counts)


def _decode_on_device(name: str, device: torch.device, decode_on: DecodeOn) -> bool:
    """Whether to decode on ``device`` (a GPU) rather than on the CPU.

    "auto" decodes on the GPU whenever its kernels load: measured on an Apple
    M4 Pro it beats decoding on the CPU and copying at every super-resolution
    (README); on CUDA it also avoids moving 10-200x more bytes over PCIe.
    """
    if decode_on not in ("auto", "cpu", "device"):
        raise ValueError(f"decode_on must be 'auto', 'cpu' or 'device': {decode_on}")
    if decode_on == "cpu":
        return False
    from ._mojo_backend import kernels_available, load_error, report_fallback

    if name == "mojo" or decode_on == "device":
        error = load_error("gpu")
        if error is not None:
            raise error
        return True
    if kernels_available("gpu"):
        return True
    report_fallback("gpu")
    return False


def _render_on_device(
    data: FrameData,
    frames: np.ndarray,
    offsets: np.ndarray,
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    device: torch.device,
    p: _ops.EerParams,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Index on the CPU, upload the compressed frames, render on the GPU."""
    from ._mojo_backend import _ops

    acc_dtype = dtype if dtype in _ops.GPU_DTYPES else torch.int32
    if out is not None and out.dtype == acc_dtype and out.device == device:
        acc = out.zero_()
    else:
        acc = torch.zeros(shape, dtype=acc_dtype, device=device)
    if p.n_frames == 0:
        return acc if out is None else out.copy_(acc)
    host_buffer = _compact(data)
    checkpoints, _ = _ops.index_cpu(host_buffer, data.table(), frames, p)
    frame_group = np.repeat(
        np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets)
    )
    # Blocking copies: a non-blocking one from pageable memory may run after its
    # source (a temporary here) is gone, on MPS. On CUDA the bulk of the bytes
    # go through pinned memory, copied on torch's stream (ordered with the
    # launch, which is enqueued on that stream too).
    host = torch.from_numpy(host_buffer)
    pinned = device.type == "cuda"
    if pinned:
        host = host.pin_memory()
    buffer = host.to(device, non_blocking=pinned)
    table = torch.from_numpy(data.table()).to(device)
    groups = torch.from_numpy(frame_group).to(device)
    cps = torch.from_numpy(checkpoints.view(np.int32)).to(device)
    _ops.render_gpu(buffer, table, groups, cps, acc, p)
    if out is not None:
        return out if acc is out else out.copy_(acc)
    return acc if acc.dtype == dtype else acc.to(dtype)


def _compact(data: FrameData) -> np.ndarray:
    """The bytes the frames span (plus padding), rebasing ``data`` onto them."""
    lo = int(data.offsets.min())
    hi = int((data.offsets + data.nbytes).max())
    if lo == 0 and len(data.buffer) == hi + PAD:
        return data.buffer
    buf = np.empty(hi - lo + PAD, dtype=np.uint8)
    buf[: hi - lo] = data.buffer[lo:hi]
    buf[hi - lo :] = 0
    data.buffer = buf
    data.offsets = data.offsets - lo
    data.keepalive = None
    return buf


# bytes of frames the reference decodes at once (bounds its memory)
_REFERENCE_CHUNK_BYTES = 512 * 1024 * 1024


def _render_reference(
    layout: EERLayout,
    frames: np.ndarray,
    offsets: np.ndarray,
    factor: int,
    dtype: torch.dtype,
    threads: int | None,
) -> torch.Tensor:
    """The reference: tifffile + imagecodecs decode the frames, torch sums them."""
    from tifffile import TiffFile

    hs, vs = super_resolution_factors(layout, factor)
    level = factor.bit_length() - 1
    n_groups = len(offsets) - 1
    plane = (layout.height * vs, layout.width * hs)
    out = torch.empty((n_groups, *plane), dtype=dtype)
    chunk = max(1, _REFERENCE_CHUNK_BYTES // (plane[0] * plane[1]))
    with TiffFile(layout.path, superres=level) as tif:
        for g in range(n_groups):
            group = frames[offsets[g] : offsets[g + 1]]
            total = torch.zeros(plane, dtype=torch.int64)
            for i in range(0, len(group), chunk):
                key = group[i : i + chunk].tolist()
                a = tif.asarray(key=key, series=0, maxworkers=threads)
                a = a.reshape(len(key), *plane).view(np.uint8)  # bool: 0 / 1
                total += torch.from_numpy(a).sum(0, dtype=torch.int32)
            out[g] = total.to(dtype)
    return out


def render_groups(
    file: str | os.PathLike,
    frames_per_group: int,
    *,
    super_resolution: int = 1,
    start: int = 0,
    stop: int | None = None,
    drop_incomplete: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    backend: str | None = None,
    io: IOMode = "auto",
    decode_on: DecodeOn = "auto",
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Render an EER movie into sums of consecutive frames, as a torch tensor.

    Frames ``start`` to ``stop`` are split into consecutive groups of
    ``frames_per_group`` frames; each group is rendered at ``super_resolution``
    and summed. This is the fast path: decoding, rendering and summing are one
    fused pass, and no per-frame image is ever made.

    Parameters
    ----------
    file: os.PathLike
        The EER file.
    frames_per_group: int
        Number of EER frames summed into each output image.
    super_resolution: int
        1 renders on the sensor pixels; 2 or 4 also use the sub-pixel position
        of each event (output 2x or 4x larger along each axis). Capped per axis
        at the sub-pixel resolution of the file (4 for Falcon 4 / 4i).
    start, stop: int
        The range of EER frames to read (``stop=None``: to the last frame).
    drop_incomplete: bool
        Drop a last group with fewer than ``frames_per_group`` frames (default),
        or keep it.
    dtype: torch.dtype
        Output dtype: ``torch.float32`` (default), ``float16``, ``int32``,
        ``int16``, ``uint16``, ``uint8`` or any other torch dtype; the counts
        are converted as torch converts integers. Integer outputs wrap on
        overflow, as the reference does; ``float16`` is exact up to 2048 counts
        per pixel and rounds above.
    device: torch.device or str
        Device of the output. On a GPU the frames are decoded there by default.
    backend: str
        ``"auto"``, ``"mojo"`` or ``"reference"``; overrides
        :func:`eerfile.set_backend` for this call.
    io: str
        How the compressed frames are read: ``"auto"``, ``"mmap"``, ``"read"``
        or ``"pread"`` (see ``eerfile._io``).
    decode_on: str
        For a GPU ``device``: ``"auto"`` / ``"device"`` decode on the GPU from
        the uploaded compressed frames, ``"cpu"`` decodes on the CPU and copies
        the output to the GPU.
    threads: int
        Most CPU threads to use (default: ``torch.get_num_threads()``).
    out: torch.Tensor
        Optional output tensor to write into (contiguous, right shape/dtype).

    Returns
    -------
    images: torch.Tensor
        ``(n_groups, height * s, width * s)`` with ``s = super_resolution``.
    """
    layout = read_layout(file)
    stop = layout.n_frames if stop is None else min(stop, layout.n_frames)
    start = max(0, start)
    frames = np.arange(start, max(start, stop), dtype=np.int64)
    offsets = group_offsets(len(frames), frames_per_group, drop_incomplete)
    frames = frames[: offsets[-1]]
    return render_groups_from_layout(
        layout,
        frames,
        offsets,
        factor=super_resolution,
        dtype=dtype,
        device=device,
        backend=backend,
        io=io,
        decode_on=decode_on,
        threads=threads,
        out=out,
    )


def render_frame_groups(
    file: str | os.PathLike,
    groups: Sequence[Sequence[int]],
    **kwargs: object,
) -> torch.Tensor:
    """Like :func:`render_groups`, with explicit frame indices per group."""
    layout = read_layout(file)
    sizes = [len(g) for g in groups]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    frames = (
        np.concatenate([np.asarray(g, dtype=np.int64) for g in groups])
        if groups
        else np.zeros(0, np.int64)
    )
    return render_groups_from_layout(layout, frames, offsets, **kwargs)  # type: ignore[arg-type]
