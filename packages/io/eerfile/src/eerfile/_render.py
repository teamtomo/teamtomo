"""Decode, render and group-sum EER frames into a torch tensor.

`_Plan` is the engine behind every public reading function. It reads
the frame layout from the TIFF structure (``_tiff``), gets the compressed
frames into memory (``_io``) and hands them to the Mojo decoder, or to the
reference decoder (tifffile + imagecodecs) when that can't run.
`render_groups` streams its groups, ``batch_size`` per launch;
``read``, ``read_frames`` and ``render`` render all of theirs in one launch
(`render_groups_from_layout`).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from . import backend as _backend
from ._io import FrameData, load_frames, load_layout
from ._memory import RecycledMemory
from ._tiff import EERLayout, read_layout

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    from ._mojo_backend import _ops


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


def open_layout(
    file: str | os.PathLike, backend: str | None, whole: bool, ahead: bool = False
) -> EERLayout:
    """The layout of ``file``, read whole (``whole``) if the Mojo decoder can run.

    With ``ahead``, without waiting for all of it to be read.

    The reference reads the file itself, so a copy would only double the reads
    and hold the memory; whether the frames suit the Mojo decoder is known only
    once the TIFF is parsed (`_Plan` then drops the copy).
    """
    if whole and _backend.resolve(backend) != "reference":
        from ._mojo_backend import kernels_available

        if kernels_available("cpu"):
            return load_layout(file, ahead)
    return read_layout(file)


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


class _Plan:
    """A validated render of ``frames`` grouped by ``offsets``.

    It settles which decoder runs, where, and into what shape; `render`
    runs it for some of the groups.

    Everything that can fail on the arguments, or warn about a fallback, does
    so here, when the plan is made (at the user's call, not at the first
    ``next()`` of a stream).
    """

    def __init__(
        self,
        layout: EERLayout,
        frames: np.ndarray,
        offsets: np.ndarray,
        *,
        factor: int = 1,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        backend: str | None = None,
        threads: int | None = None,
    ) -> None:
        self.layout = layout
        self.factor = factor
        self.factors = super_resolution_factors(layout, factor)
        self.frames = np.ascontiguousarray(frames, dtype=np.int64)
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        if len(self.frames) and (
            self.frames.min() < 0 or self.frames.max() >= layout.n_frames
        ):
            raise IndexError(f"frame index out of range [0, {layout.n_frames})")
        self.dtype = dtype
        self.device = torch.device(device)
        self.threads = threads
        hs, vs = self.factors
        self.plane = (layout.height * vs, layout.width * hs)
        name = _backend.resolve(backend)
        self.mojo = _use_mojo(name, layout, self.device)
        if not self.mojo and layout.data is not None:
            layout.data.cancel()  # the reference reads the file itself
            layout.data = None
        self.on_gpu = self.mojo and self.device.type != "cpu" and _gpu_usable(name)

    @property
    def n_groups(self) -> int:
        return len(self.offsets) - 1

    def load(self, g0: int, g1: int) -> FrameData | None:
        """Start reading the frames of groups ``g0`` to ``g1``, for `render`."""
        if not self.mojo:
            return None
        f0, f1 = int(self.offsets[g0]), int(self.offsets[g1])
        return load_frames(self.layout, self.frames[f0:f1])

    def render(
        self,
        g0: int,
        g1: int,
        out: torch.Tensor | None = None,
        data: FrameData | None = None,
    ) -> torch.Tensor:
        """Groups ``g0`` to ``g1``, in ``out`` or in a new tensor on the device.

        ``data`` is what `load` returned for them, if it was called before.
        """
        layout, dtype, device = self.layout, self.dtype, self.device
        shape = (g1 - g0, *self.plane)
        if out is not None and (
            tuple(out.shape) != shape or out.dtype != dtype or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be a contiguous {dtype} tensor of shape {shape}"
            )
        f0, f1 = int(self.offsets[g0]), int(self.offsets[g1])
        frames = self.frames[f0:f1]
        offsets = self.offsets[g0 : g1 + 1] - f0
        if not self.mojo:
            result = _render_reference(
                layout, frames, offsets, self.factor, dtype, self.threads
            )
            if out is not None:
                return out.copy_(result)
            return result.to(device)

        from ._mojo_backend import _ops

        if data is None:
            data = load_frames(layout, frames)
        data.wait()
        if self.on_gpu:
            p = _ops.params(
                n_frames=len(frames),
                n_groups=g1 - g0,
                height=layout.height,
                width=layout.width,
                bits=(layout.skipbits, layout.horzbits, layout.vertbits),
                factors=self.factors,
                dtype=dtype if dtype in _ops.GPU_DTYPES else torch.int32,
                band_pixels_out=_ops.gpu_band_pixels(self.factors),
                zero_output=False,
                threads=self.threads,
            )
            return _render_on_device(
                data, frames, offsets, shape, dtype, device, p, out
            )

        target: torch.Tensor
        if out is None or out.device.type != "cpu":
            target = torch.empty(shape, dtype=dtype)
        else:
            target = out
        _render_on_cpu(
            data, frames, offsets, layout, self.factors, self.threads, target
        )
        if out is not None:
            if target is not out:
                out.copy_(target)
            return out
        return target.to(device)


def render_groups_from_layout(
    layout: EERLayout,
    frames: np.ndarray,
    offsets: np.ndarray,
    *,
    out: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """All groups in one launch, into ``out`` or a new tensor.

    Group ``g`` = sum of ``frames[offsets[g]:offsets[g + 1]]`` (frame
    indices); ``kwargs`` as `_Plan`.
    """
    plan = _Plan(layout, frames, offsets, **kwargs)
    return plan.render(0, plan.n_groups, out)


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
            band_pixels_out=_ops.cpu_band_pixels(layout.width, factors),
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


def _gpu_usable(name: str) -> bool:
    """Whether the GPU kernels load (raises if ``name`` requires them)."""
    from ._mojo_backend import kernels_available, load_error, report_fallback

    if name == "mojo":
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
    if out is not None and out.dtype == acc_dtype and _same_device(out.device, device):
        acc = out.zero_()
    else:
        acc = torch.zeros(shape, dtype=acc_dtype, device=device)
    if p.n_frames == 0:
        return acc if out is None else out.copy_(acc)
    checkpoints, _ = _ops.index_cpu(data.buffer, data.table(), frames, p)
    frame_group = np.repeat(
        np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets)
    )
    # Blocking copies: a non-blocking one from pageable memory may run after its
    # source (a temporary here) is gone, on MPS. On CUDA the bulk of the bytes
    # go through pinned memory, copied on torch's stream (ordered with the
    # launch, which is enqueued on that stream too).
    host = torch.from_numpy(data.buffer)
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


# groups each launch renders at most, and on a GPU always, if `batch_size` is "auto"
# (see `render_groups`, README)
DEFAULT_BATCH_SIZE = 8
# a launch on the CPU renders fewer, as the memory of small launches is soon used
# again, but at least 2, and enough to have this many frames for the threads
_CPU_BATCH_FRAMES = 32


def _auto_batch_size(plan: _Plan) -> int:
    """Groups each launch renders, if the caller doesn't say."""
    if not plan.mojo or plan.device.type != "cpu" or plan.n_groups == 0:
        return DEFAULT_BATCH_SIZE
    frames_per_group = max(1.0, len(plan.frames) / plan.n_groups)
    wanted = math.ceil(_CPU_BATCH_FRAMES / frames_per_group)
    return min(DEFAULT_BATCH_SIZE, max(2, wanted))


def _same_device(a: torch.device, b: torch.device) -> bool:
    """Whether ``a`` and ``b`` are one device ("mps" is "mps:0", ...)."""
    return a.type == b.type and _index(a) == _index(b)


def _index(device: torch.device) -> int:
    if device.index is not None:
        return device.index
    return torch.cuda.current_device() if device.type == "cuda" else 0


def _check_out(
    out: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Raise unless ``out`` can hold every group: shape, dtype, device."""
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"out must be a torch.Tensor, got {type(out).__name__}")
    problems = []
    if tuple(out.shape) != shape:
        problems.append(f"shape {tuple(out.shape)}, not {shape}")
    if out.dtype != dtype:
        problems.append(f"dtype {out.dtype}, not {dtype}")
    if not _same_device(out.device, device):
        problems.append(f"device {out.device}, not {device}")
    if not out.is_contiguous():
        problems.append("not contiguous")
    if problems:
        raise ValueError(
            "out must be a contiguous tensor of the groups' shape (see "
            "`render_groups(...).shape`), dtype and device; it has "
            + ", ".join(problems)
        )


class GroupIterator(Iterator[torch.Tensor]):
    """Rendered groups, one ``(h, w)`` tensor per ``next()``.

    Each launch renders ``batch_size`` groups into a tensor and the iterator
    yields views of it. A group stays valid however long it is kept: on the CPU,
    a later launch uses the memory of an earlier one again only once none of its
    groups is held. The frames of the next launch are read meanwhile. With
    ``out``, each launch renders straight into its slice of ``out`` and the
    iterator yields views of ``out``. ``len()`` is the number of groups,
    ``shape`` that of the whole stack.

    Made by `render_groups` and `render_frame_groups`, not constructed
    directly.

    Parameters
    ----------
    plan: _Plan
        The groups to render, and how.
    batch_size: int, "auto" or None
        Groups each launch renders; ``None`` renders all at once.
    out: torch.Tensor or None
        Optional tensor of the iterator's ``shape`` to render every group into.
    """

    def __init__(
        self,
        plan: _Plan,
        batch_size: int | Literal["auto"] | None,
        out: torch.Tensor | None = None,
    ) -> None:
        if batch_size == "auto":
            batch_size = _auto_batch_size(plan)
        if batch_size is None:
            batch_size = max(plan.n_groups, 1)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1 or None, got {batch_size}")
        if out is not None:
            _check_out(out, (plan.n_groups, *plan.plane), plan.dtype, plan.device)
        self._out = out
        self._plan = plan
        self._batch_size = batch_size
        self._next_group = 0  # first group of the next launch
        self._batch: torch.Tensor | None = None
        self._i = 0  # next group of `_batch` to yield
        self._next_data: FrameData | None = None  # of the next launch
        # with fewer launches, there is no memory to use again
        recycles = plan.mojo and plan.device.type == "cpu" and out is None
        self._memory: RecycledMemory | None = None
        if recycles and plan.n_groups > 2 * batch_size:
            self._memory = RecycledMemory()

    def __len__(self) -> int:
        return self._plan.n_groups

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self._plan.n_groups, *self._plan.plane)

    def __iter__(self) -> GroupIterator:
        return self

    def __next__(self) -> torch.Tensor:
        if self._batch is None:
            g0 = self._next_group
            if g0 >= self._plan.n_groups:
                raise StopIteration
            g1 = min(self._plan.n_groups, g0 + self._batch_size)
            out = None
            if self._out is not None:
                out = self._out[g0:g1]
            elif self._memory is not None:
                out = self._memory.empty((g1 - g0, *self._plan.plane), self._plan.dtype)
            data = self._next_data
            self._next_data = None
            if data is None:
                data = self._plan.load(g0, g1)
            if g1 < self._plan.n_groups:
                g2 = min(self._plan.n_groups, g1 + self._batch_size)
                self._next_data = self._plan.load(g1, g2)
            self._batch = self._plan.render(g0, g1, out, data)
            self._next_group = g1
            if g1 == self._plan.n_groups:  # no more launches
                self._plan.layout.data = None  # the file's bytes
                self._memory = None
            self._i = 0
        group = self._batch[self._i]
        self._i += 1
        if self._i == len(self._batch):
            self._batch = None  # held by its views only, from now on
        return group


def render_groups(
    file: str | os.PathLike,
    frames_per_group: int,
    *,
    super_resolution: int = 1,
    start: int = 0,
    stop: int | None = None,
    drop_incomplete: bool = True,
    batch_size: int | Literal["auto"] | None = "auto",
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    backend: str | None = None,
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> GroupIterator:
    """Render an EER movie into sums of consecutive frames, one group at a time.

    Frames ``start`` to ``stop`` are split into consecutive groups of
    ``frames_per_group`` frames; each group is rendered at ``super_resolution``
    and summed. This is the fast path: decoding, rendering and summing are one
    fused pass, and no per-frame image is ever made.

    The groups are rendered ``batch_size`` at a time, as you iterate: each
    launch decodes that many groups at once into a tensor, and the iterator
    yields views of it one by one. A group stays valid after later launches: on
    the CPU, the memory of a launch is used again once none of its groups is
    held, and is freed with the iterator or when the last launch is done.
    A larger ``batch_size`` takes more memory and can give more throughput
    (``None``: all groups in one launch).

    For the whole stack in one tensor, pass ``out``: each launch then renders
    straight into it, with no copy and no memory beyond ``out``::

        movie = torch.empty(eerfile.render_groups("movie.eer", 20).shape)
        for _ in eerfile.render_groups("movie.eer", 20, out=movie):
            pass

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
    batch_size: int, "auto" or None
        Groups each launch renders; ``None`` renders all at once. By default 8 on
        a GPU, where larger batches are faster at 1x, and 2 to 8 on the CPU, where
        smaller ones are: about 32 frames. Two launches' groups are held at a time
        (more if you keep some).
    dtype: torch.dtype
        Output dtype: ``torch.float32`` (default), ``float16``, ``int32``,
        ``int16``, ``uint16``, ``uint8`` or any other torch dtype; the counts
        are converted as torch converts integers. Integer outputs wrap on
        overflow, as the reference does; ``float16`` is exact up to 2048 counts
        per pixel and rounds above.
    device: torch.device or str
        Device of the output, where the frames are decoded too. (Without usable
        GPU kernels, a GPU output is decoded on the CPU and copied.)
    backend: str
        ``"auto"``, ``"mojo"`` or ``"reference"``; overrides
        `eerfile.set_backend` for this call (it is resolved when you call
        this function, not as you iterate).
    threads: int
        Most CPU threads to use (default: ``torch.get_num_threads()``).
    out: torch.Tensor
        Optional tensor to render every group into: contiguous, of the
        iterator's ``shape``, ``dtype`` and ``device``. The iterator then
        yields views of it, each filled when it is yielded.

    Returns
    -------
    groups: GroupIterator
        ``len(groups)`` tensors of shape ``(height * s, width * s)``, with
        ``s = super_resolution``; ``groups.shape`` is that of the whole stack.
    """
    # every frame is used: read the file at once
    whole = start <= 0 and stop is None
    layout = open_layout(file, backend, whole, ahead=True)
    stop = layout.n_frames if stop is None else min(stop, layout.n_frames)
    start = max(0, start)
    frames = np.arange(start, max(start, stop), dtype=np.int64)
    offsets = group_offsets(len(frames), frames_per_group, drop_incomplete)
    frames = frames[: offsets[-1]]
    plan = _Plan(
        layout,
        frames,
        offsets,
        factor=super_resolution,
        dtype=dtype,
        device=device,
        backend=backend,
        threads=threads,
    )
    return GroupIterator(plan, batch_size, out)


def frame_group_offsets(
    groups: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """(frames, CSR offsets) of explicit groups of frame indices."""
    sizes = [len(g) for g in groups]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    frames = (
        np.concatenate([np.asarray(g, dtype=np.int64) for g in groups])
        if groups
        else np.zeros(0, np.int64)
    )
    return frames, offsets


def render_frame_groups(
    file: str | os.PathLike,
    groups: Sequence[Sequence[int]],
    *,
    super_resolution: int = 1,
    batch_size: int | Literal["auto"] | None = "auto",
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    backend: str | None = None,
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> GroupIterator:
    """Like `render_groups`, with explicit frame indices per group.

    Parameters
    ----------
    file: os.PathLike
        The EER file.
    groups: Sequence[Sequence[int]]
        EER frame indices summed into each output image, one sequence per
        group. Groups may differ in size.
    super_resolution: int
        1 renders on the sensor pixels; 2 or 4 also use the sub-pixel position
        of each event (output 2x or 4x larger along each axis). Capped per axis
        at the sub-pixel resolution of the file (4 for Falcon 4 / 4i).
    batch_size: int, "auto" or None
        Groups each launch renders; ``None`` renders all at once. By default 8 on
        a GPU, where larger batches are faster at 1x, and 2 to 8 on the CPU, where
        smaller ones are: about 32 frames. Two launches' groups are held at a time
        (more if you keep some).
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
        `eerfile.set_backend` for this call (it is resolved when you call
        this function, not as you iterate).
    threads: int
        Most CPU threads to use (default: ``torch.get_num_threads()``).
    out: torch.Tensor
        Optional tensor to render every group into: contiguous, of the
        iterator's ``shape``, ``dtype`` and ``device``. The iterator then
        yields views of it, each filled when it is yielded.

    Returns
    -------
    groups: GroupIterator
        ``len(groups)`` tensors of shape ``(height * s, width * s)``, with
        ``s = super_resolution``; ``groups.shape`` is that of the whole stack.
    """
    frames, offsets = frame_group_offsets(groups)
    plan = _Plan(
        read_layout(file),
        frames,
        offsets,
        factor=super_resolution,
        dtype=dtype,
        device=device,
        backend=backend,
        threads=threads,
    )
    return GroupIterator(plan, batch_size, out)
