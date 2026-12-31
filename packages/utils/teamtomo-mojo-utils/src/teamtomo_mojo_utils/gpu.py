"""GPU interop helpers: raw device addresses + Metal heap residency.

Shared by the TeamTomo packages whose Mojo GPU kernels read and write torch
tensors in place (torch-fourier-slice, torch-image-interpolation).

The Mojo GPU kernels run directly on the memory backing a torch GPU tensor --
no host round-trip. To make that work the Python side has to hand Mojo a raw
device virtual address for each tensor and (on Apple/Metal) keep the tensor's
heap resident and the two command queues synchronised.

Two backends:

* **CUDA** -- ``tensor.data_ptr()`` is already a CUDA device VA, so it is
  passed straight through. Ordering between torch and the Mojo kernel is the
  stream's job: the launch is enqueued on torch's own current stream (see
  `stream_address`), so no device-wide synchronisation is needed.
* **Metal (MPS)** -- ``tensor.data_ptr()`` is the ``id<MTLBuffer>`` Obj-C
  object pointer, *not* a GPU VA (verified: ``object_getClassName`` reports
  ``AGXG...Buffer``). We recover the real VA the same way Mojo does
  internally: ``[MTLBuffer gpuAddress] + storage_offset_bytes`` (see
  `gpu_address`). Metal also evicts idle GPU heaps after ~1-1.5s, and
  Mojo does not declare foreign (torch-owned) buffers to its compute encoder,
  so a kernel pointing at an evicted heap silently reads zeros and drops
  writes. A Metal residency set holds the heaps of recent launches in place
  (see `HeapResidency`). Before macOS 15, which has no residency sets,
  `revive_heaps` touches each tensor with a tiny torch op right before
  dispatch: that leaves a gap, as a kernel that starts late (its pipeline is
  still compiling, or the GPU is busy) can find its heap evicted again.

Metal hazards between Mojo launches
-----------------------------------

Metal orders the work of one command queue by tracking hazards on the
resources each encoder declares. Mojo declares only the buffers it allocated
itself, never torch's, so between two Mojo kernels that touch the same torch
buffer Metal tracks NO hazard: a kernel that depends on the one before it (it
reads what that one wrote, or adds into a buffer that one zeroed) may start
before its predecessor finishes, and now and then it does. In
torch-image-interpolation a zero-fill kernel followed by a scatter into the
zeroed image gradient left stale memory in the gradient about 1 run in 100
(seen on an M4 Pro, on main as well as with strided inputs, more often under
concurrent GPU load). On Metal, then, a Mojo entry point should launch at most
one kernel per dependent chain: do the earlier step with a torch op before the
launch (`pre_launch_sync` flushes torch's queue first), fuse the steps into one
kernel, or synchronise the context between them. CUDA is not affected: launches
on one stream run in order.

Patterned on gabrieldemarmiesse/causal-conv1d-mojo's ``_mps.py``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import threading
import time
from functools import lru_cache

import torch

# ---------------------------------------------------------------------------
# Metal gpuAddress extraction (Obj-C)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _objc() -> ctypes.CDLL:
    """Load libobjc and pin the C ABI for the selectors we call.

    ``objc_msgSend.argtypes`` MUST be set on Apple Silicon -- without it the
    default (variadic) ABI is wrong and the call segfaults on entry.
    """
    lib_path = ctypes.util.find_library("objc")
    if lib_path is None:
        raise OSError("libobjc not found -- Metal GPU interop requires macOS")
    libobjc = ctypes.cdll.LoadLibrary(lib_path)
    libobjc.sel_registerName.restype = ctypes.c_void_p
    libobjc.sel_registerName.argtypes = [ctypes.c_char_p]
    libobjc.objc_msgSend.restype = ctypes.c_uint64
    libobjc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return libobjc


@lru_cache(maxsize=1)
def _sel_gpu_address() -> int:
    return int(_objc().sel_registerName(b"gpuAddress"))


def gpu_address(t: torch.Tensor) -> int:
    """Metal GPU virtual address of ``t``'s first element.

    Non-zero storage offsets (sliced views) are handled by adding the byte
    delta between ``tensor.data_ptr()`` and the storage's ``data_ptr()`` to the
    buffer's base ``gpuAddress``. The kernels index ``base + i*stride_i`` with
    element strides, so base + offset is all they need.
    """
    storage = t.untyped_storage()
    buf_obj = storage.data_ptr()
    if buf_obj == 0:
        return 0
    base_gpu = int(_objc().objc_msgSend(buf_obj, _sel_gpu_address()))
    offset_bytes = t.data_ptr() - buf_obj
    return base_gpu + offset_bytes


def device_address(t: torch.Tensor) -> int:
    """Raw device VA of ``t`` for the current GPU backend (0 for empty)."""
    if t.numel() == 0:
        return 0
    if t.device.type == "mps":
        return gpu_address(t)
    return t.data_ptr()


def device_index(device: torch.device) -> int:
    """Index of ``device`` among the GPUs, as Mojo's ``DeviceContext`` counts them.

    CUDA: the device's own index, or torch's current device for a bare
    ``"cuda"``. torch and Mojo both enumerate the devices as the CUDA driver
    does, so the index means the same GPU to both (also under
    ``CUDA_VISIBLE_DEVICES``). ROCm builds of torch also report AMD GPUs as
    ``"cuda"``, so their indexes pass through the same way (untested on AMD
    hardware). Metal has a single device, index 0.
    """
    if device.type != "cuda":
        return 0
    if device.index is None:
        return torch.cuda.current_device()
    return device.index


# The CUDA driver's explicit handle for the legacy default stream
# (``CU_STREAM_LEGACY``). torch reports the default stream's ``CUstream`` as 0
# (the NULL stream), which the Mojo entry points reserve for "no external
# stream" (Metal), so the default stream is passed under this alias instead.
# Whether HIP accepts this alias on AMD GPUs is untested.
_CU_STREAM_LEGACY = 0x1


def stream_address(device: torch.device) -> int:
    """Address of torch's active GPU stream for the launch to enqueue on.

    CUDA: the current stream's ``CUstream`` -- the Mojo kernel wraps it and
    enqueues on it, so ordering with the surrounding torch ops needs no device
    sync. torch's default stream is the NULL stream and is passed as the
    driver's ``CU_STREAM_LEGACY`` alias: a 0 would send the entry point down
    the Metal path below, which synchronises the whole context on every launch
    and so blocks the host (holding the GIL) until the kernel has finished.
    Metal/MPS: 0 (no external-stream handoff; the kernel runs on the
    DeviceContext's own stream and the entry point syncs it).

    A launch should also reuse one ``DeviceStream`` wrapping this address
    (``DeviceSession.ensure_stream`` in ``teamtomo_device_session.mojo``):
    tearing down a per-call wrapper issues a ``cuStreamSynchronize``.
    """
    if device.type == "cuda":
        return _cuda_raw_stream(device) or _CU_STREAM_LEGACY
    return 0


if hasattr(torch._C, "_cuda_getCurrentRawStream"):

    def _cuda_raw_stream(device: torch.device) -> int:
        """Current ``CUstream`` of ``device`` via torch's C accessor."""
        return int(torch._C._cuda_getCurrentRawStream(device_index(device)))

else:  # pragma: no cover  (older torch)

    def _cuda_raw_stream(device: torch.device) -> int:
        return int(torch.cuda.current_stream(device).cuda_stream)


# ---------------------------------------------------------------------------
# Metal heap residency + queue sync
# ---------------------------------------------------------------------------

# macOS evicts idle GPU memory after about a second (see
# ggml-org/llama.cpp#10119). Touching each heap at least this often keeps it
# comfortably resident while a steady loop pays almost nothing.
_REVIVE_WINDOW_S = 0.35
# Per-storage last-revival stamps, keyed on t.data_ptr() (much cheaper than
# untyped_storage()). Keyed per pointer, not a
# single global stamp: a call inside the window may still introduce a tensor
# whose heap has been idle for minutes, which must force a revival.
_revive_stamp: dict[int, float] = {}


# A heap that no launch used for this many ticks is let go. Ticks, not a time:
# if the whole process is held up between a launch's preparation and its kernel,
# only one tick passes.
_RESIDENCY_TICK_S = 1.0
_RESIDENCY_TICKS = 3


def _send(
    receiver: int | None,
    selector: bytes,
    *args: object,
    argtypes: tuple = (),
    restype: type | None = None,
) -> int | None:
    """Send an Obj-C message whose signature is not the one `_objc` pins."""
    lib = _objc()
    prototype = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)
    result: int | None = prototype(("objc_msgSend", lib))(
        receiver, lib.sel_registerName(selector), *args
    )
    return result


class HeapResidency:
    """Keeps the Metal heaps of recent launches resident, in one residency set.

    Wiring a heap can take tens of milliseconds, so heaps stay in the set between
    launches. The set also keeps them allocated, even after
    ``torch.mps.empty_cache()``, so a thread drops the ones that launches stopped
    using (see `_RESIDENCY_TICKS`); it ends when none are left.
    """

    def __init__(self, residency_set: int) -> None:
        self._set = residency_set
        self._idle_ticks: dict[int, int] = {}
        self._lock = threading.Lock()  # a residency set is not thread-safe

    @classmethod
    def create(cls, buffer: int) -> HeapResidency | None:
        """A set on the device of an ``MTLBuffer``, or None before macOS 15."""
        lib = _objc()
        lib.objc_getClass.restype = ctypes.c_void_p
        lib.objc_getClass.argtypes = [ctypes.c_char_p]
        descriptor_class = lib.objc_getClass(b"MTLResidencySetDescriptor")
        if descriptor_class is None:
            return None
        pointer = ctypes.c_void_p
        device = _send(buffer, b"device", restype=pointer)
        descriptor = _send(descriptor_class, b"new", restype=pointer)
        residency_set = _send(
            device,
            b"newResidencySetWithDescriptor:error:",
            descriptor,
            None,
            argtypes=(pointer, pointer),
            restype=pointer,
        )
        _send(descriptor, b"release")
        return None if residency_set is None else cls(residency_set)

    def hold(self, tensors: list[torch.Tensor]) -> None:
        """Make the heaps of MPS tensors resident, until launches stop using them."""
        buffers = {t.untyped_storage().data_ptr() for t in tensors}
        # a buffer that is not part of a heap is an allocation of its own
        allocations = {_send(b, b"heap", restype=ctypes.c_void_p) or b for b in buffers}
        with self._lock:
            new = allocations - self._idle_ticks.keys()
            if new and not self._idle_ticks:
                threading.Thread(target=self._drop_idle_heaps, daemon=True).start()
            self._idle_ticks.update(dict.fromkeys(allocations, 0))
            self._change(b"addAllocation:", new)
            _send(self._set, b"requestResidency")

    def _change(self, selector: bytes, allocations: set[int]) -> None:
        for allocation in allocations:
            _send(self._set, selector, allocation, argtypes=(ctypes.c_void_p,))
        if allocations:
            _send(self._set, b"commit")

    def _drop_idle_heaps(self) -> None:
        while True:
            time.sleep(_RESIDENCY_TICK_S)
            with self._lock:
                for allocation in self._idle_ticks:
                    self._idle_ticks[allocation] += 1
                idle = {
                    allocation
                    for allocation, ticks in self._idle_ticks.items()
                    if ticks >= _RESIDENCY_TICKS
                }
                for allocation in idle:
                    del self._idle_ticks[allocation]
                self._change(b"removeAllocation:", idle)
                if not self._idle_ticks:
                    return


@lru_cache(maxsize=1)
def _heap_residency() -> HeapResidency | None:
    """The process's residency set (Metal has one device), None before macOS 15."""
    buffer = torch.zeros(1, device="mps")
    return HeapResidency.create(buffer.untyped_storage().data_ptr())


def revive_heaps(*tensors: torch.Tensor | None) -> None:
    """Keep each MPS tensor's ``MTLHeap`` resident for the coming dispatch.

    Touches each tensor with a tiny GPU op; a no-op for empty/None tensors.

    torch MPS tensors are sub-allocations of hazard-tracked ``MTLHeap``s, and
    Mojo's Metal backend only declares resources it allocated itself to its
    encoder (``useResource:`` is skipped for foreign addresses), so a Mojo
    kernel referencing an evicted heap silently reads zeros and drops writes.
    Any submitted torch op referencing the buffer re-maps its heap. Heaps are
    revived individually (torch pools small/large allocations on different
    heaps), and the whole pass is skipped when every argument was revived
    < ``_REVIVE_WINDOW_S`` ago -- far inside the ~1-1.5s eviction horizon.
    """
    live = [t for t in tensors if t is not None and t.numel() > 0]
    if not live:
        return
    now = time.monotonic()
    if all(now - _revive_stamp.get(t.data_ptr(), 0.0) < _REVIVE_WINDOW_S for t in live):
        return
    # Batch one touch per dtype group: a single kernel reading one element of
    # every tensor in the group (layout-agnostic 0-d views, no version bumps).
    groups: dict[torch.dtype, list[torch.Tensor]] = {}
    for t in live:
        groups.setdefault(t.dtype, []).append(t[(0,) * t.dim()])
    for group in groups.values():
        torch.stack(group)
    if len(_revive_stamp) > 65536:
        _revive_stamp.clear()
    for t in live:
        _revive_stamp[t.data_ptr()] = now


def pre_launch_sync(device: torch.device, *tensors: torch.Tensor | None) -> None:
    """Make ``tensors`` safe for a Mojo kernel to read/write before the launch.

    Metal: hold each tensor's heap resident (else Mojo may read an evicted heap
    as zeros) and flush torch's command queue so pending torch writes land first.
    This orders torch's work before the Mojo launch, not one Mojo launch before
    the next: see "Metal hazards between Mojo launches" above.
    CUDA: nothing to do -- the kernel is enqueued on torch's own stream (see
    ``stream_address``), so it is already ordered after prior torch ops and
    before later ones; no full device sync is needed.
    """
    if device.type == "mps":
        live = [t for t in tensors if t is not None and t.numel() > 0]
        residency = _heap_residency()
        if residency is None:
            revive_heaps(*live)
        elif live:
            residency.hold(live)
        torch.mps.synchronize()


def prepare_launch(device: torch.device, bufs: tuple[torch.Tensor, ...]) -> tuple:
    """Make ``bufs`` launch-safe and return the address tuple Mojo expects.

    Every GPU entry point takes one ``addrs`` tuple: the raw device address of
    each buffer in order, then torch's stream address as the trailing element.
    (The stream is folded in here rather than passed as its own argument to stay
    under Mojo's ``def_function`` arity cap.)
    """
    if device.type == "cuda":
        # data_ptr() is the device VA; ordering is the stream's job (no sync).
        # The fast path skips a generator and a call: small launches are
        # host-bound, and every ~1us shows.
        return (
            *[t.data_ptr() if t.numel() else 0 for t in bufs],
            stream_address(device),
        )
    addrs = (*(device_address(t) for t in bufs), stream_address(device))
    pre_launch_sync(device, *bufs)
    return addrs
