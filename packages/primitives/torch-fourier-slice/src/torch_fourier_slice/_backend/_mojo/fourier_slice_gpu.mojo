"""GPU entry points of the Mojo Fourier-slice kernels (Python module).

A separate extension module from the CPU one (`fourier_slice_cpu.mojo`, which
lists the files the implementation is split into), so that a missing or broken
GPU compiler (e.g. no Metal Toolchain) leaves the CPU kernels usable. The
kernels themselves are in `_device.mojo`; the per-pixel math is shared with the
CPU module.

One `DeviceContext` thread per rfft pixel reads and writes the memory behind
torch device tensors **in place** -- no host round-trip. The Python caller
places every buffer (inputs and pre-zeroed outputs) on the compute device and
passes their raw device addresses in the `addrs` tuple; each entry point
rebuilds device pointers via `_dptr` and launches. When the caller also passes a
non-zero stream address (CUDA), the launch is enqueued on that stream and
ordering is the stream's job; when it is zero (Metal), the entry point
synchronises its own command queue before returning.

Tensor layouts are those of the CPU module.
"""

from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from max.gpu.host import DeviceContext

from _common import (
    CUBIC,
    LINEAR,
    InsertSlice3DPoseGradBuffers,
    InsertLine2DPoseGradBuffers,
    InsertLine3DPoseGradBuffers,
    ExtractSlice3DPoseGradBuffers,
    ExtractLine2DPoseGradBuffers,
    ExtractLine3DPoseGradBuffers,
    ExtractSlice3DBuffers,
    ExtractLine2DBuffers,
    ExtractLine3DBuffers,
    InsertSlice3DBuffers,
    InsertLine2DBuffers,
    InsertLine3DBuffers,
    InsertSlice3DWeightGradBuffers,
    InsertLine2DWeightGradBuffers,
    InsertLine3DWeightGradBuffers,
    _dptr,
)
from _device import (
    _launch_insert_line_2d_pose_grad,
    _launch_insert_line_3d_pose_grad,
    _launch_insert_slice_3d_pose_grad,
    _launch_extract_line_2d_pose_grad,
    _launch_extract_line_3d_pose_grad,
    _launch_extract_slice_3d_pose_grad,
    _launch_extract_slice_3d,
    _launch_extract_line_3d,
    _launch_extract_line_2d,
    _launch_insert_slice_3d,
    _launch_insert_line_3d,
    _launch_insert_line_2d,
    _launch_insert_slice_3d_weight_grad,
    _launch_insert_line_2d_weight_grad,
    _launch_insert_line_3d_weight_grad,
)
from _params import (
    _extract_slice_3d_params,
    _slice_3d_grad_params,
    _line_2d_grad_params,
    _extract_line_2d_params,
    _insert_line_2d_params,
    _extract_line_3d_params,
    _insert_line_3d_params,
    _line_3d_grad_params,
    _insert_slice_3d_params,
)


@export
def PyInit_fourier_slice_gpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("fourier_slice_gpu")
        _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
            DeviceSession.py_init
        ]()
        m.def_function[extract_central_slices_rfft_3d_gpu](
            "extract_central_slices_rfft_3d_gpu",
            docstring="Extract 2D central slices from a 3D volume (GPU).",
        )
        m.def_function[insert_central_slices_rfft_3d_gpu](
            "insert_central_slices_rfft_3d_gpu",
            docstring="Insert 2D central slices into a 3D volume (GPU).",
        )
        m.def_function[extract_central_lines_rfft_3d_gpu](
            "extract_central_lines_rfft_3d_gpu",
            docstring="Extract 1D central lines from a 3D volume (GPU).",
        )
        m.def_function[insert_central_lines_rfft_3d_gpu](
            "insert_central_lines_rfft_3d_gpu",
            docstring="Insert 1D central lines into a 3D volume (GPU).",
        )
        m.def_function[extract_central_lines_rfft_3d_pose_grad_gpu](
            "extract_central_lines_rfft_3d_pose_grad_gpu",
            docstring="Line-extraction direction/3D-shift gradients (GPU).",
        )
        m.def_function[insert_central_lines_rfft_3d_pose_grad_gpu](
            "insert_central_lines_rfft_3d_pose_grad_gpu",
            docstring="Line-insertion direction/3D-shift gradients (GPU).",
        )
        m.def_function[insert_central_lines_rfft_3d_weight_grad_gpu](
            "insert_central_lines_rfft_3d_weight_grad_gpu",
            docstring="Line-insertion weight gradients (GPU).",
        )
        m.def_function[extract_central_lines_rfft_2d_gpu](
            "extract_central_lines_rfft_2d_gpu",
            docstring="Extract 1D central lines from a 2D image (GPU).",
        )
        m.def_function[insert_central_lines_rfft_2d_gpu](
            "insert_central_lines_rfft_2d_gpu",
            docstring="Insert 1D central lines into a 2D image (GPU).",
        )
        m.def_function[extract_central_lines_rfft_2d_pose_grad_gpu](
            "extract_central_lines_rfft_2d_pose_grad_gpu",
            docstring="2D-line-extraction direction gradients (GPU).",
        )
        m.def_function[insert_central_lines_rfft_2d_pose_grad_gpu](
            "insert_central_lines_rfft_2d_pose_grad_gpu",
            docstring="2D-line insertion direction gradients (GPU).",
        )
        m.def_function[insert_central_lines_rfft_2d_weight_grad_gpu](
            "insert_central_lines_rfft_2d_weight_grad_gpu",
            docstring="2D-line insertion weight gradients (GPU).",
        )
        m.def_function[extract_central_slices_rfft_3d_pose_grad_gpu](
            "extract_central_slices_rfft_3d_pose_grad_gpu",
            docstring="Slice-extraction rotation/shift gradients (GPU).",
        )
        m.def_function[insert_central_slices_rfft_3d_pose_grad_gpu](
            "insert_central_slices_rfft_3d_pose_grad_gpu",
            docstring="Slice-insertion rotation/shift gradients (GPU).",
        )
        m.def_function[insert_central_slices_rfft_3d_weight_grad_gpu](
            "insert_central_slices_rfft_3d_weight_grad_gpu",
            docstring="Slice-insertion weight gradients (GPU).",
        )
        return m.finalize()
    except e:
        abort(String("failed to create fourier_slice_gpu module: ", e))


# ===========================================================================
# Shared GPU context
# ===========================================================================


struct DeviceSession(Movable, Writable):
    """GPU context holder: one ``DeviceContext`` per device for all calls.

    Constructing a fresh ``DeviceContext`` per kernel call leaks the underlying
    Metal command queue; the queues accumulate until Metal's limit is hit and
    long training loops crash after ~1000 steps. Python holds one cached
    ``DeviceSession`` per device index (``DeviceSession(device_id)``, see
    ``_loader.device_session``) and passes the one for the tensors' device into
    every GPU entry point: the raw addresses and the stream handle it receives
    are only valid in that device's context.
    """

    var ctx: DeviceContext
    var device_id: Int

    def write_to(self, mut writer: Some[Writer]):
        writer.write("DeviceSession(device_id=", self.device_id, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("DeviceSession(device_id=", self.device_id, ")")

    def __init__(out self, device_id: Int = 0) raises:
        self.ctx = DeviceContext(device_id=device_id)
        self.device_id = device_id

    @staticmethod
    def py_init(
        out self: DeviceSession, args: PythonObject, kwargs: PythonObject
    ) raises:
        var device_id = 0
        if len(args) > 0:
            device_id = Int(py=args[0])
        self = DeviceSession(device_id)


@always_inline
def _session_ctx(session_obj: PythonObject) raises -> DeviceContext:
    """Borrow the shared ``DeviceContext`` from a Python ``DeviceSession``."""
    return session_obj.downcast_value_ptr[DeviceSession]()[].ctx


# ===========================================================================
# GPU entry points
# ===========================================================================


def extract_central_slices_rfft_3d_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Extract central slices on the GPU, reading/writing torch device memory directly.

    `addrs_obj` carries the raw device virtual addresses of, in order,
    bufs = (rec, rot, shifts_2d, shifts_3d, proj), then the foreign (torch) GPU stream
    address as the trailing element (0 to enqueue on the context's own stream;
    see `_launch_extract_slice_3d`). The tensor objects are used only for their shapes.
    `proj` is pre-zeroed on the device by the caller (radius-cut pixels stay 0,
    matching the CPU path). We sync the context only on the own-stream path.
    """
    var p = _extract_slice_3d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[5])  # trailing element after 5 buffers

    var ctx = _session_ctx(session_obj)
    var buffers = ExtractSlice3DBuffers(
        rec=_dptr(addrs_obj[0]),
        rot=_dptr(addrs_obj[1]),
        shifts_2d=_dptr(addrs_obj[2]),
        shifts_3d=_dptr(addrs_obj[3]),
        proj=_dptr(addrs_obj[4]),
    )
    if (
        p.interp == CUBIC
    ):  # runtime interp code -> pick the comptime specialisation once
        _launch_extract_slice_3d[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_extract_slice_3d[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()  # own-stream path: writes land before Python reads
    return PythonObject(0)


def insert_central_slices_rfft_3d_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Insert central slices on the GPU, reading/writing torch device memory directly.

    `addrs_obj` holds device VAs for bufs = (slices, weights, rot, shifts_2d,
    shifts_3d, vol, wvol) then the foreign stream address as the trailing
    element (0 for the own-stream path; see `extract_central_slices_rfft_3d_gpu`).
    `vol`/`wvol` are pre-zeroed on the device by the caller (atomic accumulate).
    """
    var p = _insert_slice_3d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[7])  # trailing element after 7 buffers

    var ctx = _session_ctx(session_obj)
    var buffers = InsertSlice3DBuffers(
        inp=_dptr(addrs_obj[0]),
        weights=_dptr(addrs_obj[1]),
        rot=_dptr(addrs_obj[2]),
        shifts_2d=_dptr(addrs_obj[3]),
        shifts_3d=_dptr(addrs_obj[4]),
        vol=_dptr(addrs_obj[5]),
        wvol=_dptr(addrs_obj[6]),
    )
    if (
        p.interp == CUBIC
    ):  # runtime interp code -> pick the comptime specialisation once
        _launch_insert_slice_3d[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_insert_slice_3d[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()  # own-stream path: writes land before Python reads
    return PythonObject(0)


# ===========================================================================
# Central-line GPU entry points (zero-copy)
# ===========================================================================


def extract_central_lines_rfft_3d_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Extract 1D central lines on the GPU, reading/writing torch memory.

    `addrs_obj` carries device VAs of bufs = (rec, direction, shifts_3d, line) then the
    foreign stream address as the trailing element (0 for the own-stream path).
    `line` is pre-zeroed on the device by the caller (radius-cut pixels stay 0).
    """
    var p = _extract_line_3d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[4])  # trailing element after 4 buffers

    var ctx = _session_ctx(session_obj)
    var buffers = ExtractLine3DBuffers(
        rec=_dptr(addrs_obj[0]),
        direction=_dptr(addrs_obj[1]),
        shifts_3d=_dptr(addrs_obj[2]),
        line=_dptr(addrs_obj[3]),
    )
    if (
        p.interp == CUBIC
    ):  # runtime interp code -> pick the comptime specialisation once
        _launch_extract_line_3d[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_extract_line_3d[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()  # own-stream path: writes land before Python reads
    return PythonObject(0)


def insert_central_lines_rfft_3d_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Insert 1D central lines into a 3D volume on the GPU, in place.

    `addrs_obj` holds device VAs for bufs = (lines, weights, direction, shifts_3d,
    vol, wvol) then the foreign stream address as the trailing element (index 6; 0
    for the own-stream path). `vol`/`wvol` are pre-zeroed on the device by caller.
    """
    var p = _insert_line_3d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[6])  # trailing element after 6 buffers

    var ctx = _session_ctx(session_obj)
    var buffers = InsertLine3DBuffers(
        inp=_dptr(addrs_obj[0]),
        weights=_dptr(addrs_obj[1]),
        direction=_dptr(addrs_obj[2]),
        shifts_3d=_dptr(addrs_obj[3]),
        vol=_dptr(addrs_obj[4]),
        wvol=_dptr(addrs_obj[5]),
    )
    if (
        p.interp == CUBIC
    ):  # runtime interp code -> pick the comptime specialisation once
        _launch_insert_line_3d[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_insert_line_3d[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()  # own-stream path: writes land before Python reads
    return PythonObject(0)


def extract_central_lines_rfft_2d_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Extract 1D central lines from 2D images on the GPU (zero-copy).

    `addrs_obj` holds device VAs of bufs = (img, direction, shifts_2d, line) then the
    foreign stream address (index 4). `line` is pre-zeroed by caller.
    """
    var p = _extract_line_2d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[4])

    var ctx = _session_ctx(session_obj)
    var buffers = ExtractLine2DBuffers(
        img=_dptr(addrs_obj[0]),
        direction=_dptr(addrs_obj[1]),
        shifts_2d=_dptr(addrs_obj[2]),
        line=_dptr(addrs_obj[3]),
    )
    if p.interp == CUBIC:
        _launch_extract_line_2d[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_extract_line_2d[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()
    return PythonObject(0)


def insert_central_lines_rfft_2d_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Insert 1D central lines into a 2D image on the GPU (zero-copy).

    `addrs_obj` holds device VAs for bufs = (lines, weights, direction, shifts_2d,
    vol, wvol) then the foreign stream address (index 6). `vol`/`wvol` pre-zeroed.
    """
    var p = _insert_line_2d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[6])

    var ctx = _session_ctx(session_obj)
    var buffers = InsertLine2DBuffers(
        inp=_dptr(addrs_obj[0]),
        weights=_dptr(addrs_obj[1]),
        direction=_dptr(addrs_obj[2]),
        shifts_2d=_dptr(addrs_obj[3]),
        vol=_dptr(addrs_obj[4]),
        wvol=_dptr(addrs_obj[5]),
    )
    if p.interp == CUBIC:
        _launch_insert_line_2d[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_insert_line_2d[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()
    return PythonObject(0)


def extract_central_lines_rfft_2d_pose_grad_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """2D-line-extraction direction gradients on the GPU (zero-copy).

    `addrs_obj`: (img, direction, shifts_2d, grad_line, grad_dir, grad_shift) then
    the foreign stream address (index 6). `grad_*` pre-zeroed by the caller.
    """
    var p = _line_2d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[6])

    var ctx = _session_ctx(session_obj)
    var buffers = ExtractLine2DPoseGradBuffers(
        img=_dptr(addrs_obj[0]),
        direction=_dptr(addrs_obj[1]),
        shifts_2d=_dptr(addrs_obj[2]),
        grad_line=_dptr(addrs_obj[3]),
        grad_dir=_dptr(addrs_obj[4]),
        grad_shift=_dptr(addrs_obj[5]),
    )
    if p.interp == CUBIC:
        _launch_extract_line_2d_pose_grad[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_extract_line_2d_pose_grad[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()
    return PythonObject(0)


def insert_central_lines_rfft_2d_pose_grad_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """2D-line insertion direction gradients on the GPU (zero-copy).

    `addrs_obj`: (grad_img, direction, shifts_2d, lines, grad_dir, grad_shift) then
    the foreign stream address (index 6). `grad_*` pre-zeroed by the caller.
    """
    var p = _line_2d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[6])

    var ctx = _session_ctx(session_obj)
    var buffers = InsertLine2DPoseGradBuffers(
        grad_img=_dptr(addrs_obj[0]),
        direction=_dptr(addrs_obj[1]),
        shifts_2d=_dptr(addrs_obj[2]),
        lines=_dptr(addrs_obj[3]),
        grad_dir=_dptr(addrs_obj[4]),
        grad_shift=_dptr(addrs_obj[5]),
    )
    if p.interp == CUBIC:
        _launch_insert_line_2d_pose_grad[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_insert_line_2d_pose_grad[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()
    return PythonObject(0)


def insert_central_lines_rfft_2d_weight_grad_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """2D-line insertion weight gradients on the GPU (zero-copy).

    `addrs_obj`: (gwimg, direction, grad_weight) then the foreign stream address
    (index 3). `grad_weight` is pre-zeroed by the caller.
    """
    var p = _line_2d_grad_params(bufs, params_obj, 1)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[3])

    var ctx = _session_ctx(session_obj)
    var buffers = InsertLine2DWeightGradBuffers(
        gwimg=_dptr(addrs_obj[0]),
        direction=_dptr(addrs_obj[1]),
        grad_weight=_dptr(addrs_obj[2]),
    )
    if p.interp == CUBIC:
        _launch_insert_line_2d_weight_grad[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_insert_line_2d_weight_grad[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()
    return PythonObject(0)


def extract_central_lines_rfft_3d_pose_grad_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Line-extraction direction/3D-shift gradients on the GPU (zero-copy).

    `addrs_obj` holds device VAs for bufs = (rec, direction, shifts_3d, grad_line,
    grad_dir, grad_shift_3d) then the foreign stream address (index 6). The two
    grad_* outputs are pre-zeroed on the device by the caller.
    """
    var p = _line_3d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[6])

    var ctx = _session_ctx(session_obj)
    var buffers = ExtractLine3DPoseGradBuffers(
        rec=_dptr(addrs_obj[0]),
        direction=_dptr(addrs_obj[1]),
        shifts_3d=_dptr(addrs_obj[2]),
        grad_line=_dptr(addrs_obj[3]),
        grad_dir=_dptr(addrs_obj[4]),
        grad_shift_3d=_dptr(addrs_obj[5]),
    )
    if p.interp == CUBIC:
        _launch_extract_line_3d_pose_grad[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_extract_line_3d_pose_grad[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()
    return PythonObject(0)


def insert_central_lines_rfft_3d_pose_grad_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Line-insertion direction/3D-shift gradients on the GPU (zero-copy).

    `addrs_obj` holds device VAs for bufs = (grad_rec, direction, shifts_3d,
    lines, grad_dir, grad_shift_3d) then the foreign stream address (index 6). The
    two grad_* outputs are pre-zeroed on the device by the caller.
    """
    var p = _line_3d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[6])

    var ctx = _session_ctx(session_obj)
    var buffers = InsertLine3DPoseGradBuffers(
        grad_rec=_dptr(addrs_obj[0]),
        direction=_dptr(addrs_obj[1]),
        shifts_3d=_dptr(addrs_obj[2]),
        lines=_dptr(addrs_obj[3]),
        grad_dir=_dptr(addrs_obj[4]),
        grad_shift_3d=_dptr(addrs_obj[5]),
    )
    if p.interp == CUBIC:
        _launch_insert_line_3d_pose_grad[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_insert_line_3d_pose_grad[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()
    return PythonObject(0)


def insert_central_lines_rfft_3d_weight_grad_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Line-insertion weight gradients on the GPU (zero-copy).

    `addrs_obj` holds device VAs for bufs = (gwvol, direction, grad_weight) then
    the foreign stream address (index 3). `grad_weight` is pre-zeroed by caller.
    """
    var p = _line_3d_grad_params(bufs, params_obj, 1)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[3])

    var ctx = _session_ctx(session_obj)
    var buffers = InsertLine3DWeightGradBuffers(
        gwvol=_dptr(addrs_obj[0]),
        direction=_dptr(addrs_obj[1]),
        grad_weight=_dptr(addrs_obj[2]),
    )
    if p.interp == CUBIC:
        _launch_insert_line_3d_weight_grad[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_insert_line_3d_weight_grad[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()
    return PythonObject(0)


def extract_central_slices_rfft_3d_pose_grad_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Slice-extraction rotation/shift (and magnification) gradients on the GPU.

    Zero-copy: `addrs_obj` holds device VAs for bufs = (rec, rot, shifts_2d,
    shifts_3d, grad_proj, grad_rot, grad_shift, grad_shift_3d, grad_mag) then the
    foreign stream address as the trailing element (0 for the own-stream path).
    The grad_* outputs are pre-zeroed on the device by the caller (atomic
    accumulate); grad_mag is (bv, bp, 5), written only with `params_obj.compute_mag_grad`.
    """
    var p = _slice_3d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[9])  # trailing element after 9 buffers

    var ctx = _session_ctx(session_obj)
    var buffers = ExtractSlice3DPoseGradBuffers(
        rec=_dptr(addrs_obj[0]),
        rot=_dptr(addrs_obj[1]),
        shifts_2d=_dptr(addrs_obj[2]),
        shifts_3d=_dptr(addrs_obj[3]),
        grad_proj=_dptr(addrs_obj[4]),
        grad_rot=_dptr(addrs_obj[5]),
        grad_shift=_dptr(addrs_obj[6]),
        grad_shift_3d=_dptr(addrs_obj[7]),
        grad_mag=_dptr(addrs_obj[8]),
    )
    if (
        p.interp == CUBIC
    ):  # runtime interp code -> pick the comptime specialisation once
        _launch_extract_slice_3d_pose_grad[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_extract_slice_3d_pose_grad[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()  # own-stream path: writes land before Python reads
    return PythonObject(0)


def insert_central_slices_rfft_3d_pose_grad_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Slice-insertion rotation/shift gradients on the GPU (zero-copy).

    `addrs_obj` holds device VAs for bufs = (grad_rec, rot, shifts_2d,
    shifts_3d, proj, grad_rot, grad_shift, grad_shift_3d) then the foreign
    stream address as the trailing element (0 for the own-stream path). The
    three grad_* outputs are pre-zeroed on the device by the caller (atomic
    accumulate).
    """
    var p = _slice_3d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[8])  # trailing element after 8 buffers

    var ctx = _session_ctx(session_obj)
    var buffers = InsertSlice3DPoseGradBuffers(
        grad_rec=_dptr(addrs_obj[0]),
        rot=_dptr(addrs_obj[1]),
        shifts_2d=_dptr(addrs_obj[2]),
        shifts_3d=_dptr(addrs_obj[3]),
        proj=_dptr(addrs_obj[4]),
        grad_rot=_dptr(addrs_obj[5]),
        grad_shift=_dptr(addrs_obj[6]),
        grad_shift_3d=_dptr(addrs_obj[7]),
    )
    if (
        p.interp == CUBIC
    ):  # runtime interp code -> pick the comptime specialisation once
        _launch_insert_slice_3d_pose_grad[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_insert_slice_3d_pose_grad[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()  # own-stream path: writes land before Python reads
    return PythonObject(0)


def insert_central_slices_rfft_3d_weight_grad_gpu(
    session_obj: PythonObject,
    bufs: PythonObject,
    params_obj: PythonObject,
    addrs_obj: PythonObject,
) raises -> PythonObject:
    """Slice-insertion weight gradients on the GPU (zero-copy).

    `addrs_obj` holds device VAs for bufs = (gwvol, rot, grad_weight) then the
    foreign stream address as the trailing element (index 3; 0 for the
    own-stream path). `grad_weight` is pre-zeroed on the device by the caller.
    """
    var p = _slice_3d_grad_params(bufs, params_obj, 1)
    var bv = Int(py=bufs[0].shape[0])
    var total = bv * p.bp * p.proj_sidelength * p.proj_sidelength_half()
    var stream_addr = Int(py=addrs_obj[3])  # trailing element after 3 buffers

    var ctx = _session_ctx(session_obj)
    var buffers = InsertSlice3DWeightGradBuffers(
        gwvol=_dptr(addrs_obj[0]),
        rot=_dptr(addrs_obj[1]),
        grad_weight=_dptr(addrs_obj[2]),
    )
    if (
        p.interp == CUBIC
    ):  # runtime interp code -> pick the comptime specialisation once
        _launch_insert_slice_3d_weight_grad[CUBIC](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    else:
        _launch_insert_slice_3d_weight_grad[LINEAR](
            ctx, buffers=buffers, total=total, p=p, stream_addr=stream_addr
        )
    if stream_addr == 0:
        ctx.synchronize()  # own-stream path: writes land before Python reads
    return PythonObject(0)
