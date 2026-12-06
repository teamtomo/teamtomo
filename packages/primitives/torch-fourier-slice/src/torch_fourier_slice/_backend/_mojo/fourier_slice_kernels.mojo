"""Mojo CPU + GPU kernels for Fourier-space extraction and insertion.

This is the Python entry module of a single extension module. The Fourier-space
math is written **once** and shared by two execution strategies; the
implementation is split into grouped files:

    _common.mojo        types, constants, params structs, geometry/complex helpers
    _gather.mojo        sample + interpolate (extraction)
    _gather_grad.mojo   interpolate + analytical spatial gradient (pose gradients)
    _scatter.mojo       atomic accumulate + splat (insertion)
    _slice_3d.mojo      per-pixel slice ops shared by CPU loops and GPU threads
    _slice_3d_grad.mojo per-pixel slice rotation / shift / magnification / weight gradient ops
    _line_3d.mojo       per-pixel 3D <-> 1D central-line ops
    _line_3d_grad.mojo  per-pixel 3D line direction / shift / weight gradient ops
    _line_2d.mojo       per-pixel 2D <-> 1D central-line ops
    _line_2d_grad.mojo  per-pixel 2D line direction / shift / weight gradient ops
    _device.mojo        GPU kernels + launchers
    fourier_slice_kernels.mojo  (this file) the Python-facing entry points

- **CPU**: the poses are shared between worker threads, as many as the call's
  size and `torch.get_num_threads()` warrant (a small call runs on the calling
  thread alone; see `_cpu_workers`); the scatter accumulates atomically.
- **GPU**: one `DeviceContext` thread per rfft pixel, reading and writing the
  memory behind torch device tensors **in place** -- no host round-trip. The
  Python caller places every buffer (inputs and pre-zeroed outputs) on the
  compute device and passes their raw device addresses in the `addrs` tuple;
  each GPU entry point rebuilds device pointers via `_dptr` and launches. When
  the caller also passes a non-zero stream address (CUDA), the launch is
  enqueued on that stream and ordering is the stream's job; when it is zero
  (Metal), the entry point synchronises its own command queue before returning.
  (The CPU entry points read host memory via `_ptr`.)

Data is exchanged through raw pointers into contiguous tensors viewed as real
(`torch.view_as_real`: complex64 -> trailing dim 2) -- on the host for the CPU
kernels, on the device for the GPU kernels. All shapes/scalars are read once
into a `SliceParams` / `LineParams` value so the hot loops never call back into
Python.

Tensor layouts (C-contiguous, rfft with DC at the origin):
    volume      float32 [bv, d, h, w, 2]        (complex; h = sidelength, w = h//2+1)
    slices      float32 [bv, bp, h, w, 2]       (complex)
    lines       float32 [bv, bp, w, 2]          (complex half-line)
    weights     float32 [bv, bp, h, w]          (real, insertion only)
    rotations   float32 [bv_rot, bp, 3, 3]      (zyx convention)
    directions  float32 [bv_rot, bp, 3]         (zyx unit vectors; lines)
    shifts_2d   float32 [bv_shift_2d, bp, 2]
    shifts_3d   float32 [bv_shift_3d, bp, 3]
"""

from std.atomic import Atomic
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.sys import has_accelerator, num_physical_cores

from max.algorithm import parallelize
from max.gpu.host import DeviceContext

from _common import (
    CUBIC,
    LINEAR,
    _grad_add,
    _line_2d_pose_grad_offsets,
    _line_3d_pose_grad_offsets,
    _slice_3d_pose_grad_offsets,
    InsertSlice3DPoseGradBuffers,
    InsertLine2DPoseGradBuffers,
    InsertLine3DPoseGradBuffers,
    Float32Ptr,
    ExtractSlice3DPoseGradBuffers,
    ExtractLine2DPoseGradBuffers,
    ExtractLine3DPoseGradBuffers,
    LineParams,
    SliceParams,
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
    _ptr,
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
from _line_3d import _extract_line_3d_pixel, _insert_line_3d_pixel
from _line_2d import _extract_line_2d_pixel, _insert_line_2d_pixel
from _line_2d_grad import (
    _insert_line_2d_pose_grad_pixel,
    _extract_line_2d_pose_grad_pixel,
    _insert_line_2d_weight_grad_pixel,
)
from _line_3d_grad import (
    _insert_line_3d_pose_grad_pixel,
    _extract_line_3d_pose_grad_pixel,
    _insert_line_3d_weight_grad_pixel,
)
from _slice_3d import _extract_slice_3d_pixel, _insert_slice_3d_pixel
from _slice_3d_grad import (
    MAG_GRAD_WIDTH,
    POSE_GRAD_LANES,
    _insert_slice_3d_pose_grad_pixel,
    _extract_slice_3d_pose_grad_pixel,
    _insert_slice_3d_weight_grad_pixel,
)


@export
def PyInit_fourier_slice_kernels() abi("C") -> PythonObject:
    # The GPU entry points and `DeviceSession` are registered only when building
    # for an accelerator: instantiating them without one fails the whole build
    # ("Unknown GPU architecture detected"), e.g. on a machine with no GPU.
    try:
        var m = PythonModuleBuilder("fourier_slice_kernels")
        m.def_function[extract_central_slices_rfft_3d](
            "extract_central_slices_rfft_3d",
            docstring="Extract 2D central slices from a 3D volume (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[extract_central_slices_rfft_3d_gpu](
                "extract_central_slices_rfft_3d_gpu",
                docstring="Extract 2D central slices from a 3D volume (GPU).",
            )
        m.def_function[insert_central_slices_rfft_3d](
            "insert_central_slices_rfft_3d",
            docstring="Insert 2D central slices into a 3D volume (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[insert_central_slices_rfft_3d_gpu](
                "insert_central_slices_rfft_3d_gpu",
                docstring="Insert 2D central slices into a 3D volume (GPU).",
            )
        m.def_function[extract_central_lines_rfft_3d](
            "extract_central_lines_rfft_3d",
            docstring="Extract 1D central lines from a 3D volume (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[extract_central_lines_rfft_3d_gpu](
                "extract_central_lines_rfft_3d_gpu",
                docstring="Extract 1D central lines from a 3D volume (GPU).",
            )
        m.def_function[insert_central_lines_rfft_3d](
            "insert_central_lines_rfft_3d",
            docstring="Insert 1D central lines into a 3D volume (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[insert_central_lines_rfft_3d_gpu](
                "insert_central_lines_rfft_3d_gpu",
                docstring="Insert 1D central lines into a 3D volume (GPU).",
            )
        m.def_function[extract_central_lines_rfft_3d_pose_grad](
            "extract_central_lines_rfft_3d_pose_grad",
            docstring="Line-extraction direction/3D-shift gradients (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[extract_central_lines_rfft_3d_pose_grad_gpu](
                "extract_central_lines_rfft_3d_pose_grad_gpu",
                docstring="Line-extraction direction/3D-shift gradients (GPU).",
            )
        m.def_function[insert_central_lines_rfft_3d_pose_grad](
            "insert_central_lines_rfft_3d_pose_grad",
            docstring="Line-insertion direction/3D-shift gradients (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[insert_central_lines_rfft_3d_pose_grad_gpu](
                "insert_central_lines_rfft_3d_pose_grad_gpu",
                docstring="Line-insertion direction/3D-shift gradients (GPU).",
            )
        m.def_function[insert_central_lines_rfft_3d_weight_grad](
            "insert_central_lines_rfft_3d_weight_grad",
            docstring="Line-insertion weight gradients (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[insert_central_lines_rfft_3d_weight_grad_gpu](
                "insert_central_lines_rfft_3d_weight_grad_gpu",
                docstring="Line-insertion weight gradients (GPU).",
            )
        m.def_function[extract_central_lines_rfft_2d](
            "extract_central_lines_rfft_2d",
            docstring="Extract 1D central lines from a 2D image (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[extract_central_lines_rfft_2d_gpu](
                "extract_central_lines_rfft_2d_gpu",
                docstring="Extract 1D central lines from a 2D image (GPU).",
            )
        m.def_function[insert_central_lines_rfft_2d](
            "insert_central_lines_rfft_2d",
            docstring="Insert 1D central lines into a 2D image (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[insert_central_lines_rfft_2d_gpu](
                "insert_central_lines_rfft_2d_gpu",
                docstring="Insert 1D central lines into a 2D image (GPU).",
            )
        m.def_function[extract_central_lines_rfft_2d_pose_grad](
            "extract_central_lines_rfft_2d_pose_grad",
            docstring="2D-line-extraction direction gradients (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[extract_central_lines_rfft_2d_pose_grad_gpu](
                "extract_central_lines_rfft_2d_pose_grad_gpu",
                docstring="2D-line-extraction direction gradients (GPU).",
            )
        m.def_function[insert_central_lines_rfft_2d_pose_grad](
            "insert_central_lines_rfft_2d_pose_grad",
            docstring="2D-line insertion direction gradients (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[insert_central_lines_rfft_2d_pose_grad_gpu](
                "insert_central_lines_rfft_2d_pose_grad_gpu",
                docstring="2D-line insertion direction gradients (GPU).",
            )
        m.def_function[insert_central_lines_rfft_2d_weight_grad](
            "insert_central_lines_rfft_2d_weight_grad",
            docstring="2D-line insertion weight gradients (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[insert_central_lines_rfft_2d_weight_grad_gpu](
                "insert_central_lines_rfft_2d_weight_grad_gpu",
                docstring="2D-line insertion weight gradients (GPU).",
            )
        comptime if has_accelerator():
            _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
                DeviceSession.py_init
            ]()
        m.def_function[extract_central_slices_rfft_3d_pose_grad](
            "extract_central_slices_rfft_3d_pose_grad",
            docstring="Slice-extraction rotation/shift gradients (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[extract_central_slices_rfft_3d_pose_grad_gpu](
                "extract_central_slices_rfft_3d_pose_grad_gpu",
                docstring="Slice-extraction rotation/shift gradients (GPU).",
            )
        m.def_function[insert_central_slices_rfft_3d_pose_grad](
            "insert_central_slices_rfft_3d_pose_grad",
            docstring="Slice-insertion rotation/shift gradients (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[insert_central_slices_rfft_3d_pose_grad_gpu](
                "insert_central_slices_rfft_3d_pose_grad_gpu",
                docstring="Slice-insertion rotation/shift gradients (GPU).",
            )
        m.def_function[insert_central_slices_rfft_3d_weight_grad](
            "insert_central_slices_rfft_3d_weight_grad",
            docstring="Slice-insertion weight gradients (CPU).",
        )
        comptime if has_accelerator():
            m.def_function[insert_central_slices_rfft_3d_weight_grad_gpu](
                "insert_central_slices_rfft_3d_weight_grad_gpu",
                docstring="Slice-insertion weight gradients (GPU).",
            )
        m.def_function[cpu_worker_count](
            "cpu_worker_count",
            docstring="Threads a CPU entry point would share a call between.",
        )
        return m.finalize()
    except e:
        abort(String("failed to create fourier_slice_kernels module: ", e))


# ===========================================================================
# CPU work sharing
# ===========================================================================

comptime CPU_GRAIN = 4096
"""Pixels of work (see `_cpu_workers`) each worker of a CPU call must have.

A trilinear pixel takes 25 to 60 ns on one core (gather to scatter; EPYC 9354),
so this is 0.1 to 0.25 ms of work per worker.
"""

comptime CPU_CUBIC_WORK = 8
"""Work of a cubic-interpolated pixel, in linear ones (4^3 voxels against 2^3)."""

comptime CPU_CHUNKS_PER_WORKER = 8
"""Chunks the units of a shared call are cut into, per worker (see `_run_cpu`)."""


def _cpu_workers(
    params_obj: PythonObject, units: Int, pixels_per_unit: Int, interp: Int
) raises -> Int:
    """Number of workers for a CPU call of `units` units of work.

    A unit (a pose, or a row of one) is what a worker takes whole, and has
    `pixels_per_unit` pixels. The count is the smallest of

    - `KernelParams.num_threads`, the caller's `torch.get_num_threads()`, so
      `torch.set_num_threads` (and the 1 torch sets in its own worker threads)
      governs these kernels like torch's own;
    - the physical cores this process may run on (`num_physical_cores` follows
      its CPU affinity);
    - the units;
    - the pixels of work per `CPU_GRAIN`, a cubic pixel counting as
      `CPU_CUBIC_WORK`: handing work to the pool costs tens of microseconds
      (two workers only beat one from about 40 us of work), so each worker must
      have a multiple of that to do. A small call gets 1 and runs on the
      calling thread alone (see `_run_cpu`).
    """
    var work = units * pixels_per_unit
    if interp == CUBIC:
        work *= CPU_CUBIC_WORK
    var limit = min(Int(py=params_obj.num_threads), num_physical_cores())
    return max(min(limit, min(units, work // CPU_GRAIN)), 1)


def cpu_worker_count(
    params_obj: PythonObject, units: PythonObject, pixels_per_unit: PythonObject
) raises -> PythonObject:
    """`_cpu_workers` for a `KernelParams` (its `num_threads` and `interp`), as
    Python can call it: what the tests of the work sharing check."""
    return PythonObject(
        _cpu_workers(
            params_obj,
            Int(py=units),
            Int(py=pixels_per_unit),
            Int(py=params_obj.interp),
        )
    )


@always_inline
def _run_cpu[func: def(Int) capturing[_] -> None](units: Int, workers: Int):
    """Call `func(0) ... func(units - 1)`, shared between `workers` threads.

    With one worker the loop runs here, on the calling thread, and no other
    thread is woken. `parallelize` wakes one thread of the runtime's pool per
    worker asked for, with or without work for it (a single-pose 16^3 call
    given every core cost 2 ms of CPU time for 0.01 ms of work), and, called
    from Python, leaves the calling thread waiting for them.

    With several, each worker takes the next of `CPU_CHUNKS_PER_WORKER` times
    as many contiguous chunks of units until none is left, rather than one
    fixed share: a worker that is held up (a core shared with another process,
    or with torch's own threads still spinning after the op before this one)
    then does less of the work instead of making the call wait for its share.
    """
    if workers <= 1:
        for unit in range(units):
            func(unit)
        return
    var chunks = min(units, workers * CPU_CHUNKS_PER_WORKER)
    var next_chunk = Atomic[DType.int64](0)

    @parameter
    def take_chunks(worker: Int):
        while True:
            var chunk = Int(next_chunk.fetch_add(1))
            if chunk >= chunks:
                break
            for unit in range(
                chunk * units // chunks, (chunk + 1) * units // chunks
            ):
                func(unit)

    parallelize[take_chunks](workers, workers)


# ===========================================================================
# CPU entry points
#
# Each shares its work between `_cpu_workers` threads (`_run_cpu`). The unit a
# worker takes whole is a pose, or a row of a slice where a pixel's result does
# not depend on which worker computed it (the slice gathers). The scatters and
# the pose gradients keep a pose on one worker: splitting one would change the
# order its sums are added in.
# ===========================================================================


def extract_central_slices_rfft_3d(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Extract central slices on the CPU; writes `proj` (pre-zeroed by the caller).

    bufs   : (rec, rot, shifts_2d, shifts_3d, proj) viewed as real.
    params_obj : a `KernelParams` (read by field name; see `_validation.py`).
    """
    var rec = _ptr(bufs[0])
    var rot = _ptr(bufs[1])
    var shifts_2d = _ptr(bufs[2])
    var shifts_3d = _ptr(bufs[3])
    var proj = _ptr(bufs[4])
    var p = _extract_slice_3d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])

    # A unit of work is one output row, not one pose: every pixel is its own
    # gather and store, so the rows of a pose can go to different workers (one
    # large slice then uses them all) without changing a bit of the result.
    @parameter
    def worker[interp: Int](row: Int):
        var vp = row // p.proj_sidelength
        var y = row % p.proj_sidelength
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        for x in range(p.proj_sidelength_half()):
            _extract_slice_3d_pixel[interp](
                rec, rot, shifts_2d, shifts_3d, proj, i_bv, i_bp, y, x, p
            )

    var rows = bv * p.bp * p.proj_sidelength
    var workers = _cpu_workers(
        params_obj, rows, p.proj_sidelength_half(), p.interp
    )
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](rows, workers)
    else:
        _run_cpu[worker[LINEAR]](rows, workers)
    return PythonObject(0)


def insert_central_slices_rfft_3d(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Insert central slices on the CPU; writes vol (and wvol if weighted), pre-zeroed by caller.

    bufs   : (slices, weights, rot, shifts_2d, shifts_3d, vol, wvol) viewed as
    real; without weights (`params_obj.has_weights == 0`) `weights` and `wvol`
    are not touched and may be any valid buffer.
    params_obj : a `KernelParams` (read by field name; see `_validation.py`).
    """
    var inp = _ptr(bufs[0])
    var weights = _ptr(bufs[1])
    var rot = _ptr(bufs[2])
    var shifts_2d = _ptr(bufs[3])
    var shifts_3d = _ptr(bufs[4])
    var vol = _ptr(bufs[5])
    var wvol = _ptr(bufs[6])
    var p = _insert_slice_3d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        for y in range(p.proj_sidelength):
            for x in range(p.proj_sidelength_half()):
                _insert_slice_3d_pixel[interp](
                    inp,
                    weights,
                    rot,
                    shifts_2d,
                    shifts_3d,
                    vol,
                    wvol,
                    i_bv,
                    i_bp,
                    y,
                    x,
                    p,
                )

    var poses = bv * p.bp
    var workers = _cpu_workers(
        params_obj,
        poses,
        p.proj_sidelength * p.proj_sidelength_half(),
        p.interp,
    )
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


# ===========================================================================
# Central-line CPU entry points (3D <-> 1D; loop over the line's x only)
# ===========================================================================


def extract_central_lines_rfft_3d(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Extract 1D central lines on the CPU; writes `line` (pre-zeroed).

    bufs   : (rec, direction, shifts_3d, line) viewed as real.
    """
    var rec = _ptr(bufs[0])
    var direction = _ptr(bufs[1])
    var shifts_3d = _ptr(bufs[2])
    var line = _ptr(bufs[3])
    var p = _extract_line_3d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        for x in range(lsh):
            _extract_line_3d_pixel[interp](
                rec, direction, shifts_3d, line, i_bv, i_bp, x, p
            )

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


def insert_central_lines_rfft_3d(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Insert 1D central lines into a 3D volume on the CPU (pre-zeroed by caller).

    bufs : (lines, weights, direction, shifts_3d, vol, wvol) viewed as real.
    """
    var inp = _ptr(bufs[0])
    var weights = _ptr(bufs[1])
    var direction = _ptr(bufs[2])
    var shifts_3d = _ptr(bufs[3])
    var vol = _ptr(bufs[4])
    var wvol = _ptr(bufs[5])
    var p = _insert_line_3d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        for x in range(lsh):
            _insert_line_3d_pixel[interp](
                inp, weights, direction, shifts_3d, vol, wvol, i_bv, i_bp, x, p
            )

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


# ===========================================================================
# 2D->1D central-line CPU entry points
# ===========================================================================


def extract_central_lines_rfft_2d(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Extract 1D central lines from 2D images on the CPU (pre-zeroed line).

    bufs   : (img, direction, shifts_2d, line) viewed as real.
    """
    var img = _ptr(bufs[0])
    var direction = _ptr(bufs[1])
    var shifts_2d = _ptr(bufs[2])
    var line = _ptr(bufs[3])
    var p = _extract_line_2d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        for x in range(lsh):
            _extract_line_2d_pixel[interp](
                img, direction, shifts_2d, line, i_bv, i_bp, x, p
            )

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


def insert_central_lines_rfft_2d(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Insert 1D central lines into a 2D image on the CPU (pre-zeroed by caller).

    bufs : (lines, weights, direction, shifts_2d, vol, wvol) viewed as real.
    """
    var inp = _ptr(bufs[0])
    var weights = _ptr(bufs[1])
    var direction = _ptr(bufs[2])
    var shifts_2d = _ptr(bufs[3])
    var vol = _ptr(bufs[4])
    var wvol = _ptr(bufs[5])
    var p = _insert_line_2d_params(bufs, params_obj)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        for x in range(lsh):
            _insert_line_2d_pixel[interp](
                inp, weights, direction, shifts_2d, vol, wvol, i_bv, i_bp, x, p
            )

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


# ===========================================================================
# 2D->1D central-line pose / weight gradient CPU entry points
# ===========================================================================


def extract_central_lines_rfft_2d_pose_grad(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """2D-line-extraction direction gradients on the CPU.

    bufs : (img, direction, shifts_2d, grad_line, grad_dir, grad_shift);
    grad_* pre-zeroed by caller.
    """
    var img = _ptr(bufs[0])
    var direction = _ptr(bufs[1])
    var shifts_2d = _ptr(bufs[2])
    var grad_line = _ptr(bufs[3])
    var grad_dir = _ptr(bufs[4])
    var grad_shift = _ptr(bufs[5])
    var p = _line_2d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        var dbase, sbase = _line_2d_pose_grad_offsets(i_bv, i_bp, p)
        # the pose's sum, added once (see `_grad_add`)
        var pose_sum = SIMD[DType.float32, 4](0)
        for x in range(lsh):
            pose_sum += _extract_line_2d_pose_grad_pixel[interp](
                img, direction, shifts_2d, grad_line, i_bv, i_bp, x, p
            )
        _grad_add(grad_dir, dbase + 0, pose_sum[0], True)
        _grad_add(grad_dir, dbase + 1, pose_sum[1], True)
        if p.has_shifts_2d != 0:
            _grad_add(grad_shift, sbase + 0, pose_sum[2], True)
            _grad_add(grad_shift, sbase + 1, pose_sum[3], True)

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


def insert_central_lines_rfft_2d_pose_grad(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """2D-line insertion direction gradients on the CPU.

    bufs : (grad_img, direction, shifts_2d, lines, grad_dir, grad_shift);
    grad_* pre-zeroed by caller.
    """
    var grad_img = _ptr(bufs[0])
    var direction = _ptr(bufs[1])
    var shifts_2d = _ptr(bufs[2])
    var lines = _ptr(bufs[3])
    var grad_dir = _ptr(bufs[4])
    var grad_shift = _ptr(bufs[5])
    var p = _line_2d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        var dbase, sbase = _line_2d_pose_grad_offsets(i_bv, i_bp, p)
        # the pose's sum, added once (see `_grad_add`)
        var pose_sum = SIMD[DType.float32, 4](0)
        for x in range(lsh):
            pose_sum += _insert_line_2d_pose_grad_pixel[interp](
                grad_img, direction, shifts_2d, lines, i_bv, i_bp, x, p
            )
        _grad_add(grad_dir, dbase + 0, pose_sum[0], True)
        _grad_add(grad_dir, dbase + 1, pose_sum[1], True)
        if p.has_shifts_2d != 0:
            _grad_add(grad_shift, sbase + 0, pose_sum[2], True)
            _grad_add(grad_shift, sbase + 1, pose_sum[3], True)

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


def insert_central_lines_rfft_2d_weight_grad(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """2D-line insertion weight gradients on the CPU.

    bufs : (gwimg, direction, grad_weight); grad_weight pre-zeroed by caller.
    """
    var gwimg = _ptr(bufs[0])
    var direction = _ptr(bufs[1])
    var grad_weight = _ptr(bufs[2])
    var p = _line_2d_grad_params(bufs, params_obj, 1)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        for x in range(lsh):
            _insert_line_2d_weight_grad_pixel[interp](
                gwimg, direction, grad_weight, i_bv, i_bp, x, p
            )

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


# ===========================================================================
# Central-line pose / weight gradient CPU entry points
# ===========================================================================


def extract_central_lines_rfft_3d_pose_grad(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Line-extraction direction/3D-shift gradients on the CPU.

    bufs : (rec, direction, shifts_3d, grad_line, grad_dir, grad_shift_3d);
    grad_* pre-zeroed by the caller.
    """
    var rec = _ptr(bufs[0])
    var direction = _ptr(bufs[1])
    var shifts_3d = _ptr(bufs[2])
    var grad_line = _ptr(bufs[3])
    var grad_dir = _ptr(bufs[4])
    var grad_shift_3d = _ptr(bufs[5])
    var p = _line_3d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        var dbase, s3base = _line_3d_pose_grad_offsets(i_bv, i_bp, p)
        # the pose's sum, added once (see `_grad_add`)
        var pose_sum = SIMD[DType.float32, 8](0)
        for x in range(lsh):
            pose_sum += _extract_line_3d_pose_grad_pixel[interp](
                rec, direction, shifts_3d, grad_line, i_bv, i_bp, x, p
            )
        _grad_add(grad_dir, dbase + 0, pose_sum[0], True)
        _grad_add(grad_dir, dbase + 1, pose_sum[1], True)
        _grad_add(grad_dir, dbase + 2, pose_sum[2], True)
        if p.has_shifts_3d != 0:
            _grad_add(grad_shift_3d, s3base + 0, pose_sum[3], True)
            _grad_add(grad_shift_3d, s3base + 1, pose_sum[4], True)
            _grad_add(grad_shift_3d, s3base + 2, pose_sum[5], True)

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


def insert_central_lines_rfft_3d_pose_grad(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Line-insertion direction/3D-shift gradients on the CPU.

    bufs : (grad_rec, direction, shifts_3d, lines, grad_dir, grad_shift_3d);
    grad_* pre-zeroed by the caller.
    """
    var grad_rec = _ptr(bufs[0])
    var direction = _ptr(bufs[1])
    var shifts_3d = _ptr(bufs[2])
    var lines = _ptr(bufs[3])
    var grad_dir = _ptr(bufs[4])
    var grad_shift_3d = _ptr(bufs[5])
    var p = _line_3d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        var dbase, s3base = _line_3d_pose_grad_offsets(i_bv, i_bp, p)
        # the pose's sum, added once (see `_grad_add`)
        var pose_sum = SIMD[DType.float32, 8](0)
        for x in range(lsh):
            pose_sum += _insert_line_3d_pose_grad_pixel[interp](
                grad_rec, direction, shifts_3d, lines, i_bv, i_bp, x, p
            )
        _grad_add(grad_dir, dbase + 0, pose_sum[0], True)
        _grad_add(grad_dir, dbase + 1, pose_sum[1], True)
        _grad_add(grad_dir, dbase + 2, pose_sum[2], True)
        if p.has_shifts_3d != 0:
            _grad_add(grad_shift_3d, s3base + 0, pose_sum[3], True)
            _grad_add(grad_shift_3d, s3base + 1, pose_sum[4], True)
            _grad_add(grad_shift_3d, s3base + 2, pose_sum[5], True)

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


def insert_central_lines_rfft_3d_weight_grad(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Line-insertion weight gradients on the CPU.

    bufs : (gwvol, direction, grad_weight); grad_weight pre-zeroed by the caller.
    """
    var gwvol = _ptr(bufs[0])
    var direction = _ptr(bufs[1])
    var grad_weight = _ptr(bufs[2])
    var p = _line_3d_grad_params(bufs, params_obj, 1)
    var bv = Int(py=bufs[0].shape[0])
    var lsh = p.proj_sidelength_half()

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        for x in range(lsh):
            _insert_line_3d_weight_grad_pixel[interp](
                gwvol, direction, grad_weight, i_bv, i_bp, x, p
            )

    var poses = bv * p.bp
    var workers = _cpu_workers(params_obj, poses, lsh, p.interp)
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


@always_inline
def _add_slice_3d_pose_grad(
    grad_rot: Float32Ptr,
    grad_shift: Float32Ptr,
    grad_shift_3d: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    pose_sum: SIMD[DType.float32, POSE_GRAD_LANES],
    p: SliceParams,
):
    """Add a pose's summed rotation / shift gradient into its accumulator cells.

    `pose_sum` is the sum over the pose's pixels of `_slice_3d_pose_grad_terms`'
    lanes; the lanes gated by a flag of the call are skipped as they are zero.
    """
    var rbase, sbase, s3base = _slice_3d_pose_grad_offsets(i_bv, i_bp, p)
    _grad_add(grad_rot, rbase + 1, pose_sum[1], True)
    _grad_add(grad_rot, rbase + 2, pose_sum[2], True)
    _grad_add(grad_rot, rbase + 4, pose_sum[4], True)
    _grad_add(grad_rot, rbase + 5, pose_sum[5], True)
    _grad_add(grad_rot, rbase + 7, pose_sum[7], True)
    _grad_add(grad_rot, rbase + 8, pose_sum[8], True)
    if p.ewald_curvature != 0.0:
        _grad_add(grad_rot, rbase + 0, pose_sum[0], True)
        _grad_add(grad_rot, rbase + 3, pose_sum[3], True)
        _grad_add(grad_rot, rbase + 6, pose_sum[6], True)
    if p.has_shifts_2d != 0:
        _grad_add(grad_shift, sbase + 0, pose_sum[9], True)
        _grad_add(grad_shift, sbase + 1, pose_sum[10], True)
    if p.has_shifts_3d != 0:
        _grad_add(grad_shift_3d, s3base + 0, pose_sum[11], True)
        _grad_add(grad_shift_3d, s3base + 1, pose_sum[12], True)
        _grad_add(grad_shift_3d, s3base + 2, pose_sum[13], True)


def extract_central_slices_rfft_3d_pose_grad(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Slice-extraction rotation/shift (and magnification) gradients on the CPU.

    bufs : (rec, rot, shifts_2d, shifts_3d, grad_proj, grad_rot, grad_shift,
    grad_shift_3d, grad_mag); grad_* pre-zeroed. grad_mag is (bv, bp, 5), written
    only with `params_obj.compute_mag_grad`.
    """
    var rec = _ptr(bufs[0])
    var rot = _ptr(bufs[1])
    var shifts_2d = _ptr(bufs[2])
    var shifts_3d = _ptr(bufs[3])
    var grad_proj = _ptr(bufs[4])
    var grad_rot = _ptr(bufs[5])
    var grad_shift = _ptr(bufs[6])
    var grad_shift_3d = _ptr(bufs[7])
    var grad_mag = _ptr(bufs[8])
    var p = _slice_3d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        # the pose's sum, added once (see `_grad_add`)
        var pose_sum = SIMD[DType.float32, POSE_GRAD_LANES](0)
        for y in range(p.proj_sidelength):
            for x in range(p.proj_sidelength_half()):
                pose_sum += _extract_slice_3d_pose_grad_pixel[interp](
                    rec,
                    rot,
                    shifts_2d,
                    shifts_3d,
                    grad_proj,
                    i_bv,
                    i_bp,
                    y,
                    x,
                    p,
                )
        _add_slice_3d_pose_grad(
            grad_rot, grad_shift, grad_shift_3d, i_bv, i_bp, pose_sum, p
        )
        if p.compute_mag_grad != 0:
            var mbase = vp * MAG_GRAD_WIDTH
            _grad_add(grad_mag, mbase + 0, pose_sum[14], True)
            _grad_add(grad_mag, mbase + 1, pose_sum[15], True)
            _grad_add(grad_mag, mbase + 2, pose_sum[16], True)
            _grad_add(grad_mag, mbase + 3, pose_sum[17], True)
            _grad_add(grad_mag, mbase + 4, pose_sum[18], True)

    var poses = bv * p.bp
    var workers = _cpu_workers(
        params_obj,
        poses,
        p.proj_sidelength * p.proj_sidelength_half(),
        p.interp,
    )
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


def insert_central_slices_rfft_3d_pose_grad(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Slice-insertion rotation/shift gradients on the CPU.

    bufs : (grad_rec, rot, shifts_2d, shifts_3d, proj, grad_rot, grad_shift,
    grad_shift_3d); grad_* pre-zeroed.
    """
    var grad_rec = _ptr(bufs[0])
    var rot = _ptr(bufs[1])
    var shifts_2d = _ptr(bufs[2])
    var shifts_3d = _ptr(bufs[3])
    var proj = _ptr(bufs[4])
    var grad_rot = _ptr(bufs[5])
    var grad_shift = _ptr(bufs[6])
    var grad_shift_3d = _ptr(bufs[7])
    var p = _slice_3d_grad_params(bufs, params_obj, 0)
    var bv = Int(py=bufs[0].shape[0])

    @parameter
    def worker[interp: Int](vp: Int):
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        # the pose's sum, added once (see `_grad_add`)
        var pose_sum = SIMD[DType.float32, POSE_GRAD_LANES](0)
        for y in range(p.proj_sidelength):
            for x in range(p.proj_sidelength_half()):
                pose_sum += _insert_slice_3d_pose_grad_pixel[interp](
                    grad_rec,
                    rot,
                    shifts_2d,
                    shifts_3d,
                    proj,
                    i_bv,
                    i_bp,
                    y,
                    x,
                    p,
                )
        _add_slice_3d_pose_grad(
            grad_rot, grad_shift, grad_shift_3d, i_bv, i_bp, pose_sum, p
        )

    var poses = bv * p.bp
    var workers = _cpu_workers(
        params_obj,
        poses,
        p.proj_sidelength * p.proj_sidelength_half(),
        p.interp,
    )
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](poses, workers)
    else:
        _run_cpu[worker[LINEAR]](poses, workers)
    return PythonObject(0)


def insert_central_slices_rfft_3d_weight_grad(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Slice-insertion weight gradients on the CPU.

    bufs : (grad_weight_vol, rot, grad_weight); grad_weight pre-zeroed.
    """
    var gwvol = _ptr(bufs[0])
    var rot = _ptr(bufs[1])
    var grad_weight = _ptr(bufs[2])
    var p = _slice_3d_grad_params(bufs, params_obj, 1)
    var bv = Int(py=bufs[0].shape[0])

    # one unit of work per output row (see `extract_central_slices_rfft_3d`)
    @parameter
    def worker[interp: Int](row: Int):
        var vp = row // p.proj_sidelength
        var y = row % p.proj_sidelength
        var i_bv = vp // p.bp
        var i_bp = vp % p.bp
        for x in range(p.proj_sidelength_half()):
            _insert_slice_3d_weight_grad_pixel[interp](
                gwvol, rot, grad_weight, i_bv, i_bp, y, x, p
            )

    var rows = bv * p.bp * p.proj_sidelength
    var workers = _cpu_workers(
        params_obj, rows, p.proj_sidelength_half(), p.interp
    )
    # runtime interp code -> pick the comptime specialisation once
    if p.interp == CUBIC:
        _run_cpu[worker[CUBIC]](rows, workers)
    else:
        _run_cpu[worker[LINEAR]](rows, workers)
    return PythonObject(0)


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


# ===========================================================================
# SliceParams / LineParams construction from Python args
# ===========================================================================


@always_inline
def _extract_slice_3d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> SliceParams:
    """Params for the slice extraction kernel; bufs = (rec, rot, shifts_2d, shifts_3d, proj).
    """
    return SliceParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[2]),
        proj_sidelength=Int(py=bufs[4].shape[2]),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=Int(py=bufs[2].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=Int(py=params_obj.has_weights),
        friedel_double=Int(py=params_obj.friedel_double),
        skip_redundant=Int(py=params_obj.skip_redundant),
        ewald_curvature=Float32(py=params_obj.ewald_curvature),
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[3].shape[0]),
        mag_yy=Float32(py=params_obj.mag_yy),
        mag_yx=Float32(py=params_obj.mag_yx),
        mag_xy=Float32(py=params_obj.mag_xy),
        mag_xx=Float32(py=params_obj.mag_xx),
        mag_scale=Float32(py=params_obj.mag_scale),
        compute_mag_grad=0,
    )


@always_inline
def _slice_3d_grad_params(
    bufs: PythonObject, params_obj: PythonObject, weight_grad: Int
) raises -> SliceParams:
    """Params for the slice pose/weight gradient kernels.

    Pose grad (weight_grad=0): bufs = (vol, rot, shifts_2d, shifts_3d, pixels,
    grad_rot, grad_shift, grad_shift_3d[, grad_mag]), `vol` the rec / grad_rec
    and `pixels` the projection-shaped cotangent; friedel_double=0 (the Python
    layer symmetrises the Hermitian planes). Weight grad (weight_grad=1): bufs =
    (gwvol, rot, grad_weight); friedel_double=1 (adjoint of the reconstruction
    weight splat), no shifts (a weight has no phase).
    params_obj is a `KernelParams` (read by field name; see `_validation.py`).
    """
    if weight_grad != 0:
        return SliceParams(
            bp=Int(py=bufs[1].shape[1]),
            sidelength=Int(py=bufs[0].shape[2]),
            proj_sidelength=Int(py=bufs[2].shape[2]),
            bv_rot=Int(py=bufs[1].shape[0]),
            bv_shift_2d=1,
            oversampling=Float32(py=params_obj.oversampling),
            radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
            has_shifts_2d=0,
            interp=Int(py=params_obj.interp),
            has_weights=0,
            friedel_double=1,
            skip_redundant=0,
            ewald_curvature=Float32(py=params_obj.ewald_curvature),
            has_shifts_3d=0,
            bv_shift_3d=1,
            mag_yy=Float32(py=params_obj.mag_yy),
            mag_yx=Float32(py=params_obj.mag_yx),
            mag_xy=Float32(py=params_obj.mag_xy),
            mag_xx=Float32(py=params_obj.mag_xx),
            mag_scale=Float32(py=params_obj.mag_scale),
            compute_mag_grad=0,
        )
    return SliceParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[2]),
        proj_sidelength=Int(py=bufs[4].shape[2]),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=Int(py=bufs[2].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        skip_redundant=0,
        ewald_curvature=Float32(py=params_obj.ewald_curvature),
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[3].shape[0]),
        mag_yy=Float32(py=params_obj.mag_yy),
        mag_yx=Float32(py=params_obj.mag_yx),
        mag_xy=Float32(py=params_obj.mag_xy),
        mag_xx=Float32(py=params_obj.mag_xx),
        mag_scale=Float32(py=params_obj.mag_scale),
        compute_mag_grad=Int(py=params_obj.compute_mag_grad),
    )


@always_inline
def _line_2d_grad_params(
    bufs: PythonObject, params_obj: PythonObject, weight_grad: Int
) raises -> LineParams:
    """Params for the 2D line pose/weight gradient kernels.

    Pose grad (weight_grad=0): bufs = (img, direction, shifts_2d, line_pixels,
    grad_dir, grad_shift); friedel_double=0 (Python symmetrises the kx=0 column).
    Weight grad (weight_grad=1): bufs = (gwimg, direction, grad_weight);
    friedel_double=1, no shift.
    """
    if weight_grad != 0:
        return LineParams(
            bp=Int(py=bufs[1].shape[1]),
            sidelength=Int(py=bufs[0].shape[1]),
            proj_sidelength=Int(py=params_obj.line_length),
            bv_rot=Int(py=bufs[1].shape[0]),
            bv_shift_2d=1,
            oversampling=Float32(py=params_obj.oversampling),
            radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
            has_shifts_2d=0,
            interp=Int(py=params_obj.interp),
            has_weights=0,
            friedel_double=1,
            has_shifts_3d=0,
            bv_shift_3d=1,
        )
    return LineParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[1]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=Int(py=bufs[2].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        has_shifts_3d=0,
        bv_shift_3d=1,
    )


@always_inline
def _extract_line_2d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> LineParams:
    """Params for the 2D line extraction kernel; bufs = (img, direction, shifts_2d, line).
    """
    return LineParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[1]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=Int(py=bufs[2].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        has_shifts_3d=0,
        bv_shift_3d=1,
    )


@always_inline
def _insert_line_2d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> LineParams:
    """Params for the 2D line scatter; bufs = (lines, weights, direction, shifts_2d, vol, wvol).

    The shapes of `weights` and `wvol` are not read (see `_insert_slice_3d_params`).
    """
    return LineParams(
        bp=Int(py=bufs[0].shape[1]),
        sidelength=Int(py=bufs[4].shape[1]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[2].shape[0]),
        bv_shift_2d=Int(py=bufs[3].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=Int(py=params_obj.has_weights),
        friedel_double=Int(py=params_obj.friedel_double),
        has_shifts_3d=0,
        bv_shift_3d=1,
    )


@always_inline
def _extract_line_3d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> LineParams:
    """Params for the line extraction kernel; bufs = (rec, direction, shifts_3d, line).

    Directions are `(bv_dir, bp, 3)`; `bv_rot` carries the direction broadcast
    batch `bv_dir`.
    """
    return LineParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[2]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=1,  # unused (a line has no image plane)
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=0,
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[2].shape[0]),
    )


@always_inline
def _insert_line_3d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> LineParams:
    """Params for the line scatter kernel; bufs = (lines, weights, direction, shifts_3d, vol, wvol).

    The shapes of `weights` and `wvol` are not read (see `_insert_slice_3d_params`).
    """
    return LineParams(
        bp=Int(py=bufs[0].shape[1]),
        sidelength=Int(py=bufs[4].shape[2]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[2].shape[0]),
        bv_shift_2d=1,  # unused
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=0,
        interp=Int(py=params_obj.interp),
        has_weights=Int(py=params_obj.has_weights),
        friedel_double=Int(py=params_obj.friedel_double),
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[3].shape[0]),
    )


@always_inline
def _line_3d_grad_params(
    bufs: PythonObject, params_obj: PythonObject, weight_grad: Int
) raises -> LineParams:
    """Params for the line pose/weight gradient kernels.

    Pose grad (weight_grad=0): bufs = (vol, direction, shifts_3d, line_pixels,
    grad_dir, grad_shift_3d); friedel_double=0 (the Python layer symmetrises the
    kx=0 plane). Weight grad (weight_grad=1): bufs = (gwvol, direction,
    grad_weight); friedel_double=1 (adjoint of the reconstruction weight splat).
    """
    if weight_grad != 0:
        return LineParams(
            bp=Int(py=bufs[1].shape[1]),
            sidelength=Int(py=bufs[0].shape[2]),
            proj_sidelength=Int(py=params_obj.line_length),
            bv_rot=Int(py=bufs[1].shape[0]),
            bv_shift_2d=1,
            oversampling=Float32(py=params_obj.oversampling),
            radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
            has_shifts_2d=0,
            interp=Int(py=params_obj.interp),
            has_weights=0,
            friedel_double=1,
            has_shifts_3d=0,
            bv_shift_3d=1,
        )
    return LineParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[2]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=1,
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=0,
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[2].shape[0]),
    )


@always_inline
def _insert_slice_3d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> SliceParams:
    """Params for the slice scatter kernel; bufs = (slices, weights, rot, shifts_2d,
    shifts_3d, vol, wvol). The shapes of `weights` and `wvol` are not read: without
    weights the caller passes placeholders for them.
    """
    return SliceParams(
        bp=Int(py=bufs[0].shape[1]),
        sidelength=Int(py=bufs[5].shape[2]),
        proj_sidelength=Int(py=bufs[0].shape[2]),
        bv_rot=Int(py=bufs[2].shape[0]),
        bv_shift_2d=Int(py=bufs[3].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=Int(py=params_obj.has_weights),
        friedel_double=Int(py=params_obj.friedel_double),
        skip_redundant=Int(py=params_obj.skip_redundant),
        ewald_curvature=Float32(py=params_obj.ewald_curvature),
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[4].shape[0]),
        mag_yy=Float32(py=params_obj.mag_yy),
        mag_yx=Float32(py=params_obj.mag_yx),
        mag_xy=Float32(py=params_obj.mag_xy),
        mag_xx=Float32(py=params_obj.mag_xx),
        mag_scale=Float32(py=params_obj.mag_scale),
        compute_mag_grad=0,
    )
