"""CPU entry points of the Mojo Fourier-slice kernels (Python module).

A separate extension module from the GPU one (`fourier_slice_gpu.mojo`), so
that a missing or broken GPU compiler (e.g. no Metal Toolchain) leaves the CPU
kernels usable. The Fourier-space math is written **once** and shared by the two
modules; the implementation is split into grouped files:

    _common.mojo        types, constants, params structs, geometry/complex helpers
    _params.mojo        `SliceParams` / `LineParams` read from the Python args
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
    fourier_slice_cpu.mojo  (this file) the CPU entry points
    fourier_slice_gpu.mojo  the GPU entry points and `DeviceSession`

The poses are shared between worker threads, as many as the call's size and
`torch.get_num_threads()` warrant (a small call runs on the calling thread
alone; see `_cpu_workers`); the scatter accumulates atomically. The entry points
read host memory via `_ptr`.

Data is exchanged through raw pointers into contiguous tensors viewed as real
(`torch.view_as_real`: complex64 -> trailing dim 2). All shapes/scalars are read
once into a `SliceParams` / `LineParams` value so the hot loops never call back
into Python.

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
from std.sys import num_physical_cores

from max.algorithm import parallelize

from _common import (
    CUBIC,
    LINEAR,
    _grad_add,
    _line_2d_pose_grad_offsets,
    _line_3d_pose_grad_offsets,
    _slice_3d_pose_grad_offsets,
    Float32Ptr,
    SliceParams,
    _ptr,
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
def PyInit_fourier_slice_cpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("fourier_slice_cpu")
        m.def_function[extract_central_slices_rfft_3d](
            "extract_central_slices_rfft_3d",
            docstring="Extract 2D central slices from a 3D volume (CPU).",
        )
        m.def_function[insert_central_slices_rfft_3d](
            "insert_central_slices_rfft_3d",
            docstring="Insert 2D central slices into a 3D volume (CPU).",
        )
        m.def_function[extract_central_lines_rfft_3d](
            "extract_central_lines_rfft_3d",
            docstring="Extract 1D central lines from a 3D volume (CPU).",
        )
        m.def_function[insert_central_lines_rfft_3d](
            "insert_central_lines_rfft_3d",
            docstring="Insert 1D central lines into a 3D volume (CPU).",
        )
        m.def_function[extract_central_lines_rfft_3d_pose_grad](
            "extract_central_lines_rfft_3d_pose_grad",
            docstring="Line-extraction direction/3D-shift gradients (CPU).",
        )
        m.def_function[insert_central_lines_rfft_3d_pose_grad](
            "insert_central_lines_rfft_3d_pose_grad",
            docstring="Line-insertion direction/3D-shift gradients (CPU).",
        )
        m.def_function[insert_central_lines_rfft_3d_weight_grad](
            "insert_central_lines_rfft_3d_weight_grad",
            docstring="Line-insertion weight gradients (CPU).",
        )
        m.def_function[extract_central_lines_rfft_2d](
            "extract_central_lines_rfft_2d",
            docstring="Extract 1D central lines from a 2D image (CPU).",
        )
        m.def_function[insert_central_lines_rfft_2d](
            "insert_central_lines_rfft_2d",
            docstring="Insert 1D central lines into a 2D image (CPU).",
        )
        m.def_function[extract_central_lines_rfft_2d_pose_grad](
            "extract_central_lines_rfft_2d_pose_grad",
            docstring="2D-line-extraction direction gradients (CPU).",
        )
        m.def_function[insert_central_lines_rfft_2d_pose_grad](
            "insert_central_lines_rfft_2d_pose_grad",
            docstring="2D-line insertion direction gradients (CPU).",
        )
        m.def_function[insert_central_lines_rfft_2d_weight_grad](
            "insert_central_lines_rfft_2d_weight_grad",
            docstring="2D-line insertion weight gradients (CPU).",
        )
        m.def_function[extract_central_slices_rfft_3d_pose_grad](
            "extract_central_slices_rfft_3d_pose_grad",
            docstring="Slice-extraction rotation/shift gradients (CPU).",
        )
        m.def_function[insert_central_slices_rfft_3d_pose_grad](
            "insert_central_slices_rfft_3d_pose_grad",
            docstring="Slice-insertion rotation/shift gradients (CPU).",
        )
        m.def_function[insert_central_slices_rfft_3d_weight_grad](
            "insert_central_slices_rfft_3d_weight_grad",
            docstring="Slice-insertion weight gradients (CPU).",
        )
        m.def_function[cpu_worker_count](
            "cpu_worker_count",
            docstring="Threads a CPU entry point would share a call between.",
        )
        return m.finalize()
    except e:
        abort(String("failed to create fourier_slice_cpu module: ", e))


# ===========================================================================
# CPU work sharing
# ===========================================================================

# A CPU call shares its units of work -- the rows of a slice extraction, the
# poses of every other entry point -- between workers: `_cpu_workers` decides
# how many, `_run_cpu` how they split the units.

comptime CPU_GRAIN = 4096
"""Pixels of work (see `_cpu_workers`) each worker of a CPU call must have."""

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
      `CPU_CUBIC_WORK`: handing work to the pool costs tens of microseconds,
      so each worker must have a multiple of that to do. A small call gets 1 and runs on the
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
    """`_cpu_workers` for a `KernelParams` (its `num_threads` and `interp`),
    callable from Python."""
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
    worker asked for, with or without work for it, and, called from Python,
    leaves the calling thread waiting for them.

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
