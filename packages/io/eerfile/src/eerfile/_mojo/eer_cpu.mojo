"""CPU entry points of the EER decoder (Python module `eer_cpu`).

Compiled on first use (see `_mojo_backend/_kernels.py`). The decoding itself
is `eer_decode.mojo`, shared with the GPU module.

`render(addrs, params)` decodes a set of frames into groups and sums each
group, writing `out[g] = sum of the frames of group g`, rendered at the
super-resolution factor of `params`. It runs two parallel passes, without
atomics and without materialising a frame:

1. index: one work item per frame (`index_frame`), which parses the frame and
   records a checkpoint every `band` pixels;
2. render: one work item per (group, band): zero that band of the group's
   output, then decode the band of every frame in the group into it. The band
   (at most a few hundred KiB of output) stays in cache while the group's
   frames are summed into it, and no two items write the same memory.

`addrs` = (data, frames, group_offsets, checkpoints, status, out): raw
addresses of contiguous CPU buffers --
    data           uint8   the compressed frames (padded by >= 8 bytes)
    frames         int64   [n_frames, 2]  byte offset in `data`, byte count
    group_offsets  int64   [n_groups + 1] frames of group g are
                                         frames[group_offsets[g]:group_offsets[g+1]]
    checkpoints    int32   [n_frames, n_bands + 1, 2]  scratch
    status         int64   [n_frames]  per frame: event count, or < 0 on error
    out            [n_groups, height * vsize, width * hsize] of `out_dtype`
Returns the number of frames that failed to decode (their status is < 0); the
output is then incomplete.
"""

from std.math import ceildiv
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.sys import num_physical_cores

from max.algorithm import parallelize

from eer_decode import (
    OUT_F16,
    OUT_F32,
    OUT_I16,
    OUT_I32,
    OUT_U8,
    BytePtr,
    EerParams,
    I64Ptr,
    U32Ptr,
    decode_band,
    index_frame,
    read_params,
    zero_band,
)


@always_inline
def _workers(p: EerParams, items: Int) -> Int:
    """Threads for `items` work items: torch's thread count, physical cores."""
    return max(1, min(Int(p.threads), num_physical_cores(), items))


def _index(
    data: BytePtr, frames: I64Ptr, p: EerParams, cp: U32Ptr, status: I64Ptr
) -> Int:
    """Pass 1 over all frames; returns how many failed."""
    var n = Int(p.n_frames)

    def item(j: Int) {imm data, imm frames, imm p, imm cp, imm status}:
        index_frame(data, frames, j, p, cp, status)

    var workers = _workers(p, n)
    if workers == 1:
        for j in range(n):
            item(j)
    else:
        parallelize(item, n, workers)
    var failed = 0
    for j in range(n):
        if status[unsafe_offset=j] < 0:
            failed += 1
    return failed


def _render[
    superres: Bool, dtype: DType
](
    data: BytePtr,
    frames: I64Ptr,
    goff: I64Ptr,
    p: EerParams,
    cp: U32Ptr,
    out_addr: Int,
):
    """Pass 2: one work item per (group, band)."""
    var n_bands = Int(p.n_bands)
    var n_items = Int(p.n_groups) * n_bands
    var plane = p.plane()
    var zero = p.zero_output != 0
    var out0 = Pointer[Scalar[dtype], UntrackedOrigin[mut=True]](
        unsafe_from_address=out_addr
    )

    def item(
        i: Int,
    ) {
        imm n_bands,
        imm plane,
        imm zero,
        imm out0,
        imm goff,
        imm data,
        imm frames,
        imm p,
        imm cp,
    }:
        var g = i // n_bands
        var k = i - g * n_bands
        var dst = out0.unsafe_offset(g * plane)
        if zero:
            zero_band[dtype](k, p, dst)
        for j in range(
            Int(goff[unsafe_offset=g]), Int(goff[unsafe_offset=g + 1])
        ):
            decode_band[superres, dtype](data, frames, j, k, p, cp, dst)

    var workers = _workers(p, n_items)
    if workers == 1:
        for i in range(n_items):
            item(i)
    else:
        parallelize(item, n_items, workers)


def _render_dtype[
    superres: Bool
](
    data: BytePtr,
    frames: I64Ptr,
    goff: I64Ptr,
    p: EerParams,
    cp: U32Ptr,
    out_addr: Int,
):
    var code = Int(p.out_dtype)
    if code == OUT_U8:
        _render[superres, DType.uint8](data, frames, goff, p, cp, out_addr)
    elif code == OUT_I16:
        _render[superres, DType.int16](data, frames, goff, p, cp, out_addr)
    elif code == OUT_I32:
        _render[superres, DType.int32](data, frames, goff, p, cp, out_addr)
    elif code == OUT_F16:
        _render[superres, DType.float16](data, frames, goff, p, cp, out_addr)
    else:
        _render[superres, DType.float32](data, frames, goff, p, cp, out_addr)


def render(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """Decode, render and group-sum EER frames (see the module docstring)."""
    var p = read_params(params)
    var data = BytePtr(unsafe_from_address=Int(py=addrs[0]))
    var frames = I64Ptr(unsafe_from_address=Int(py=addrs[1]))
    var goff = I64Ptr(unsafe_from_address=Int(py=addrs[2]))
    var cp = U32Ptr(unsafe_from_address=Int(py=addrs[3]))
    var status = I64Ptr(unsafe_from_address=Int(py=addrs[4]))
    var out_addr = Int(py=addrs[5])
    if p.n_frames == 0:
        return PythonObject(0)
    var failed = _index(data, frames, p, cp, status)
    if failed > 0:
        return PythonObject(failed)
    if p.superres():
        _render_dtype[True](data, frames, goff, p, cp, out_addr)
    else:
        _render_dtype[False](data, frames, goff, p, cp, out_addr)
    return PythonObject(0)


def index(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """Pass 1 only: checkpoints and per-frame status (event counts).

    addrs = (data, frames, checkpoints, status). Returns the failed frames.
    """
    var p = read_params(params)
    var data = BytePtr(unsafe_from_address=Int(py=addrs[0]))
    var frames = I64Ptr(unsafe_from_address=Int(py=addrs[1]))
    var cp = U32Ptr(unsafe_from_address=Int(py=addrs[2]))
    var status = I64Ptr(unsafe_from_address=Int(py=addrs[3]))
    if p.n_frames == 0:
        return PythonObject(0)
    return PythonObject(_index(data, frames, p, cp, status))


@export
def PyInit_eer_cpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("eer_cpu")
        m.def_function[render](
            "render",
            docstring="Decode, render and group-sum EER frames (CPU).",
        )
        m.def_function[index](
            "index",
            docstring="Index EER frames: checkpoints, event counts (CPU).",
        )
        return m.finalize()
    except e:
        abort(String("failed to create eer_cpu module: ", e))
