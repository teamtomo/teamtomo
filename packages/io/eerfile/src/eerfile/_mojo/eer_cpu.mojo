"""CPU entry points of the EER decoder (Python module `eer_cpu`).

Compiled on first use (see `_mojo_backend/_kernels.py`). The decoding itself
is in the Mojo package `eerfile`, a link to `packages/mojo/eerfile`.

`render(addrs, params)` decodes a set of frames into groups and sums each
group, writing `out[g] = sum of the frames of group g`, rendered at the
super-resolution factor of `params`. It runs two parallel passes, without
atomics and without materialising a frame:

1. index: one work item per few frames (`index_frames`), which parses them and
   records a checkpoint every `band` pixels;
2. render: one work item per (group, band): zero that band of the group's
   output, then decode the band of every frame in the group into it. The band
   (at most a few hundred KiB of output) stays in cache while the group's
   frames are summed into it, and no two items write the same memory. Groups of
   few frames get several bands per item.

Both decode several bitstreams at once on each thread (see its `lanes.mojo`):
an item holds enough of them -- frames, or bands of a frame -- to do so.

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

from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from eer_params import OUT_I16, OUT_I32, OUT_U8, read_params
from eerfile.cpu import index_all, render_all
from eerfile.decode import BytePtr, DecodeParams, I64Ptr, U32Ptr


def _render_dtype[
    superres: Bool
](
    code: Int,
    data: BytePtr,
    frames: I64Ptr,
    goff: I64Ptr,
    p: DecodeParams,
    cp: U32Ptr,
    out_addr: Int,
):
    if code == OUT_U8:
        _render[superres, DType.uint8](data, frames, goff, p, cp, out_addr)
    elif code == OUT_I16:
        _render[superres, DType.int16](data, frames, goff, p, cp, out_addr)
    elif code == OUT_I32:
        _render[superres, DType.int32](data, frames, goff, p, cp, out_addr)
    else:
        _render[superres, DType.float32](data, frames, goff, p, cp, out_addr)


def _render[
    superres: Bool, dtype: DType
](
    data: BytePtr,
    frames: I64Ptr,
    goff: I64Ptr,
    p: DecodeParams,
    cp: U32Ptr,
    out_addr: Int,
):
    var dst = Pointer[Scalar[dtype], UntrackedOrigin[mut=True]](
        unsafe_from_address=out_addr
    )
    render_all[superres, dtype](data, frames, goff, p, cp, dst)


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
    var failed = index_all(data, frames, p, cp, status)
    if failed > 0:
        return PythonObject(failed)
    var dtype = Int(py=params.out_dtype)
    if p.superres():
        _render_dtype[True](dtype, data, frames, goff, p, cp, out_addr)
    else:
        _render_dtype[False](dtype, data, frames, goff, p, cp, out_addr)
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
    return PythonObject(index_all(data, frames, p, cp, status))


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
