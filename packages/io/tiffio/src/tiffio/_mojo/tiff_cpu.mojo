"""Read and pack the strips of TIFF files (Python module `tiff_cpu`).

Compiled on first use (see `tiffio/_mojo_backend.py`). `read` unpacks a range of
strips, and `pack` packs some, with the GIL released, so that Python threads can run several calls at once
(the module needs only `mojo`, not `max`). The work is done by the Mojo package
`tiffio`, a link to `packages/mojo/tiffio`.
"""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from tiffio.lzw import LZWPacker
from tiffio.strings import BytePtr
from tiffio.pack_deflate import Deflater
from tiffio.strips import LZW, I64Ptr, Packing, Ptr, pack_strips, read_strips


def _read[
    stored: DType
](
    as_float: Bool,
    fd: Int,
    table: I64Ptr,
    first: Int,
    stop: Int,
    packing: Packing,
    into: Int,
) -> Int:
    if as_float:
        return read_strips[stored, DType.float32](
            fd,
            table,
            first,
            stop,
            packing,
            Ptr[DType.float32](unsafe_from_address=into),
        )
    return read_strips[stored, stored](
        fd, table, first, stop, packing, Ptr[stored](unsafe_from_address=into)
    )


def read(a: PythonObject) raises -> PythonObject:
    """Read strips `first` to `stop`: -1, or the first that is damaged.

    a = (stored dtype, to float32?, fd, address of the table, first, stop,
    compression, differences?, swap?, width, address of the output).
    """
    var stored = String(py=a[0])
    var as_float = Bool(py=a[1])
    var fd = Int(py=a[2])
    var table = I64Ptr(unsafe_from_address=Int(py=a[3]))
    var first = Int(py=a[4])
    var stop = Int(py=a[5])
    var packing = Packing(
        Int(py=a[6]), Bool(py=a[7]), Bool(py=a[8]), Int(py=a[9])
    )
    var into = Int(py=a[10])
    var damaged = -1
    var known = True
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    if stored == "uint8":
        damaged = _read[DType.uint8](
            as_float, fd, table, first, stop, packing, into
        )
    elif stored == "int8":
        damaged = _read[DType.int8](
            as_float, fd, table, first, stop, packing, into
        )
    elif stored == "uint16":
        damaged = _read[DType.uint16](
            as_float, fd, table, first, stop, packing, into
        )
    elif stored == "int16":
        damaged = _read[DType.int16](
            as_float, fd, table, first, stop, packing, into
        )
    elif stored == "uint32":
        damaged = _read[DType.uint32](
            as_float, fd, table, first, stop, packing, into
        )
    elif stored == "int32":
        damaged = _read[DType.int32](
            as_float, fd, table, first, stop, packing, into
        )
    elif stored == "float16":
        damaged = _read[DType.float16](
            as_float, fd, table, first, stop, packing, into
        )
    elif stored == "float32":
        damaged = _read[DType.float32](
            as_float, fd, table, first, stop, packing, into
        )
    elif stored == "float64":
        damaged = _read[DType.float64](
            as_float, fd, table, first, stop, packing, into
        )
    else:
        known = False
    py.cpython().PyEval_RestoreThread(gil)
    if not known:
        raise Error("no kernel reads ", stored)
    return PythonObject(damaged)


def pack(a: PythonObject) raises -> PythonObject:
    """Pack strips, one after the other; the bytes of all.

    a = (address of the strips, bytes of all, of each but the last, address of the
    output, which has `most_packed` of each, address of the int64 size of each,
    compression: 5 for LZW, else deflate).
    """
    var source = BytePtr(unsafe_from_address=Int(py=a[0]))
    var size = Int(py=a[1])
    var strip_size = Int(py=a[2])
    var into = BytePtr(unsafe_from_address=Int(py=a[3]))
    var sizes = I64Ptr(unsafe_from_address=Int(py=a[4]))
    var is_lzw = Int(py=a[5]) == LZW
    var at: Int
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    if is_lzw:
        var packer = LZWPacker()
        at = pack_strips(packer, source, size, strip_size, into, sizes)
    else:
        var packer = Deflater()
        at = pack_strips(packer, source, size, strip_size, into, sizes)
    py.cpython().PyEval_RestoreThread(gil)
    return PythonObject(at)


@export
def PyInit_tiff_cpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("tiff_cpu")
        m.def_function[read]("read", docstring="Read a range of strips.")
        m.def_function[pack]("pack", docstring="Pack strips.")
        return m.finalize()
    except e:
        abort(String("failed to create tiff_cpu module: ", e))
