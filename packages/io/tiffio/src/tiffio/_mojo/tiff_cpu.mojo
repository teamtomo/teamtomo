"""Read and pack the strips of TIFF files (Python module `tiff_cpu`).

Compiled on first use (see `tiffio/_mojo_backend.py`). `read` unpacks a range of
strips, and `pack` packs some, with the GIL released, so that Python threads can run several calls at once
(the module needs only `mojo`, not `max`). The work is done by the Mojo package
`tiffio`, a link to `packages/mojo/tiffio`.
"""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from tiffio.lzw import (
    LZWPacker,
    measure_pieces,
    piece_bits,
    unpack_pieces,
)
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
    memory: Int,
) -> Int:
    if as_float:
        return read_strips[stored, DType.float32](
            fd,
            table,
            first,
            stop,
            packing,
            Ptr[DType.float32](unsafe_from_address=into),
            memory,
        )
    return read_strips[stored, stored](
        fd,
        table,
        first,
        stop,
        packing,
        Ptr[stored](unsafe_from_address=into),
        memory,
    )


def read(a: PythonObject) raises -> PythonObject:
    """Read strips `first` to `stop`: -1, or the first that is damaged.

    a = (stored dtype, to float32?, fd, address of the table, first, stop,
    compression, differences?, swap?, width, address of the output, 0 or the address
    of the strips if they are in memory).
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
    var memory = Int(py=a[11])
    var damaged = -1
    var known = True
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    if stored == "uint8":
        damaged = _read[DType.uint8](
            as_float, fd, table, first, stop, packing, into, memory
        )
    elif stored == "int8":
        damaged = _read[DType.int8](
            as_float, fd, table, first, stop, packing, into, memory
        )
    elif stored == "uint16":
        damaged = _read[DType.uint16](
            as_float, fd, table, first, stop, packing, into, memory
        )
    elif stored == "int16":
        damaged = _read[DType.int16](
            as_float, fd, table, first, stop, packing, into, memory
        )
    elif stored == "uint32":
        damaged = _read[DType.uint32](
            as_float, fd, table, first, stop, packing, into, memory
        )
    elif stored == "int32":
        damaged = _read[DType.int32](
            as_float, fd, table, first, stop, packing, into, memory
        )
    elif stored == "float16":
        damaged = _read[DType.float16](
            as_float, fd, table, first, stop, packing, into, memory
        )
    elif stored == "float32":
        damaged = _read[DType.float32](
            as_float, fd, table, first, stop, packing, into, memory
        )
    elif stored == "float64":
        damaged = _read[DType.float64](
            as_float, fd, table, first, stop, packing, into, memory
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


def lzw_piece_bits(a: PythonObject) raises -> PythonObject:
    """The bits of each piece of a strip, or 0 if it has no equal ones.

    a = (address of the strip, its bytes).
    """
    var source = BytePtr(unsafe_from_address=Int(py=a[0]))
    return PythonObject(piece_bits(source, Int(py=a[1])))


def lzw_measure(a: PythonObject) raises -> PythonObject:
    """Measure pieces `first` to `stop`; whether they are where they should be.

    a = (address of the strip, its bytes, bits of a piece, first, stop, address of
    the int64 size of each piece).
    """
    var source = BytePtr(unsafe_from_address=Int(py=a[0]))
    var size = Int(py=a[1])
    var bits = Int(py=a[2])
    var first = Int(py=a[3])
    var stop = Int(py=a[4])
    var sizes = I64Ptr(unsafe_from_address=Int(py=a[5]))
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    var is_good = measure_pieces(source, size, bits, first, stop, sizes)
    py.cpython().PyEval_RestoreThread(gil)
    return PythonObject(is_good)


def lzw_unpack(a: PythonObject) raises -> PythonObject:
    """Unpack pieces `first` to `stop`; whether they are whole.

    a = (address of the strip, its bytes, bits of a piece, first, stop, address of
    the int64 place of each piece and of the end, address of the output).
    """
    var source = BytePtr(unsafe_from_address=Int(py=a[0]))
    var size = Int(py=a[1])
    var bits = Int(py=a[2])
    var first = Int(py=a[3])
    var stop = Int(py=a[4])
    var places = I64Ptr(unsafe_from_address=Int(py=a[5]))
    var into = BytePtr(unsafe_from_address=Int(py=a[6]))
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    var is_good = unpack_pieces(source, size, bits, first, stop, places, into)
    py.cpython().PyEval_RestoreThread(gil)
    return PythonObject(is_good)


@export
def PyInit_tiff_cpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("tiff_cpu")
        m.def_function[read]("read", docstring="Read a range of strips.")
        m.def_function[pack]("pack", docstring="Pack strips.")
        m.def_function[lzw_piece_bits](
            "lzw_piece_bits", docstring="The bits of each piece of a strip."
        )
        m.def_function[lzw_measure](
            "lzw_measure", docstring="Measure a range of pieces."
        )
        m.def_function[lzw_unpack](
            "lzw_unpack", docstring="Unpack a range of pieces."
        )
        return m.finalize()
    except e:
        abort(String("failed to create tiff_cpu module: ", e))
