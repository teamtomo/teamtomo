"""Read and write the values of MRC files (Python module `mrc_cpu`).

Compiled on first use (see `mrcio/_mojo_backend.py`). Each entry point moves one
range of values with the GIL released, so that Python threads can run several
calls at once (the module needs only `mojo`, not `max`). The work is done by the
Mojo package `mrcio`, a link to `packages/mojo/mrcio`.
"""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from mrcio.arrays import Ptr, Statistics, read_values, write_values


def _read[
    stored: DType
](
    as_float: Bool, fd: Int, offset: Int, count: Int, swap: Bool, into: Int
) -> Bool:
    if as_float:
        return read_values[stored, DType.float32](
            fd,
            offset,
            count,
            swap,
            Ptr[DType.float32](unsafe_from_address=into),
        )
    return read_values[stored, stored](
        fd, offset, count, swap, Ptr[stored](unsafe_from_address=into)
    )


def read(a: PythonObject) raises -> PythonObject:
    """Read a range of values; whether they were all there.

    a = (stored dtype, to float32?, fd, offset, count, swap?, address).
    """
    var stored = String(py=a[0])
    var as_float = Bool(py=a[1])
    var fd = Int(py=a[2])
    var offset = Int(py=a[3])
    var count = Int(py=a[4])
    var swap = Bool(py=a[5])
    var into = Int(py=a[6])
    var complete = False
    var known = True
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    if stored == "int8":
        complete = _read[DType.int8](as_float, fd, offset, count, swap, into)
    elif stored == "uint8":
        complete = _read[DType.uint8](as_float, fd, offset, count, swap, into)
    elif stored == "int16":
        complete = _read[DType.int16](as_float, fd, offset, count, swap, into)
    elif stored == "uint16":
        complete = _read[DType.uint16](as_float, fd, offset, count, swap, into)
    elif stored == "float16":
        complete = _read[DType.float16](as_float, fd, offset, count, swap, into)
    elif stored == "float32":
        complete = _read[DType.float32](as_float, fd, offset, count, swap, into)
    else:
        known = False
    py.cpython().PyEval_RestoreThread(gil)
    if not known:
        raise Error("no kernel reads ", stored)
    return PythonObject(complete)


def write(a: PythonObject) raises -> PythonObject:
    """Write a range of values; (whether it worked, min, max, sum, squares).

    a = (dtype, fd, offset, count, address, centre).
    """
    var dtype = String(py=a[0])
    var fd = Int(py=a[1])
    var offset = Int(py=a[2])
    var count = Int(py=a[3])
    var source = Int(py=a[4])
    var centre = Float64(py=a[5])
    var result = (False, Statistics())
    var known = True
    var py = Python()
    var gil = py.cpython().PyEval_SaveThread()  # no Python calls until restored
    if dtype == "int8":
        result = _write[DType.int8](fd, offset, count, source, centre)
    elif dtype == "int16":
        result = _write[DType.int16](fd, offset, count, source, centre)
    elif dtype == "uint16":
        result = _write[DType.uint16](fd, offset, count, source, centre)
    elif dtype == "float16":
        result = _write[DType.float16](fd, offset, count, source, centre)
    elif dtype == "float32":
        result = _write[DType.float32](fd, offset, count, source, centre)
    else:
        known = False
    py.cpython().PyEval_RestoreThread(gil)
    if not known:
        raise Error("no kernel writes ", dtype)
    ref s = result[1]
    return Python.tuple(result[0], s.minimum, s.maximum, s.sum, s.squares)


def _write[
    dtype: DType
](fd: Int, offset: Int, count: Int, source: Int, centre: Float64) -> Tuple[
    Bool, Statistics
]:
    return write_values[dtype](
        fd, offset, count, Ptr[dtype](unsafe_from_address=source), centre
    )


@export
def PyInit_mrc_cpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mrc_cpu")
        m.def_function[read]("read", docstring="Read a range of values.")
        m.def_function[write](
            "write", docstring="Write a range of values; their statistics."
        )
        return m.finalize()
    except e:
        abort(String("failed to create mrc_cpu module: ", e))
