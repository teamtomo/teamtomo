"""Read the values of DM files (Python module `dm_cpu`).

Compiled on first use (see `dmfile/_mojo_backend.py`). `read` moves one
range of values with the GIL released, so that Python threads can run several
calls at once (the module needs only `mojo`, not `max`). The work is done by the
Mojo package `dmfile`, a link to `packages/mojo/dmfile`.
"""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from dmfile.arrays import Ptr, read_values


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


@export
def PyInit_dm_cpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("dm_cpu")
        m.def_function[read]("read", docstring="Read a range of values.")
        return m.finalize()
    except e:
        abort(String("failed to create dm_cpu module: ", e))
