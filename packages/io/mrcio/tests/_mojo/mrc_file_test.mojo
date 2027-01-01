"""`MRCFile` of the Mojo package, for the Python tests to compare with mrcio."""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from mrcio import MRCArray, MRCFile, write_mrc


def _floats(values: List[Float64]) raises -> PythonObject:
    var out = Python.list()
    for value in values:
        out.append(value)
    return out


def describe(path: PythonObject) raises -> PythonObject:
    """The fields of the header."""
    var h = MRCFile(String(py=path)).header.copy()
    var labels = Python.list()
    for label in h.labels:
        labels.append(label)
    var statistics = Python.tuple(h.minimum, h.maximum, h.mean, h.rms)
    return Python.tuple(
        Python.tuple(h.n_sections, h.height, h.width),
        String(h.dtype()),
        _floats(h.pixel_size),
        _floats(h.origin),
        h.space_group,
        statistics,
        labels,
        h.extended_type,
        h.data_offset(),
    )


def read(path: PythonObject) raises -> PythonObject:
    """The data as float32."""
    var array = MRCFile(String(py=path)).read()
    var out = Python.import_module("numpy").empty(len(array.data), "float32")
    var into = Pointer[Float32, UntrackedOrigin[mut=True]](
        unsafe_from_address=Int(py=out.ctypes.data)
    )
    for i in range(len(array.data)):
        into[unsafe_offset=i] = array.data[i]
    return out.reshape(array.n_sections, array.height, array.width)


def rewrite(source: PythonObject, target: PythonObject) raises -> PythonObject:
    """Write what is read from one file, as float32, to another."""
    var mrc = MRCFile(String(py=source))
    write_mrc(
        String(py=target), mrc.read(), pixel_size=mrc.header.pixel_size[2]
    )
    return PythonObject(None)


@export
def PyInit_mrc_file_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mrc_file_test")
        m.def_function[describe]("describe")
        m.def_function[read]("read")
        m.def_function[rewrite]("rewrite")
        return m.finalize()
    except e:
        abort(String("failed to create mrc_file_test module: ", e))
