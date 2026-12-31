"""`DMFile` of the Mojo package, for the Python tests to compare with dmfile."""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from dmfile import ArrayInFile, DMFile


def describe(path: PythonObject) raises -> PythonObject:
    """(version, [(name, shape, pixel size, units, thumbnail?)], {tag: value})."""
    var dm = DMFile(String(py=path))
    var images = Python.list()
    for image in dm.images:
        var shape = Python.list()
        var pixel_size = Python.list()
        var units = Python.list()
        for i in range(len(image.shape)):
            shape.append(image.shape[i])
            pixel_size.append(image.pixel_size[i])
            units.append(image.units[i])
        images.append(
            Python.tuple(image.name, shape, pixel_size, units, image.is_thumbnail)
        )
    var tags = Python.dict()
    for item in dm.tags.values.items():
        ref value = item.value
        if value.isa[Int]():
            tags[item.key] = value[Int]
        elif value.isa[Float64]():
            tags[item.key] = value[Float64]
        elif value.isa[String]():
            tags[item.key] = value[String]
        else:
            ref array = value[ArrayInFile]
            tags[item.key] = Python.tuple(array.offset, array.size)
    return Python.tuple(dm.version, images, tags)


def read(path: PythonObject) raises -> PythonObject:
    """(shape, the bytes of the image as float32)."""
    var array = DMFile(String(py=path)).read()
    var np = Python.import_module("numpy")
    var out = np.empty(len(array.data), "float32")
    var into = Pointer[Float32, UntrackedOrigin[mut=True]](
        unsafe_from_address=Int(py=out.ctypes.data)
    )
    for i in range(len(array.data)):
        into[unsafe_offset=i] = array.data[i]
    return out.reshape(array.n_images, array.height, array.width)


@export
def PyInit_dm_file_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("dm_file_test")
        m.def_function[describe]("describe")
        m.def_function[read]("read")
        return m.finalize()
    except e:
        abort(String("failed to create dm_file_test module: ", e))
