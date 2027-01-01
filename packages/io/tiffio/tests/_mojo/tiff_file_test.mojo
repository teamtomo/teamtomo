"""`TIFFFile` of the Mojo package, for the Python tests to compare with tiffio."""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from tiffio import TIFFFile, write_tiff


def describe(path: PythonObject) raises -> PythonObject:
    """(shape, dtype, pixel size or None, orientation, description)."""
    var h = TIFFFile(String(py=path)).header.copy()
    var pixel_size = PythonObject(None)
    if h.pixel_size:
        ref sizes = h.pixel_size.value()
        pixel_size = Python.tuple(sizes[0], sizes[1])
    return Python.tuple(
        Python.tuple(h.n_images, h.height, h.width),
        String(h.dtype),
        pixel_size,
        h.orientation,
        h.description,
    )


def read(path: PythonObject, start: PythonObject) raises -> PythonObject:
    """The images from `start` on, as float32."""
    var images = TIFFFile(String(py=path)).read(Int(py=start))
    var out = Python.import_module("numpy").empty(len(images.data), "float32")
    var into = Pointer[Float32, UntrackedOrigin[mut=True]](
        unsafe_from_address=Int(py=out.ctypes.data)
    )
    for i in range(len(images.data)):
        into[unsafe_offset=i] = images.data[i]
    return out.reshape(images.n_images, images.height, images.width)


def rewrite(
    source: PythonObject, target: PythonObject, compression: PythonObject
) raises -> PythonObject:
    """Write the images of one file to another, as they are stored."""
    var file = TIFFFile(String(py=source))
    var path = String(py=target)
    var method = String(py=compression)
    if file.header.dtype == DType.uint8:
        write_tiff(
            path, file.read[DType.uint8](), compression=method, pixel_size=1.25
        )
    elif file.header.dtype == DType.int16:
        write_tiff(path, file.read[DType.int16](), compression=method)
    else:
        write_tiff(path, file.read(), compression=method, threads=1)
    return PythonObject(None)


@export
def PyInit_tiff_file_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("tiff_file_test")
        m.def_function[describe]("describe")
        m.def_function[read]("read")
        m.def_function[rewrite]("rewrite")
        return m.finalize()
    except e:
        abort(String("failed to create tiff_file_test module: ", e))
