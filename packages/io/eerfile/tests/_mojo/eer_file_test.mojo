"""`EERFile` of the Mojo package, for the Python tests to compare with tifffile."""

from std.memory import unsafe_memcpy
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from max.gpu.host import DeviceContext

from eerfile import EERFile, ImageStack


def describe(
    path: PythonObject, in_memory: PythonObject
) raises -> PythonObject:
    """(frames, height, width, orientation, max super-resolution, metadata)."""
    var movie = EERFile(String(py=path), in_memory=Bool(py=in_memory))
    var metadata = Python.dict()
    for item in movie.header.metadata.items():
        metadata[item.key] = item.value
    return Python.tuple(
        movie.n_frames(),
        movie.height(),
        movie.width(),
        movie.orientation(),
        movie.max_super_resolution(),
        metadata,
    )


def render(
    path: PythonObject, options: PythonObject, into: PythonObject
) raises -> PythonObject:
    """Render to the int32 array at address `into[0]`, of `into[1]` items.

    options = (in memory, on the GPU, frames per group, super-resolution).
    """
    var movie = EERFile(String(py=path), in_memory=Bool(py=options[0]))
    var frames_per_group = Int(py=options[2])
    var factor = Int(py=options[3])
    var images: ImageStack[DType.int32]
    if Bool(py=options[1]):
        images = movie.render[DType.int32](
            DeviceContext(), frames_per_group, super_resolution=factor
        ).to_host()
    else:
        images = movie.render[DType.int32](
            frames_per_group, super_resolution=factor
        )
    if len(images.data) != Int(py=into[1]):
        raise Error("rendered ", len(images.data), " pixels")
    unsafe_memcpy(
        dest=Pointer[Int32, UntrackedOrigin[mut=True]](
            unsafe_from_address=Int(py=into[0])
        ),
        src=images.data.unsafe_ptr(),
        count=len(images.data),
    )
    return PythonObject(None)


@export
def PyInit_eer_file_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("eer_file_test")
        m.def_function[describe]("describe")
        m.def_function[render]("render")
        return m.finalize()
    except e:
        abort(String("failed to create eer_file_test module: ", e))
