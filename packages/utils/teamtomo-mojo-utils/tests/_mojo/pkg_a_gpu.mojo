from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from teamtomo_device_session import DeviceSession as _DeviceSession

comptime DeviceSession = _DeviceSession["pkg_a_gpu"]


def device_id(session_obj: PythonObject) raises -> PythonObject:
    return PythonObject(session_obj.downcast_value_ptr[DeviceSession]()[].device_id)


@export
def PyInit_pkg_a_gpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("pkg_a_gpu")
        _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
            DeviceSession.py_init
        ]()
        m.def_function[device_id]("device_id")
        return m.finalize()
    except e:
        abort(String("failed to create pkg_a_gpu: ", e))
