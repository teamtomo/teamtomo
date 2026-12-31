"""The GPU context a TeamTomo package's Mojo GPU entry points launch through.

Imported from a package's GPU root file, which is built with this directory on
the include path (`mojo build -I`, see `teamtomo_mojo_utils.build`), and
specialised on the package's name:

    from teamtomo_device_session import DeviceSession

    comptime Session = DeviceSession["torch_fourier_slice"]

then registered on that package's Python module with
`m.add_type[Session]("DeviceSession").def_py_init[Session.py_init]()`.
Python holds one session per device index (`KernelLoader.device_session` in
`teamtomo_mojo_utils.loader`) and passes the one for the tensors' device into
every GPU entry point.

The `package` parameter is required, and must be unique to the package: Mojo's
Python bindings map each Mojo type to one Python type for the whole process, and
a second extension module binding the same type aborts the process when it is
imported. Each specialisation is a type of its own, so the packages' modules
load side by side, and a session of one package is rejected by another's
entry points.
"""

from std.memory import OpaquePointer
from std.python import PythonObject

from max.gpu.host import DeviceContext, DeviceStream


struct DeviceSession[package: StaticString](Movable, Writable):
    """GPU context holder: one `DeviceContext` per device for all calls.

    Constructing a fresh `DeviceContext` per call leaks the underlying Metal
    command queue; the queues accumulate until Metal's limit is hit and long
    training loops crash after ~1000 steps. Python caches one session per
    device index instead (`DeviceSession(device_id)`) and passes the one for
    the tensors' device: the raw addresses and the stream handle an entry point
    receives are only valid in that device's context.

    Also caches the `DeviceStream` wrapping torch's current CUDA stream (see
    `ensure_stream`): wrapping it per call issues a `cuStreamSynchronize` when
    the wrapper is torn down, which serialises the host with the GPU.
    """

    var ctx: DeviceContext[]
    var device_id: Int
    var stream_addr: Int
    var stream: Optional[DeviceStream[]]

    def write_to(self, mut writer: Some[Writer]):
        writer.write("DeviceSession(device_id=", self.device_id, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("DeviceSession(device_id=", self.device_id, ")")

    def __init__(out self, device_id: Int = 0) raises:
        self.ctx = DeviceContext(device_id=device_id)
        self.device_id = device_id
        self.stream_addr = 0
        self.stream = None

    @staticmethod
    def py_init(
        out self: DeviceSession[Self.package],
        args: PythonObject,
        kwargs: PythonObject,
    ) raises:
        var device_id = 0
        if len(args) > 0:
            device_id = Int(py=args[0])
        self = DeviceSession[Self.package](device_id)

    def ensure_stream(mut self, stream_addr: Int) raises:
        """Make `self.stream` wrap the (non-zero) external stream `stream_addr`.
        """
        if self.stream and self.stream_addr == stream_addr:
            return
        self.stream = self.ctx.create_external_stream(
            OpaquePointer[MutAnyOrigin](unsafe_from_address=stream_addr)
        )
        self.stream_addr = stream_addr
