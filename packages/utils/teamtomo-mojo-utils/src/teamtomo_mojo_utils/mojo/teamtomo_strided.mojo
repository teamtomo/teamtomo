"""A strided view of torch memory: the tensor argument of a Mojo kernel.

Python describes each tensor a kernel reads or writes with
`teamtomo_mojo_utils.strided.strided_arg` -- the device address of its first
element (storage offset included; Metal's `gpuAddress` on MPS), its shape and
its strides in scalars -- and the entry point rebuilds it here with
`StridedTensor[dtype, rank].from_python(arg)`. No copy is made on the way: a
transposed, sliced, stepped, expanded (stride 0) or channels-last tensor is
read where it lies.

A complex tensor arrives as its interleaved (re, im) scalars: one more trailing
axis of extent 2 and stride 1, every other stride doubled. So `rank` counts that
axis, and a kernel can still load a complex element as one 2-wide vector (its
two scalars are always adjacent).

The struct is `DevicePassable` (fixed-width `Int64` fields: `Int` is not), so it
is a kernel argument on CPU, CUDA and Metal alike, and costs a few words per
launch. Shape and strides are SIMD vectors padded to a power of two; the
padding axes have extent 1 and stride 0. The rank is a compile-time parameter,
so `offset` is `rank` multiply-adds.

Performance notes, measured on the image-interpolation kernels:

- The struct is deliberately NOT register-passable: passed by value down a call
  chain of always-inline helpers, its ~140 bytes were copied per sample, and a
  CPU backward kernel ran 5-10x slower. Passed by reference it costs nothing.
- Unpack it once per work item (`t.ptr`, `t.stride(a)` into locals) and index
  plain pointers in the hot loops: a store through another pointer may alias
  the struct's memory, so the compiler reloads its fields after every store.
- A dense axis known at compile time is worth a specialisation: with a stride
  of 1 the compiler sees adjacent taps and merges their loads.

Imported from a package's root file, which is built with this directory on the
include path (`mojo build -I`, see `teamtomo_mojo_utils.build`):

    from teamtomo_strided import StridedTensor

    comptime Image = StridedTensor[DType.float32, 5]
    var img = Image.from_python(args[0])
    var v = img.load[width=2](img.offset(c, z, y, x, 0))
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.python import PythonObject


@always_inline
def _padded_width(rank: Int) -> Int:
    """The smallest power of two >= `rank` (a SIMD width)."""
    var w = 1
    while w < rank:
        w *= 2
    return w


struct StridedTensor[dtype: DType, rank: Int](
    DevicePassable, ImplicitlyCopyable, Movable, Writable
):
    """A pointer with a runtime shape and runtime strides (in scalars).

    The memory is foreign -- owned by the torch tensor the Python caller keeps
    alive for the call -- so the pointer's origin is untracked.
    """

    comptime device_type = Self
    comptime padded_rank = _padded_width(Self.rank)
    comptime Ptr = Pointer[Scalar[Self.dtype], UntrackedOrigin[mut=True]]
    comptime Index = SIMD[DType.int64, Self.padded_rank]

    var ptr: Self.Ptr
    var shape: Self.Index
    var strides: Self.Index

    @always_inline
    def __init__(out self, ptr: Self.Ptr, shape: Self.Index, strides: Self.Index):
        comptime assert Self.rank >= 1, "a StridedTensor has at least one axis"
        self.ptr = ptr
        self.shape = shape
        self.strides = strides

    @staticmethod
    def from_python(arg: PythonObject) raises -> Self:
        """Rebuild the tensor that `strided_arg` described.

        `arg` is the `(address, shape, strides, ...)` tuple of
        `teamtomo_mojo_utils.strided.StridedArg`; its `rank` must be this
        struct's (the Python side pads with extent-1 axes to reach it).
        """
        var shape_obj = arg[1]
        var strides_obj = arg[2]
        if len(shape_obj) != Self.rank or len(strides_obj) != Self.rank:
            raise Error(
                String(
                    "StridedTensor: expected a rank-",
                    Self.rank,
                    " argument, got shape ",
                    shape_obj,
                    " and strides ",
                    strides_obj,
                )
            )
        var shape = Self.Index(1)
        var strides = Self.Index(0)
        comptime for a in range(Self.rank):
            shape[a] = Int64(Int(py=shape_obj[a]))
            strides[a] = Int64(Int(py=strides_obj[a]))
        return Self(Self.Ptr(unsafe_from_address=Int(py=arg[0])), shape, strides)

    @staticmethod
    def contiguous(ptr: Self.Ptr, *extents: Int) -> Self:
        """A contiguous tensor at `ptr`, one extent per axis.

        For a tensor the Python side knows to be contiguous: its address is then
        all it has to hand over, without the cost of describing it.
        """
        var shape = Self.Index(1)
        var strides = Self.Index(0)
        var stride = 1
        comptime for j in range(Self.rank):
            comptime a = Self.rank - 1 - j
            shape[a] = Int64(extents[a])
            strides[a] = Int64(stride)
            stride *= extents[a]
        return Self(ptr, shape, strides)

    # -- shape --------------------------------------------------------------

    @always_inline
    def dim(self, a: Int) -> Int:
        """Extent of axis `a`."""
        return Int(self.shape[a])

    @always_inline
    def stride(self, a: Int) -> Int:
        """Stride of axis `a`, in scalars (0 for an expanded axis)."""
        return Int(self.strides[a])

    @always_inline
    def numel(self) -> Int:
        var n = 1
        comptime for a in range(Self.rank):
            n *= Int(self.shape[a])
        return n

    @always_inline
    def is_contiguous(self) -> Bool:
        """Whether the strides are the dense row-major ones (C order).

        As in torch, an axis of extent 1 may have any stride and an empty tensor
        is contiguous.
        """
        if self.numel() == 0:
            return True
        var expected = 1
        comptime for j in range(Self.rank):
            comptime a = Self.rank - 1 - j
            var d = Int(self.shape[a])
            if d != 1 and Int(self.strides[a]) != expected:
                return False
            expected *= d
        return True

    # -- indexing -----------------------------------------------------------

    # One overload per rank (up to 5), rather than a variadic `*idx`: the
    # offset of a hot loop must lower to `rank` multiply-adds and nothing else.
    @always_inline
    def offset(self, i0: Int) -> Int:
        """Scalar offset of element `(i0, ...)` from `ptr` (one index per axis)."""
        comptime assert Self.rank == 1, "one index per axis"
        return i0 * Int(self.strides[0])

    @always_inline
    def offset(self, i0: Int, i1: Int) -> Int:
        comptime assert Self.rank == 2, "one index per axis"
        return i0 * Int(self.strides[0]) + i1 * Int(self.strides[1])

    @always_inline
    def offset(self, i0: Int, i1: Int, i2: Int) -> Int:
        comptime assert Self.rank == 3, "one index per axis"
        return i0 * Int(self.strides[0]) + i1 * Int(self.strides[1]) + i2 * Int(self.strides[2])

    @always_inline
    def offset(self, i0: Int, i1: Int, i2: Int, i3: Int) -> Int:
        comptime assert Self.rank == 4, "one index per axis"
        return i0 * Int(self.strides[0]) + i1 * Int(self.strides[1]) + i2 * Int(self.strides[2]) + i3 * Int(self.strides[3])

    @always_inline
    def offset(self, i0: Int, i1: Int, i2: Int, i3: Int, i4: Int) -> Int:
        comptime assert Self.rank == 5, "one index per axis"
        return i0 * Int(self.strides[0]) + i1 * Int(self.strides[1]) + i2 * Int(self.strides[2]) + i3 * Int(self.strides[3]) + i4 * Int(self.strides[4])

    @always_inline
    def __getitem__(self, i0: Int) -> Scalar[Self.dtype]:
        return self.ptr[unsafe_offset=self.offset(i0)]

    @always_inline
    def __getitem__(self, i0: Int, i1: Int) -> Scalar[Self.dtype]:
        return self.ptr[unsafe_offset=self.offset(i0, i1)]

    @always_inline
    def __getitem__(self, i0: Int, i1: Int, i2: Int) -> Scalar[Self.dtype]:
        return self.ptr[unsafe_offset=self.offset(i0, i1, i2)]

    @always_inline
    def __getitem__(self, i0: Int, i1: Int, i2: Int, i3: Int) -> Scalar[Self.dtype]:
        return self.ptr[unsafe_offset=self.offset(i0, i1, i2, i3)]

    @always_inline
    def __getitem__(self, i0: Int, i1: Int, i2: Int, i3: Int, i4: Int) -> Scalar[Self.dtype]:
        return self.ptr[unsafe_offset=self.offset(i0, i1, i2, i3, i4)]

    @always_inline
    def load[width: Int = 1](self, offset: Int) -> SIMD[Self.dtype, width]:
        """`width` scalars at `offset`: they must be adjacent (stride 1)."""
        return self.ptr.unsafe_load[width=width](offset=offset)

    @always_inline
    def store(self, offset: Int, val: SIMD[Self.dtype, _]):
        self.ptr.unsafe_store(offset=offset, val=val)

    # -- DevicePassable -----------------------------------------------------

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return String("StridedTensor[", Self.dtype, ", ", Self.rank, "]")

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "StridedTensor[",
            Self.dtype,
            ", ",
            Self.rank,
            "](shape=",
            self.shape,
            ", strides=",
            self.strides,
            ")",
        )
