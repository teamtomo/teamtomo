"""Shared types, constants and helpers for the image-interpolation kernels.

Every tensor is indexed in VOXELS: a voxel is one float32 of a real tensor and
one interleaved (re, im) float32 pair of a complex one, `inner` (1 or 2)
scalars wide. A torch tensor's own strides count its elements, so they are
voxel strides as they are, for real and complex tensors alike. A kernel turns a
voxel offset into a scalar one only where it loads or stores, as `offset * W`
(`W` = `inner`, see `_interp.mojo`):

    image        [c, s0, s1, s2]     the spatial axes right-aligned, so that
                                     x is axis 3 whatever `ndim` (the axes in
                                     front have extent 1)
    coordinates  [n, ndim]           float32, ordered like the axes
    samples      [n, c]              read from the image / inserted
    weights      [D_0, ..., D_{ndim-1}]   real, contiguous (insertion only)

The inputs a kernel only reads -- the image it samples, the coordinates, the
values it inserts, the gradient of the samples -- are MAX `TileTensor`s, so a
transposed, sliced, expanded or channels-last input is read in place. What a
kernel may assume of their strides is the TYPE of their layout, one of three
per tensor, and each kernel is compiled for the combination of its launch
(`DENSE`, `UNIT_X`, `STRIDED` below). Outputs the caller allocates -- the
samples, the coordinate and value gradients, the weights -- are contiguous
and arrive as plain pointers (`F32Ptr`). An image that is written (inserted
into, or an image gradient) has the layout of the image its stencil was built
for: see `_interp.mojo`.

The spatial axes are ordered like the tensor: `(z, y, x)` in 3D, `(y, x)` in 2D
and `(x,)` in 1D. `ndim` and the interpolation kind are compile-time parameters
of every kernel (see `_interp.mojo`), so each of the 3 x 3 variants is
specialised with no per-sample branching on either.
"""

from std.atomic import Atomic, Ordering
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer
from std.python import PythonObject
from std.sys import inlined_assembly
from std.sys.info import _is_sm_9x_or_newer

from layout import Coord, Idx, TileTensor
from layout.tile_layout import Layout, TensorLayout, row_major
from teamtomo_cubic import keys_weight, keys_weight_derivative
from teamtomo_pointer import pointer_at

# Raw pointer into a contiguous float32 buffer (a torch tensor, on CPU or GPU).
# Origin erased: it aliases foreign torch memory whose lifetime the Python caller
# manages.
comptime F32Ptr = Pointer[Scalar[DType.float32], UntrackedOrigin[mut=True]]
comptime BLOCK = 256

# Interpolation kinds: compile-time parameters of the kernel chain. The runtime
# `InterpParams.interp` code is read once at the entry-point boundary to select
# the specialisation.
comptime NEAREST = 0
comptime LINEAR = 1
comptime CUBIC = 2

# ---------------------------------------------------------------------------
# Input tensors and their layouts
#
# A launch's layout (`KernelParams.layout`, chosen on the Python side by
# `_mojo_backend/_layouts.py`, the one place that decides how a launch's inputs
# lie) picks the layout type of each input:
#
# DENSE:   every input is contiguous. Row-major layouts over the extents: the
#          innermost stride of each is the compile-time 1 (of the coordinates,
#          both strides are compile-time), the others products of the extents.
#          On CUDA, gathers with runtime strides ran 8% (3D linear) and 13%
#          (2D cubic) slower on contiguous inputs.
# UNIT_X:  the image's x axis steps one voxel, a compile-time 1, so the
#          compiler sees that an axis' taps are adjacent and merges their loads
#          (~20% of a 3D CPU sample); every other stride is a runtime value.
#          The image of an insertion (which it writes) is always DENSE.
# STRIDED: runtime strides everywhere.
#
# Within a launch that is not DENSE, a contiguous input arrives without a
# description, and its layout gets the row-major strides of its extents.
# ---------------------------------------------------------------------------

comptime STRIDED = 0
comptime UNIT_X = 1
comptime DENSE = 2

# a runtime extent or stride (`Int` is not `DevicePassable`)
comptime _I = Int64

comptime DenseImage = type_of(row_major(Coord(_I(0), _I(0), _I(0), _I(0))))
comptime UnitXImage = type_of(
    Layout(
        Coord(_I(0), _I(0), _I(0), _I(0)), Coord(_I(0), _I(0), _I(0), Idx[1])
    )
)
comptime StridedImage = type_of(
    Layout(
        Coord(_I(0), _I(0), _I(0), _I(0)), Coord(_I(0), _I(0), _I(0), _I(0))
    )
)
comptime DenseCoords[ndim: Int] = type_of(row_major(Coord(_I(0), Idx[ndim])))
comptime StridedCoords = type_of(Layout(Coord(_I(0), _I(0)), Coord(_I(0), _I(0))))
comptime DenseSamples = type_of(row_major(Coord(_I(0), _I(0))))
comptime StridedSamples = type_of(
    Layout(Coord(_I(0), _I(0)), Coord(_I(0), _I(0)))
)

# A float32 tensor in torch memory, laid out as `L`.
comptime Tensor[L: TensorLayout] = TileTensor[
    DType.float32, L, UntrackedOrigin[mut=True]
]


@always_inline
def _stride[L: TensorLayout, //, i: Int](t: Tensor[L]) -> Int:
    """Stride of axis `i` of `t`, in voxels: a constant if its layout fixes it."""
    return Int(t.layout.stride[i]())


# Cubic convolution coefficient. torch's `grid_sample(mode="bicubic")` and
# `interpolate(mode="bicubic")` both use A = -0.75 (not Catmull-Rom's -0.5), and
# the torch path of this package is the reference these kernels must match.
comptime CUBIC_A: Float32 = -0.75


@fieldwise_init
struct InterpParams(Copyable, Movable):
    """Scalar kernel parameters, read once at the Python boundary.

    `d0, d1, d2` are the spatial extents in axis order; axes beyond `ndim` are
    1 so `spatial_size()` is valid for any rank. The `need_*` / `has_*` flags
    select which optional outputs a backward kernel produces.
    """

    var ndim: Int
    var interp: Int
    var n: Int
    var c: Int
    var inner: Int
    var d0: Int
    var d1: Int
    var d2: Int
    var has_weights: Int
    var need_grad_image: Int
    var need_grad_coords: Int
    var need_grad_values: Int
    var has_grad_weights: Int
    # GPU only: zero `grad_image` in-kernel before accumulating, so the caller
    # can pass an uninitialised buffer and skip one queue round trip
    var zero_grad_image: Int
    # CPU only: the most threads the launch may use (`torch.get_num_threads()`)
    var threads: Int
    # host only: how the inputs lie (`DENSE`, `UNIT_X`, `STRIDED`), which picks
    # the kernel; a kernel's layout types carry it from there
    var layout: Int

    @always_inline
    def dim(self, a: Int) -> Int:
        """Extent of spatial axis `a` (0-based, in tensor order)."""
        if a == 0:
            return self.d0
        if a == 1:
            return self.d1
        return self.d2

    @always_inline
    def spatial_size(self) -> Int:
        return self.d0 * self.d1 * self.d2

    @always_inline
    def to_device(self, total: Int) -> DeviceParams:
        """Fixed-width form for a single GPU kernel-launch argument."""
        return DeviceParams(
            Int64(total),
            Int64(self.n),
            Int64(self.c),
            Int64(self.inner),
            Int64(self.d0),
            Int64(self.d1),
            Int64(self.d2),
            Int32(self.has_weights),
            Int32(self.need_grad_image),
            Int32(self.need_grad_coords),
            Int32(self.need_grad_values),
            Int32(self.has_grad_weights),
            Int32(self.zero_grad_image),
        )


@fieldwise_init
struct DeviceParams(Copyable, DevicePassable, Movable):
    """`InterpParams` with fixed-width fields for the host->device launch ABI.

    GPU kernel arguments must be `DevicePassable`, which `Int` is not. `ndim`
    and `interp` are omitted: they are the kernel's compile-time parameters.
    """

    comptime device_type = Self

    var total: Int64
    var n: Int64
    var c: Int64
    var inner: Int64
    var d0: Int64
    var d1: Int64
    var d2: Int64
    var has_weights: Int32
    var need_grad_image: Int32
    var need_grad_coords: Int32
    var need_grad_values: Int32
    var has_grad_weights: Int32
    var zero_grad_image: Int32

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "DeviceParams"

    @always_inline
    def to_params(self, ndim: Int, interp: Int) -> InterpParams:
        return InterpParams(
            ndim,
            interp,
            Int(self.n),
            Int(self.c),
            Int(self.inner),
            Int(self.d0),
            Int(self.d1),
            Int(self.d2),
            Int(self.has_weights),
            Int(self.need_grad_image),
            Int(self.need_grad_coords),
            Int(self.need_grad_values),
            Int(self.has_grad_weights),
            Int(self.zero_grad_image),
            1,
            DENSE,  # unused in a kernel
        )


@always_inline
def _read_params(params_obj: PythonObject) raises -> InterpParams:
    """Build `InterpParams` from the Python `KernelParams` NamedTuple (by name)."""
    return InterpParams(
        ndim=Int(py=params_obj.ndim),
        interp=Int(py=params_obj.interp),
        n=Int(py=params_obj.n),
        c=Int(py=params_obj.c),
        inner=Int(py=params_obj.inner),
        d0=Int(py=params_obj.d0),
        d1=Int(py=params_obj.d1),
        d2=Int(py=params_obj.d2),
        has_weights=Int(py=params_obj.has_weights),
        need_grad_image=Int(py=params_obj.need_grad_image),
        need_grad_coords=Int(py=params_obj.need_grad_coords),
        need_grad_values=Int(py=params_obj.need_grad_values),
        has_grad_weights=Int(py=params_obj.has_grad_weights),
        zero_grad_image=Int(py=params_obj.zero_grad_image),
        threads=Int(py=params_obj.threads),
        layout=Int(py=params_obj.layout),
    )


@always_inline
def _ptr(t: PythonObject) raises -> F32Ptr:
    """Typed float32 pointer to a contiguous CPU tensor's buffer."""
    return pointer_at[Scalar[DType.float32]](Int(py=t.data_ptr()))


@always_inline
def _dptr(addr: PythonObject) raises -> F32Ptr:
    """Typed float32 pointer into GPU memory from a raw device virtual address."""
    return pointer_at[Scalar[DType.float32]](Int(py=addr))


# ---------------------------------------------------------------------------
# The input tensors of a launch, from their addresses and `params.strided`
# (Python's `Strided`, read by field name: the voxel strides of each input that
# is not contiguous, None for one that is). A DENSE launch reads no strides.
# ---------------------------------------------------------------------------


def _image_extents(p: InterpParams) -> Coord[_I, _I, _I, _I]:
    """`(c, s0, s1, s2)`: the spatial extents right-aligned (see the docstring)."""
    if p.ndim == 3:
        return Coord(_I(p.c), _I(p.d0), _I(p.d1), _I(p.d2))
    if p.ndim == 2:
        return Coord(_I(p.c), _I(1), _I(p.d0), _I(p.d1))
    return Coord(_I(p.c), _I(1), _I(1), _I(p.d0))


def _strides[rank: Int](arg: PythonObject) raises -> Array[_I, rank]:
    """The `rank` voxel strides `arg` lists."""
    if len(arg) != rank:
        raise Error(String("expected ", rank, " strides, got ", arg))
    var strides = Array[_I, rank](uninitialized=True)
    comptime for a in range(rank):
        strides[a] = _I(Int(py=arg[a]))
    return strides^


def _image_strides(arg: PythonObject, p: InterpParams) raises -> Array[_I, 4]:
    """The image's strides from `arg`, or if None the contiguous ones."""
    if arg:
        return _strides[4](arg)
    var s = Array[_I, 4](uninitialized=True)
    var spatial = p.spatial_size()
    s[0] = _I(spatial)
    s[3] = 1
    if p.ndim == 3:
        s[2] = _I(p.d2)
        s[1] = _I(p.d1 * p.d2)
    elif p.ndim == 2:
        s[2] = _I(p.d1)
        s[1] = _I(spatial)
    else:
        s[2] = _I(spatial)
        s[1] = _I(spatial)
    return s^


def dense_image(ptr: F32Ptr, p: InterpParams) -> Tensor[DenseImage]:
    """A contiguous image at `ptr`."""
    return Tensor[DenseImage](ptr, row_major(_image_extents(p)))


def strided_image(
    ptr: F32Ptr, strided: PythonObject, p: InterpParams
) raises -> Tensor[StridedImage]:
    """The image at `ptr`, laid out as `strided.image` says."""
    var s = _image_strides(strided.image, p)
    return Tensor[StridedImage](
        ptr, Layout(_image_extents(p), Coord(s[0], s[1], s[2], s[3]))
    )


def unit_x_image(
    ptr: F32Ptr, strided: PythonObject, p: InterpParams
) raises -> Tensor[UnitXImage]:
    """`strided_image` for a launch whose image steps one voxel along x."""
    var e = _image_extents(p)
    var s = _image_strides(strided.image, p)
    if s[3] != 1 and e[3].value() != 1:
        raise Error("a UNIT_X launch was given an image whose x stride is not 1")
    return Tensor[UnitXImage](ptr, Layout(e, Coord(s[0], s[1], s[2], Idx[1])))


def dense_coords[
    ndim: Int
](ptr: F32Ptr, p: InterpParams) -> Tensor[DenseCoords[ndim]]:
    """Contiguous `(n, ndim)` coordinates at `ptr`."""
    return Tensor[DenseCoords[ndim]](ptr, row_major(Coord(_I(p.n), Idx[ndim])))


def strided_coords(
    ptr: F32Ptr, strided: PythonObject, p: InterpParams
) raises -> Tensor[StridedCoords]:
    """The `(n, ndim)` coordinates at `ptr`, laid out as `strided.coords` says."""
    var arg = strided.coords
    var s = Array[_I, 2](fill=_I(p.ndim))
    s[1] = 1
    if arg:
        s = _strides[2](arg)
    return Tensor[StridedCoords](
        ptr, Layout(Coord(_I(p.n), _I(p.ndim)), Coord(s[0], s[1]))
    )


def dense_samples(ptr: F32Ptr, p: InterpParams) -> Tensor[DenseSamples]:
    """Contiguous `(n, c)` samples at `ptr`."""
    return Tensor[DenseSamples](ptr, row_major(Coord(_I(p.n), _I(p.c))))


def strided_samples(
    ptr: F32Ptr, strided: PythonObject, p: InterpParams
) raises -> Tensor[StridedSamples]:
    """The `(n, c)` samples at `ptr`, laid out as `strided.samples` says."""
    var arg = strided.samples
    var s = Array[_I, 2](fill=_I(p.c))
    s[1] = 1
    if arg:
        s = _strides[2](arg)
    return Tensor[StridedSamples](
        ptr, Layout(Coord(_I(p.n), _I(p.c)), Coord(s[0], s[1]))
    )


@always_inline
def _atomic_add(p: F32Ptr, offset: Int, v: Float32):
    """Relaxed atomic `p[offset] += v` (lowers to the right CPU / GPU atomic)."""
    _ = Atomic.fetch_add[ordering=Ordering.relaxed](p.unsafe_offset(offset), v)


@always_inline
def _red_add_vector[n: Int](p: F32Ptr, offset: Int, v: SIMD[DType.float32, n]):
    """`p[offset : offset + n] += v` as one relaxed vector reduction.

    NVIDIA sm_90+ only (`red.global.add.v{2,4}.f32`, PTX 8.1), and the address
    must be aligned to `4 * n` bytes. Ada and older have no vector float
    atomics.
    """
    comptime assert n == 2 or n == 4, "red.global.add takes v2 or v4 f32"
    var at = p.unsafe_offset(offset)
    comptime if n == 4:
        inlined_assembly[
            "red.relaxed.gpu.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
            NoneType,
            constraints="l,f,f,f,f,~{memory}",
        ](at, v[0], v[1], v[2], v[3])
    else:
        inlined_assembly[
            "red.relaxed.gpu.global.add.v2.f32 [$0], {$1, $2};",
            NoneType,
            constraints="l,f,f,~{memory}",
        ](at, v[0], v[1])


@always_inline
def _add_vector[
    atomic: Bool, n: Int
](p: F32Ptr, offset: Int, v: SIMD[DType.float32, n]):
    """`p[offset : offset + n] += v`, the address aligned to `4 * n` bytes.

    Atomically (see `_add`): one vector reduction on NVIDIA sm_90+, `n` float
    atomics elsewhere (Ada and older, and Metal, have no vector float atomics).
    """
    comptime if n == 1:
        _add[atomic](p, offset, v[0])
    elif atomic:
        comptime if _is_sm_9x_or_newer():
            _red_add_vector[n](p, offset, v)
        else:
            comptime for k in range(n):
                _atomic_add(p, offset + k, v[k])
    else:
        var at = p.unsafe_offset(offset)
        at.unsafe_store[alignment = 4 * n](
            val=at.unsafe_load[width=n, alignment = 4 * n]() + v
        )


@always_inline
def _add[atomic: Bool](p: F32Ptr, offset: Int, v: Float32):
    """`p[offset] += v`, atomically or not (comptime).

    Scatter kernels accumulate atomically when samples run concurrently on the
    same memory (GPU threads, unpartitioned CPU chunks). The CPU driver instead
    partitions samples so that concurrently running work items write disjoint
    regions, and then uses the plain add: a float `fetch_add` is a CAS loop on
    CPUs and roughly doubles the cost of a scatter under contention.
    """
    comptime if atomic:
        _atomic_add(p, offset, v)
    else:
        p[unsafe_offset=offset] += v


@always_inline
def _cubic_kernel(s: Float32) -> Float32:
    """Cubic convolution weight with coefficient `CUBIC_A`, support |s| < 2."""
    return keys_weight[CUBIC_A](s)


@always_inline
def _cubic_kernel_derivative(s: Float32) -> Float32:
    """d/ds of `_cubic_kernel`."""
    return keys_weight_derivative[CUBIC_A](s)
