"""Shared types, constants, and small helpers for the Fourier-slice kernels.

Naming: volume spatial axes are (d, h, w) with sample coordinates (z, y, x);
the cube edge is `sidelength` (= h, = d) and `sidelength_half = w` is the rfft
width. `bv` is the batch of volumes, `bp` the batch of projections.
"""

from std.atomic import Atomic, Ordering
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from max.gpu import WARP_SIZE, lane_id
from max.gpu.primitives.warp import shuffle_idx, sum as _warp_sum
from std.python import PythonObject
from std.sys import is_amd_gpu, is_apple_gpu, is_nvidia_gpu

from layout import Coord, TensorLayout, TileTensor

comptime C2 = SIMD[DType.float32, 2]  # a complex value as (re, im)
comptime C6 = SIMD[
    DType.float32, 8
]  # value + 2 spatial gradients, each (re, im) -- 2D interp-with-grad;
# padded to 8 lanes (SIMD widths must be a power of two), lanes 6-7 unused
comptime C8 = SIMD[
    DType.float32, 8
]  # value + 3 spatial gradients, each (re, im)
# Raw pointer into a contiguous float32 buffer (a torch tensor viewed as real float32,
# on CPU or GPU). Grouped into `Buffers` where several travel together; used bare only
# where a single buffer is passed. Origin erased (UntrackedOrigin) as it aliases foreign
# torch memory the kernels read/write in place -- lifetime is managed explicitly by the
# Python caller, not tracked by Mojo (and a struct field may not expose AnyOrigin).
comptime Float32Ptr = Pointer[Scalar[DType.float32], UntrackedOrigin[mut=True]]
comptime BLOCK = 256
comptime PI: Float32 = 3.14159265358979323846

# Interpolation kind — a COMPILE-TIME parameter of the gather/pixel/kernel chain, so each
# variant is specialised (no per-voxel runtime branch). The runtime `KernelParams.interp`
# code is read once at the entry-point boundary to pick the specialisation.
comptime LINEAR = 0
comptime CUBIC = 1

# The scatter (insertion) kernels are atomic-bound rather than compute-bound: each
# thread issues one contended atomic add per splat corner per pixel (2x{re, im}, +1
# for weights), so hiding that latency by giving a thread more independent atomics
# in flight matters more than for the read-only gather kernels -- but only once
# there's *enough* per-pixel atomic work to amortise the coarsening loop's overhead
# and the smaller resulting grid (fewer resident blocks).
#
# Tricubic 3D (4x4x4 = 64 corners/pixel) gains from coarsen=2; trilinear 3D
# (2x2x2 = 8 corners) and bicubic 2D-line (4x4 = 16 corners) have too little work
# per pixel to amortise it and run slower. So only
# the two 3D kernels (slice + 3D line, both tricubic at CUBIC) coarsen, gated on
# the comptime `interp` each is already specialised on; the 2D-line kernel always
# uses `SCATTER_COARSEN_LINEAR` directly (see `_launch_insert_line_2d`). Mirrors the
# tuning the sibling torch-projectors CUDA backprojection kernel documents for its
# own coarsening knob.
comptime SCATTER_BLOCK = 256
comptime SCATTER_COARSEN_LINEAR = 1
comptime SCATTER_COARSEN_CUBIC = 2


@always_inline
def _scatter_coarsen[interp: Int]() -> Int:
    """Per-thread pixel coarsening for a 3D scatter kernel (slice or 3D line).

    Not used by the 2D-line scatter kernel -- see the module comment above.
    """
    comptime if interp == CUBIC:
        return SCATTER_COARSEN_CUBIC
    else:
        return SCATTER_COARSEN_LINEAR


@always_inline
def _rfft_half(sidelength: Int) -> Int:
    """Non-redundant rfft width of a cube edge: `sidelength // 2 + 1`."""
    return sidelength // 2 + 1


@fieldwise_init
struct SliceParams(Copyable, Movable):
    """Shapes and scalars for one central-slice extraction / insertion call.

    Volumes are cubic, so the real-space depth/height/width all equal
    `sidelength`; the rfft widths and the shift phase scale are *derived* from
    `sidelength` / `proj_sidelength` by the inlined accessors below rather than
    stored as redundant fields.
    """

    var bp: Int  # projections per volume
    var sidelength: Int  # cubic volume edge (real-space d == h == w)
    var proj_sidelength: Int  # projection edge
    var bv_rot: Int
    var bv_shift_2d: Int
    var oversampling: Float32
    var radius_cutoff_sq: Float32
    var has_shifts_2d: Int
    var interp: Int  # LINEAR / CUBIC code; read once at the boundary to pick the comptime kernel
    var has_weights: Int  # scatter only
    var friedel_double: Int  # scatter only
    var skip_redundant: Int  # scatter only
    var ewald_curvature: Float32  # signed Ewald z-offset coeff; 0 = flat slice
    var has_shifts_3d: Int  # 3D (zyx, pre-rotation, volume-frame) shift present
    var bv_shift_3d: Int  # broadcast batch of the 3D shift
    # anisotropic magnification of the slices (identity and 1 for none): a slice
    # pixel at frequency k samples M k, M = (A^-1)^T the Fourier-space matrix of
    # the real-space magnification A (yx), its value scaled by 1 / |det A|
    var mag_yy: Float32
    var mag_yx: Float32
    var mag_xy: Float32
    var mag_xx: Float32
    var mag_scale: Float32
    var compute_mag_grad: Int  # flag for gradient w.r.t. magnification (only in slice extraction)

    @always_inline
    def sidelength_half(self) -> Int:
        """rfft width of the volume (= sidelength // 2 + 1)."""
        return _rfft_half(self.sidelength)

    @always_inline
    def proj_sidelength_half(self) -> Int:
        """rfft width of the projection (= proj_sidelength // 2 + 1)."""
        return _rfft_half(self.proj_sidelength)

    @always_inline
    def two_pi_over_proj_sidelength(self) -> Float32:
        """Phase-ramp scale `-2*pi / proj_sidelength` (2D image-plane shift)."""
        return -2.0 * PI / Float32(self.proj_sidelength)

    @always_inline
    def two_pi_over_sidelength(self) -> Float32:
        """Phase-ramp scale `-2*pi / sidelength` (3D volume-frame shift)."""
        return -2.0 * PI / Float32(self.sidelength)

    @always_inline
    def scatter_flags(self) -> ScatterFlags:
        """The flags the shared scatter reads."""
        return ScatterFlags(self.has_weights, self.friedel_double)

    @always_inline
    def to_device(self, total: Int) -> DeviceSliceParams:
        """Wire form of `self` for a single GPU kernel-launch argument.

        `total` (the launch's thread count, used only for the in-kernel bounds
        check) travels alongside since it has nowhere else to live once a kernel
        takes one params struct instead of a flat scalar list. `interp` is
        omitted -- it becomes the kernel's comptime specialisation parameter,
        not a runtime field (see `DeviceSliceParams.to_params`).
        """
        return DeviceSliceParams(
            Int64(total),
            Int64(self.bp),
            Int64(self.sidelength),
            Int64(self.proj_sidelength),
            Int64(self.bv_rot),
            Int64(self.bv_shift_2d),
            self.oversampling,
            self.radius_cutoff_sq,
            Int32(self.has_shifts_2d),
            Int32(self.has_weights),
            Int32(self.friedel_double),
            Int32(self.skip_redundant),
            self.ewald_curvature,
            Int32(self.has_shifts_3d),
            Int64(self.bv_shift_3d),
            self.mag_yy,
            self.mag_yx,
            self.mag_xy,
            self.mag_xx,
            self.mag_scale,
            Int32(self.compute_mag_grad),
        )


@fieldwise_init
struct LineParams(Copyable, Movable):
    """Shapes and scalars for one central-line extraction / insertion call.

    The lines' counterpart of `SliceParams`, without the slice-only fields (the
    Ewald curvature, the magnification and `skip_redundant`). The line length is
    `proj_sidelength`; the array the lines are cut from (a cubic volume or a
    square image) has edge `sidelength`. A 3D line uses the 3D shift fields, a
    2D line the 2D ones.
    """

    var bp: Int  # lines per volume / image
    var sidelength: Int  # volume / image edge
    var proj_sidelength: Int  # line length
    var bv_rot: Int  # broadcast batch of the directions
    var bv_shift_2d: Int
    var oversampling: Float32
    var radius_cutoff_sq: Float32
    var has_shifts_2d: Int  # 2D (yx, image) shift present
    var interp: Int  # LINEAR / CUBIC code; read once at the boundary to pick the comptime kernel
    var has_weights: Int  # scatter only
    var friedel_double: Int  # scatter only
    var has_shifts_3d: Int  # 3D (zyx, volume-frame) shift present
    var bv_shift_3d: Int  # broadcast batch of the 3D shift

    @always_inline
    def proj_sidelength_half(self) -> Int:
        """rfft width of the line (= proj_sidelength // 2 + 1)."""
        return _rfft_half(self.proj_sidelength)

    @always_inline
    def two_pi_over_sidelength(self) -> Float32:
        """Phase-ramp scale `-2*pi / sidelength` (shift of the sampled array).
        """
        return -2.0 * PI / Float32(self.sidelength)

    @always_inline
    def scatter_flags(self) -> ScatterFlags:
        """The flags the shared scatter reads."""
        return ScatterFlags(self.has_weights, self.friedel_double)

    @always_inline
    def to_device(self, total: Int) -> DeviceLineParams:
        """Wire form of `self` (see `SliceParams.to_device`)."""
        return DeviceLineParams(
            Int64(total),
            Int64(self.bp),
            Int64(self.sidelength),
            Int64(self.proj_sidelength),
            Int64(self.bv_rot),
            Int64(self.bv_shift_2d),
            self.oversampling,
            self.radius_cutoff_sq,
            Int32(self.has_shifts_2d),
            Int32(self.has_weights),
            Int32(self.friedel_double),
            Int32(self.has_shifts_3d),
            Int64(self.bv_shift_3d),
        )


@fieldwise_init
struct ScatterFlags(Copyable, Movable):
    """The two flags the shared scatter (`_scatter.mojo`) reads, common to the
    slice and line insertions."""

    var has_weights: Int
    var friedel_double: Int


@always_inline
def _fast_div_magic(d: Int) -> Tuple[UInt32, UInt32]:
    """Multiplier and shift for `_fast_div` by `d` (1 <= d < 2**31), on the host.

    Round-up method (as CUTLASS's FastDivmod): with `l = ceil(log2 d)` and
    `m = floor(2**32 (2**l - d) / d) + 1`, `a // d == (mulhi(a, m) + a) >> l`
    for every `0 <= a < 2**31`.
    """
    var l = 0
    while (1 << l) < d:
        l += 1
    var m = ((1 << 32) * ((1 << l) - d)) // d + 1
    return (UInt32(m), UInt32(l))


@always_inline
def _fast_div(a: UInt32, m: UInt32, l: UInt32) -> UInt32:
    """`a // d` for `a < 2**31` from `_fast_div_magic(d)`: a multiply-high, an
    add and a shift, where GPUs (with no integer divider) emulate `//`."""
    var t = UInt32((UInt64(a) * UInt64(m)) >> 32)
    return (t + a) >> l


@fieldwise_init
struct DeviceDivisors(Copyable, DevicePassable, Movable):
    """Up to three divisors of a kernel's flat thread index, for `_fast_div`.

    Built on the host (`from_divisors`): GPUs have no integer divider, and
    splitting a flat index into pixel coordinates with `//` and `%` costs the
    insertion kernels about a fifth of their run time on Apple GPUs.
    """

    comptime device_type = Self

    var d0: UInt32
    var m0: UInt32
    var l0: UInt32
    var d1: UInt32
    var m1: UInt32
    var l1: UInt32
    var d2: UInt32
    var m2: UInt32
    var l2: UInt32

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "DeviceDivisors"

    @staticmethod
    def from_divisors(d0: Int, d1: Int, d2: Int) -> Self:
        var a = _fast_div_magic(d0)
        var b = _fast_div_magic(d1)
        var c = _fast_div_magic(d2)
        return Self(
            UInt32(d0), a[0], a[1], UInt32(d1), b[0], b[1], UInt32(d2), c[0], c[1]
        )

    @always_inline
    def divmod0(self, a: UInt32) -> Tuple[UInt32, UInt32]:
        """`(a // d0, a % d0)`."""
        var q = _fast_div(a, self.m0, self.l0)
        return (q, a - q * self.d0)

    @always_inline
    def divmod1(self, a: UInt32) -> Tuple[UInt32, UInt32]:
        """`(a // d1, a % d1)`."""
        var q = _fast_div(a, self.m1, self.l1)
        return (q, a - q * self.d1)

    @always_inline
    def divmod2(self, a: UInt32) -> Tuple[UInt32, UInt32]:
        """`(a // d2, a % d2)`."""
        var q = _fast_div(a, self.m2, self.l2)
        return (q, a - q * self.d2)


@fieldwise_init
struct DeviceSliceParams(Copyable, DevicePassable, Movable):
    """`SliceParams`, fixed-width for the host->device kernel-launch ABI.

    GPU kernel arguments must conform to `DevicePassable`, which `Int` does not
    (a kernel-launch argument must be fixed-width) and neither does `Bool`
    (Mojo's `Bool` isn't reflectable yet, see `device_passable.mojo`); everywhere
    else -- the CPU entry points, the shared pixel/gather math, this struct's
    own `Int`-typed twin -- keeps using plain `Int`/semantic `!= 0` flags. This
    struct exists solely to cross that one host->device boundary as a single
    argument: real counts get `Int64` (matching `Int`'s native width, so large
    volumes/batches can't overflow), and the boolean-shaped fields get `Int32`
    (the smallest fixed-width stand-in for a flag, since `Bool` isn't eligible).
    `SliceParams.to_device` builds it and `to_params` unpacks it back on the
    device side.
    """

    comptime device_type = Self

    var total: Int64
    var bp: Int64
    var sidelength: Int64
    var proj_sidelength: Int64
    var bv_rot: Int64
    var bv_shift_2d: Int64
    var oversampling: Float32
    var radius_cutoff_sq: Float32
    var has_shifts_2d: Int32
    var has_weights: Int32
    var friedel_double: Int32
    var skip_redundant: Int32
    var ewald_curvature: Float32
    var has_shifts_3d: Int32
    var bv_shift_3d: Int64
    var mag_yy: Float32
    var mag_yx: Float32
    var mag_xy: Float32
    var mag_xx: Float32
    var mag_scale: Float32
    var compute_mag_grad: Int32

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "DeviceSliceParams"

    @always_inline
    def to_params(self, interp: Int) -> SliceParams:
        """Rebuild the full `SliceParams` on the device side."""
        return SliceParams(
            Int(self.bp),
            Int(self.sidelength),
            Int(self.proj_sidelength),
            Int(self.bv_rot),
            Int(self.bv_shift_2d),
            self.oversampling,
            self.radius_cutoff_sq,
            Int(self.has_shifts_2d),
            interp,
            Int(self.has_weights),
            Int(self.friedel_double),
            Int(self.skip_redundant),
            self.ewald_curvature,
            Int(self.has_shifts_3d),
            Int(self.bv_shift_3d),
            self.mag_yy,
            self.mag_yx,
            self.mag_xy,
            self.mag_xx,
            self.mag_scale,
            Int(self.compute_mag_grad),
        )


@fieldwise_init
struct DeviceLineParams(Copyable, DevicePassable, Movable):
    """`LineParams`, fixed-width for the host->device kernel-launch ABI (see
    `DeviceSliceParams`)."""

    comptime device_type = Self

    var total: Int64
    var bp: Int64
    var sidelength: Int64
    var proj_sidelength: Int64
    var bv_rot: Int64
    var bv_shift_2d: Int64
    var oversampling: Float32
    var radius_cutoff_sq: Float32
    var has_shifts_2d: Int32
    var has_weights: Int32
    var friedel_double: Int32
    var has_shifts_3d: Int32
    var bv_shift_3d: Int64

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "DeviceLineParams"

    @always_inline
    def to_params(self, interp: Int) -> LineParams:
        """Rebuild the full `LineParams` on the device side."""
        return LineParams(
            Int(self.bp),
            Int(self.sidelength),
            Int(self.proj_sidelength),
            Int(self.bv_rot),
            Int(self.bv_shift_2d),
            self.oversampling,
            self.radius_cutoff_sq,
            Int(self.has_shifts_2d),
            interp,
            Int(self.has_weights),
            Int(self.friedel_double),
            Int(self.has_shifts_3d),
            Int(self.bv_shift_3d),
        )


# --------------------------------------------------------------------------
# Per-kernel buffer bundles
#
# One struct per kernel naming exactly the buffers it uses, so the launchers and
# entry points pass a single named bundle instead of a positional pointer list.
# Built from torch tensors (`_ptr`, CPU) or raw device addresses (`_dptr`, GPU).
# --------------------------------------------------------------------------


@fieldwise_init
struct ExtractSlice3DBuffers(Copyable, Movable):
    var rec: Float32Ptr
    var rot: Float32Ptr
    var shifts_2d: Float32Ptr
    var shifts_3d: Float32Ptr
    var proj: Float32Ptr


@fieldwise_init
struct InsertSlice3DBuffers(Copyable, Movable):
    var inp: Float32Ptr
    var weights: Float32Ptr
    var rot: Float32Ptr
    var shifts_2d: Float32Ptr
    var shifts_3d: Float32Ptr
    var vol: Float32Ptr
    var wvol: Float32Ptr


@fieldwise_init
struct ExtractLine3DBuffers(Copyable, Movable):
    """Forward central-*line* extraction (3D volume -> 1D lines).

    Poses are per-node *directions* `(bv_dir, bp, 3)` (zyx unit vectors), not
    rotation matrices -- a bare line carries no gauge (in-plane) freedom and no
    2D image-plane shift.
    """

    var rec: Float32Ptr
    var direction: Float32Ptr
    var shifts_3d: Float32Ptr
    var line: Float32Ptr


@fieldwise_init
struct InsertLine3DBuffers(Copyable, Movable):
    """Central-*line* insertion (1D lines -> 3D volume + weights). Directions in.
    """

    var inp: Float32Ptr
    var weights: Float32Ptr
    var direction: Float32Ptr
    var shifts_3d: Float32Ptr
    var vol: Float32Ptr
    var wvol: Float32Ptr


@fieldwise_init
struct ExtractSlice3DPoseGradBuffers(Copyable, Movable):
    var rec: Float32Ptr
    var rot: Float32Ptr
    var shifts_2d: Float32Ptr
    var shifts_3d: Float32Ptr
    var grad_proj: Float32Ptr
    var grad_rot: Float32Ptr
    var grad_shift: Float32Ptr
    var grad_shift_3d: Float32Ptr
    var grad_mag: Float32Ptr  # (bv, bp, 5), written only with `compute_mag_grad`


@fieldwise_init
struct ExtractLine2DBuffers(Copyable, Movable):
    """Forward 2D->1D central-line extraction (2D image -> 1D lines).

    Poses are per-node directions `(bv_dir, bp, 2)`; `shifts_2d` is an optional yx
    image translation `(bv_shift, bp, 2)` (phase ramp).
    """

    var img: Float32Ptr
    var direction: Float32Ptr
    var shifts_2d: Float32Ptr
    var line: Float32Ptr


@fieldwise_init
struct InsertLine2DBuffers(Copyable, Movable):
    """2D->1D central-line insertion (1D lines -> 2D image + weights)."""

    var inp: Float32Ptr
    var weights: Float32Ptr
    var direction: Float32Ptr
    var shifts_2d: Float32Ptr
    var vol: Float32Ptr
    var wvol: Float32Ptr


@fieldwise_init
struct ExtractLine2DPoseGradBuffers(Copyable, Movable):
    """Forward 2D->1D line pose grad: direction + 2D-shift grads."""

    var img: Float32Ptr
    var direction: Float32Ptr
    var shifts_2d: Float32Ptr
    var grad_line: Float32Ptr
    var grad_dir: Float32Ptr
    var grad_shift: Float32Ptr


@fieldwise_init
struct InsertLine2DPoseGradBuffers(Copyable, Movable):
    """2D->1D line insertion pose grad: direction + 2D-shift grads."""

    var grad_img: Float32Ptr
    var direction: Float32Ptr
    var shifts_2d: Float32Ptr
    var lines: Float32Ptr
    var grad_dir: Float32Ptr
    var grad_shift: Float32Ptr


@fieldwise_init
struct InsertLine2DWeightGradBuffers(Copyable, Movable):
    """2D->1D line insertion weight grad: adjoint of the real weight splat."""

    var gwimg: Float32Ptr
    var direction: Float32Ptr
    var grad_weight: Float32Ptr


@fieldwise_init
struct ExtractLine3DPoseGradBuffers(Copyable, Movable):
    """Forward line pose grad: direction + 3D-shift grads (no 2D shift)."""

    var rec: Float32Ptr
    var direction: Float32Ptr
    var shifts_3d: Float32Ptr
    var grad_line: Float32Ptr
    var grad_dir: Float32Ptr
    var grad_shift_3d: Float32Ptr


@fieldwise_init
struct InsertLine3DPoseGradBuffers(Copyable, Movable):
    """Line insertion pose grad: direction + 3D-shift grads (no 2D shift)."""

    var grad_rec: Float32Ptr
    var direction: Float32Ptr
    var shifts_3d: Float32Ptr
    var lines: Float32Ptr
    var grad_dir: Float32Ptr
    var grad_shift_3d: Float32Ptr


@fieldwise_init
struct InsertLine3DWeightGradBuffers(Copyable, Movable):
    """Line insertion weight grad: adjoint of the real weight splat."""

    var gwvol: Float32Ptr
    var direction: Float32Ptr
    var grad_weight: Float32Ptr


@fieldwise_init
struct InsertSlice3DPoseGradBuffers(Copyable, Movable):
    var grad_rec: Float32Ptr
    var rot: Float32Ptr
    var shifts_2d: Float32Ptr
    var shifts_3d: Float32Ptr
    var proj: Float32Ptr
    var grad_rot: Float32Ptr
    var grad_shift: Float32Ptr
    var grad_shift_3d: Float32Ptr


@fieldwise_init
struct InsertSlice3DWeightGradBuffers(Copyable, Movable):
    var gwvol: Float32Ptr
    var rot: Float32Ptr
    var grad_weight: Float32Ptr


@always_inline
def _ptr(t: PythonObject) raises -> Float32Ptr:
    """Typed float32 pointer to a contiguous CPU tensor's buffer."""
    return Float32Ptr(unsafe_from_address=Int(py=t.data_ptr()))


@always_inline
def _dptr(addr: PythonObject) raises -> Float32Ptr:
    """Typed float32 pointer into GPU memory, from a raw device virtual address.

    The GPU entry points read/write the memory backing torch device tensors
    directly (no host round-trip). Python passes each buffer's device VA -- the
    CUDA ``data_ptr()`` or the Metal ``gpuAddress`` (see ``_backend/_device.py``,
    since torch's MPS ``data_ptr()`` is an ``MTLBuffer`` object pointer, not a
    VA) -- and this rebuilds a device pointer the kernels can dereference.
    """
    return Float32Ptr(unsafe_from_address=Int(py=addr))


@always_inline
def _cmul(a: C2, b: C2) -> C2:
    return C2(a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


@always_inline
def _load_c2[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int, j: Int, k: Int) -> C2:
    """Load a complex value (re, im) from a 4D `[.., .., .., 2]` tile at (i, j, k).
    """
    comptime assert t.flat_rank == 4, "complex tile must be 4D [.., .., .., 2]"
    return C2(
        rebind[Scalar[DType.float32]](t[i, j, k, 0]),
        rebind[Scalar[DType.float32]](t[i, j, k, 1]),
    )


@always_inline
def _store_c2[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int, j: Int, k: Int, v: C2):
    """Store a complex value (re, im) into a 4D `[.., .., .., 2]` tile at (i, j, k).
    """
    comptime assert t.flat_rank == 4, "complex tile must be 4D [.., .., .., 2]"
    t[i, j, k, 0] = rebind[t.ElementType](v[0])
    t[i, j, k, 1] = rebind[t.ElementType](v[1])


@always_inline
def _load_c2_line[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int, j: Int) -> C2:
    """Load a complex value (re, im) from a 3D `[.., .., 2]` line tile at (i, j).

    A central *line* node has no y axis, so its stack view is one rank lower than
    a central-slice stack (`[bp, w, 2]` rather than `[bp, h, w, 2]`).
    """
    comptime assert t.flat_rank == 3, "complex line tile must be 3D [.., .., 2]"
    return C2(
        rebind[Scalar[DType.float32]](t[i, j, 0]),
        rebind[Scalar[DType.float32]](t[i, j, 1]),
    )


@always_inline
def _store_c2_line[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int, j: Int, v: C2):
    """Store a complex value (re, im) into a 3D `[.., .., 2]` line tile at (i, j).
    """
    comptime assert t.flat_rank == 3, "complex line tile must be 3D [.., .., 2]"
    t[i, j, 0] = rebind[t.ElementType](v[0])
    t[i, j, 1] = rebind[t.ElementType](v[1])


@always_inline
def _atomic_add_at[
    L: TensorLayout
](
    t: TileTensor[DType.float32, L, MutAnyOrigin], coord: Coord[...], v: Float32
) where (coord.flat_rank == t.flat_rank):
    """Atomically add `v` into `t` at `coord` (addressed through the layout).

    Works for any rank/layout: `ptr_at_offset` resolves the element address via
    the tensor's strides, and `Atomic.fetch_add` lowers to the right CPU/GPU
    atomic. Used by the scatter accumulation (volume + weight volume).

    Explicit `ordering=RELAXED`: nothing else in the scatter synchronizes on
    the order these adds land in (only the final sum matters), and Mojo's
    default ordering for `fetch_add` on non-Apple GPU is SEQUENTIAL --
    substantially more expensive than a relaxed RMW under the heavy
    contention many overlapping central slices produce near the volume's DC
    voxels. CUDA's own `atomicAdd` (e.g. torch-projectors' backprojection
    kernel) has no such sequential-consistency guarantee, so this matches
    that behaviour rather than requiring it.
    """
    _ = Atomic.fetch_add[ordering=Ordering.RELAXED](t.ptr_at_offset(coord), v)


# ---------------------------------------------------------------------------
# Reduction strategy for the two atomic-contention hot paths below
# (`_atomic_add_at`'s scatter accumulation, `_grad_add`'s pose gradients):
# what's shipped, what was tried and reverted (block-level reduction for the
# pose gradients; `match_any` warp reduction for the scatter atomics), and
# why -- see `torch_fourier_slice/gpu_reductions.md`.
# ---------------------------------------------------------------------------


@always_inline
def _warp_pose_uniform(vp: Int) -> Bool:
    """True if every lane in this warp shares the same pose index `vp`.

    A kernel's per-pixel index is monotonically non-decreasing across
    increasing thread index within a warp (consecutive threads take
    consecutive pixels), so `vp` is too -- comparing the first and last lane's
    `vp` is sufficient; if they match, every lane in between must as well.
    Only warps straddling a pose boundary (at most one per pose) see `False`.

    GPU-only (always `True` on CPU, where it's unused); must be called with
    all `WARP_SIZE` lanes of the warp converged, since it uses `shuffle_idx`.
    """
    comptime if is_nvidia_gpu() or is_amd_gpu() or is_apple_gpu():
        var lo = Int(shuffle_idx(Int32(vp), 0))
        var hi = Int(shuffle_idx(Int32(vp), UInt32(WARP_SIZE - 1)))
        return lo == hi
    else:
        return True


@always_inline
def _slice_3d_pose_grad_offsets(
    i_bv: Int, i_bp: Int, p: SliceParams
) -> Tuple[Int, Int, Int]:
    """Base offsets into `grad_rot` (9-wide), `grad_shift` (2-wide) and
    `grad_shift_3d` (3-wide) for this pixel's pose, honouring each buffer's
    own broadcast batch dim (`bv_rot` / `bv_shift_2d` / `bv_shift_3d`)."""
    var rb = 0 if p.bv_rot == 1 else i_bv
    var sb = 0 if p.bv_shift_2d == 1 else i_bv
    var sb3 = 0 if p.bv_shift_3d == 1 else i_bv
    return (
        (rb * p.bp + i_bp) * 9,
        (sb * p.bp + i_bp) * 2,
        (sb3 * p.bp + i_bp) * 3,
    )


@always_inline
def _line_3d_pose_grad_offsets(
    i_bv: Int, i_bp: Int, p: LineParams
) -> Tuple[Int, Int]:
    """Base offsets into `grad_dir` (3-wide) and `grad_shift_3d` (3-wide) for a
    3D-line pixel's pose (see `_slice_3d_pose_grad_offsets`)."""
    var db = 0 if p.bv_rot == 1 else i_bv
    var sb3 = 0 if p.bv_shift_3d == 1 else i_bv
    return ((db * p.bp + i_bp) * 3, (sb3 * p.bp + i_bp) * 3)


@always_inline
def _line_2d_pose_grad_offsets(
    i_bv: Int, i_bp: Int, p: LineParams
) -> Tuple[Int, Int]:
    """Base offsets into `grad_dir` (2-wide) and `grad_shift` (2-wide) for a
    2D-line pixel's pose (see `_slice_3d_pose_grad_offsets`)."""
    var db = 0 if p.bv_rot == 1 else i_bv
    var sb = 0 if p.bv_shift_2d == 1 else i_bv
    return ((db * p.bp + i_bp) * 2, (sb * p.bp + i_bp) * 2)


@always_inline
def _grad_add(ptr: Float32Ptr, offset: Int, v: Float32, warp_uniform: Bool):
    """Add `v` into `ptr[offset]`, a per-pose pose-gradient accumulator cell.

    On GPU, when every lane of the warp targets the same cell
    (`warp_uniform`), reduce `v` across the warp first and have a single lane
    issue one atomic add. Falls back to a plain per-lane atomic add when the
    warp isn't uniform (a pose-boundary warp) or on CPU (`warp_uniform` is
    ignored there -- CPU has no warps).

    On CPU the caller must not add per pixel: the poses' cells are adjacent in
    memory (8 to 36 bytes per pose, several poses to a cache line) and each
    worker takes its own poses, so per-pixel adds make the workers fight over
    the same cache lines (false sharing: 8 poses of 256 x 129 pixels took 14x
    as long, on 12 cores). The CPU entry points sum a pose's pixels in a local
    value and add that once per pose. The add is still atomic: poses broadcast
    over the volume batch (`bv_rot == 1`, ...) share a cell across workers.
    """
    comptime if is_nvidia_gpu() or is_amd_gpu() or is_apple_gpu():
        if warp_uniform:
            var total = _warp_sum(v)
            if lane_id() == 0:
                _ = Atomic.fetch_add[ordering=Ordering.RELAXED](
                    ptr.unsafe_offset(offset), total
                )
        else:
            _ = Atomic.fetch_add[ordering=Ordering.RELAXED](
                ptr.unsafe_offset(offset), v
            )
    else:
        _ = Atomic.fetch_add[ordering=Ordering.RELAXED](ptr.unsafe_offset(offset), v)


@always_inline
def _fourier_coord(i: Int, n: Int) -> Float32:
    """rfft frequency for array index `i` (DC at 0): positive then negative.

    Matches `torch.fft.fftfreq`, so for even `n` the Nyquist row `i = n // 2` is
    `-n/2`, as in the torch backend. In the image's own DFT `+n/2` is the same row,
    but once the slice is rotated the two lie a full period apart along a rotated
    axis and sample different points of the volume, so the backends must agree.
    """
    return Float32(i) if i <= (n - 1) // 2 else Float32(i - n)


# Sample points further than this past the Nyquist cube read as 0 / are dropped. A
# small tolerance (in voxels) so rounding in the rotation doesn't drop points that
# lie exactly on the Nyquist plane, e.g. under a float32 90 degree rotation.
# Mirrors `torch_fourier_slice._dft_utils.NYQUIST_TOLERANCE`, the definition every
# backend shares: change both (tests/test_nyquist_edge.py checks they match).
comptime NYQUIST_TOLERANCE: Float32 = 1e-3


@always_inline
def _in_nyquist_cube(kz: Float32, ky: Float32, kx: Float32, n: Int) -> Bool:
    """Whether a sample coordinate lies inside the Nyquist cube `|k_i| <= n / 2`.

    Points outside it are past the sampled band and read as 0 (gather) or are
    dropped (scatter). Inside it, the stencil reads the DFT periodically (see
    `_rfft_voxel`), so neighbours past the stored grid hold their true values.
    """
    var edge = Float32(n) * 0.5 + NYQUIST_TOLERANCE
    return abs(kz) <= edge and abs(ky) <= edge and abs(kx) <= edge


@always_inline
def _in_nyquist_square(ky: Float32, kx: Float32, n: Int) -> Bool:
    """2D `_in_nyquist_cube`: whether `(ky, kx)` is inside `|k_i| <= n / 2`."""
    return _in_nyquist_cube(0.0, ky, kx, n)


@always_inline
def _wrap_frequency(i: Int, n: Int) -> Int:
    """Periodic image of DFT frequency `i` in the stored range `[n//2 - n + 1, n//2]`.

    The DFT of a sampled volume repeats every `n`, so a frequency past the stored
    grid has the value of the stored one `n` away. For even `n` this maps `-n/2`
    onto the Nyquist plane `+n/2`, which the grid only stores once.

    Only valid within two periods of the stored range. Stencil neighbours of points
    inside the Nyquist cube are at most 3 voxels past it, so that's enough for any
    cube edge `n >= 2`. Branch-free selects rather than `%` or loops, which cost a
    lot in the 64-voxel cubic stencil.
    """
    var hi = n // 2
    var lo = hi - n + 1
    var r = i - n if i > hi else i
    r = r - n if r > hi else r
    r = r + n if r < lo else r
    return r + n if r < lo else r


@fieldwise_init
struct RfftVoxel(Copyable, Movable):
    """Where the DFT value at an integer frequency is stored in an rfft volume.

    `(z, y)` are array indices (DC at 0), `x` is the rfft index, and `conj` says
    the stored value is the conjugate of the requested one (Hermitian symmetry).
    """

    var z: Int
    var y: Int
    var x: Int
    var conj: Bool


@no_inline
def _rfft_voxel_wrapped(
    z_in: Int, y_in: Int, x_in: Int, conj_in: Bool, n: Int
) -> RfftVoxel:
    """Slow path of `_rfft_voxel` for a voxel past the stored grid (`x_in >= 0`).

    Kept out of line so the inlined fast path stays small: the 64-voxel cubic
    stencil inlines `_rfft_voxel` 64 times and almost never takes this path.
    """
    var z = z_in
    var y = y_in
    var x = _wrap_frequency(x_in, n)
    var conj = conj_in
    if x < 0:
        x = -x
        y = -y
        z = -z
        conj = not conj
    z = _wrap_frequency(z, n)
    y = _wrap_frequency(y, n)
    return RfftVoxel(n + z if z < 0 else z, n + y if y < 0 else y, x, conj)


@always_inline
def _rfft_voxel(z_in: Int, y_in: Int, x_in: Int, n: Int) -> RfftVoxel:
    """Stored rfft voxel for DFT frequency `(z, y, x)` of a cube with edge `n`.

    A negative `x` is folded onto the stored half by Hermitian symmetry,
    `V(z, y, x) = conj(V(-z, -y, -x))`, then each frequency is wrapped periodically
    into the stored range, folding again if `x` wrapped negative. Every integer
    frequency maps to a stored voxel, so the stencil never reads or writes outside
    the grid. Folding before wrapping stores `x = -n/2` as the conjugate at
    `(-z, -y, +n/2)`, as the torch backend (which flips whole points) does.
    """
    var conj = x_in < 0
    var x = -x_in if conj else x_in
    var y = -y_in if conj else y_in
    var z = -z_in if conj else z_in
    var hi = n // 2
    var lo = hi - n + 1
    if x > hi or y < lo or y > hi or z < lo or z > hi:
        return _rfft_voxel_wrapped(z, y, x, conj, n)
    return RfftVoxel(n + z if z < 0 else z, n + y if y < 0 else y, x, conj)


@fieldwise_init
struct RfftPixel(Copyable, Movable):
    """Where the DFT value at an integer frequency is stored in an rfft image.

    `y` is the array index (DC at 0), `x` is the rfft index, and `conj` says the
    stored value is the conjugate of the requested one (Hermitian symmetry).
    """

    var y: Int
    var x: Int
    var conj: Bool


@always_inline
def _rfft_pixel(y_in: Int, x_in: Int, n: Int) -> RfftPixel:
    """2D `_rfft_voxel`: stored rfft pixel for DFT frequency `(y, x)` of an n×n image.

    Shares `_rfft_voxel`'s fold/wrap logic, so 2D gathers and scatters stay exact
    adjoints of each other and consistent with 3D.
    """
    var v = _rfft_voxel(0, y_in, x_in, n)
    return RfftPixel(v.y, v.x, v.conj)


@always_inline
def _is_hermitian_plane(x: Int, n: Int) -> Bool:
    """Whether rfft column `x` stores its own mirror: `x = 0` and, for even `n`, `n/2`.

    See "Hermitian bookkeeping" in `torch_fourier_slice/README.md`.
    """
    return x == 0 or (n % 2 == 0 and x == n // 2)


@always_inline
def _input_pixel_scale(y: Int, x: Int, n: Int) -> Float32:
    """How much rfft pixel `(y, x)` of an n x n Hermitian image counts in a backprojection.

    0 for the redundant half (`y > n // 2`) of the `x = 0` column, 0.5 on the
    `x = n/2` column (even `n`) and for self-mirror pixels on both columns, 1
    otherwise. See "Hermitian bookkeeping" in `torch_fourier_slice/README.md`.
    """
    var self_mirror = y == 0 or (n % 2 == 0 and y == n // 2)
    if x == 0 and y > n // 2:
        return 0.0
    if self_mirror and _is_hermitian_plane(x, n):
        return 0.5
    if n % 2 == 0 and x == n // 2:
        return 0.5
    return 1.0


@always_inline
def _input_line_scale(x: Int, n: Int) -> Float32:
    """How much rfft sample `x` of a length-`n` Hermitian line counts in an insertion.

    0.5 for the self-mirror DC and (even `n`) Nyquist samples, 1 otherwise. See
    "Hermitian bookkeeping" in `torch_fourier_slice/README.md`.
    """
    return 0.5 if _is_hermitian_plane(x, n) else 1.0


@always_inline
def _magnified_coord(
    p: SliceParams, coord_y: Float32, coord_x: Float32
) -> Tuple[Float32, Float32]:
    """In-plane sample coordinate (y, x) of the slice pixel at (coord_y, coord_x).

    The anisotropic magnification's Fourier-space matrix `M` (identity if none)
    applied to the pixel's frequency, times the oversampling. The Ewald offset
    and the rotation follow from it.
    """
    var sy = (p.mag_yy * coord_y + p.mag_yx * coord_x) * p.oversampling
    var sx = (p.mag_xy * coord_y + p.mag_xx * coord_x) * p.oversampling
    return (sy, sx)


@always_inline
def _ewald_sz(p: SliceParams, sx: Float32, sy: Float32) -> Float32:
    """Signed Ewald-sphere z-offset for a slice frequency (0 if curvature off).

    The slice bends onto the sphere by `dz = curvature * |k_xy|^2`; the signed
    `ewald_curvature` coeff folds the wavelength / pixel-size constants and the
    sign (none/positive/negative -> 0/+/-), so the kernel just scales the radius.
    """
    return p.ewald_curvature * (sx * sx + sy * sy)


@always_inline
def _slice_3d_shift_phase(
    p: SliceParams,
    shifts_2d: Float32Ptr,
    shifts_3d: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    coord_y: Float32,
    coord_x: Float32,
    kz: Float32,
    ky: Float32,
    kx: Float32,
) -> Float32:
    """Combined shift phase: 2D (yx, image plane) + 3D (zyx, volume frame).

    The 2D shift is a phase ramp in the projection's own frequencies (post
    rotation); the 3D shift is applied in the volume frame before rotation, so
    its ramp uses the rotated sample coordinate `k = (kz, ky, kx)`.
    """
    var phase: Float32 = 0.0
    if p.has_shifts_2d != 0:
        var sb = 0 if p.bv_shift_2d == 1 else i_bv
        var sbase = (sb * p.bp + i_bp) * 2
        phase += (
            coord_y * shifts_2d[unsafe_offset=sbase]
            + coord_x * shifts_2d[unsafe_offset=sbase + 1]
        ) * p.two_pi_over_proj_sidelength()
    if p.has_shifts_3d != 0:
        var sb3 = 0 if p.bv_shift_3d == 1 else i_bv
        var s3 = (sb3 * p.bp + i_bp) * 3
        phase += (
            kz * shifts_3d[unsafe_offset=s3]
            + ky * shifts_3d[unsafe_offset=s3 + 1]
            + kx * shifts_3d[unsafe_offset=s3 + 2]
        ) * p.two_pi_over_sidelength()
    return phase


@always_inline
def _line_3d_k(
    direction: Float32Ptr, base: Int, sx: Float32
) -> SIMD[DType.float32, 4]:
    """3D sample coordinate `k = s_x * u` for a line pixel.

    A central line is sampled along a direction `u = (u_z, u_y, u_x)` on the
    sphere (a zyx unit vector, the real-space line direction; the same vector in
    Fourier space since rotation commutes with the transform). Only the scalar
    frequency `s_x` varies along the node, so `k = s_x * u`; there is no gauge
    (in-plane) degree of freedom to carry, unlike a 2D slice's rotation matrix.

    Returns the sample coordinate (kz, ky, kx) in lanes 0..2 (lane 3 unused).
    """
    return SIMD[DType.float32, 4](
        sx * direction[unsafe_offset=base + 0],
        sx * direction[unsafe_offset=base + 1],
        sx * direction[unsafe_offset=base + 2],
        0.0,
    )


@always_inline
def _line_2d_k(
    direction: Float32Ptr, base: Int, sx: Float32
) -> SIMD[DType.float32, 2]:
    """2D sample coordinate `k = s_x * u` for a 2D->1D line pixel.

    A central line of a 2D image is sampled along a direction `u = (u_y, u_x)` on
    the circle (a yx unit vector, the real-space line direction; same in Fourier
    space). Only the scalar frequency `s_x` varies along the node, so `k = s_x*u`.

    Returns the sample coordinate (ky, kx).
    """
    return SIMD[DType.float32, 2](
        sx * direction[unsafe_offset=base + 0], sx * direction[unsafe_offset=base + 1]
    )


@always_inline
def _line_2d_shift_phase(
    p: LineParams,
    shifts_2d: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    ky: Float32,
    kx: Float32,
) -> Float32:
    """Shift phase for a 2D->1D line: the yx image-translation ramp.

    A 2D shift `t = (t_y, t_x)` translates the image, putting `exp(-2*pi*i/N *
    (k . t))` on its FT. Sampled along the line `k = s*u`, this is the per-node
    `s * (u . t)` ramp (the 2D analogue of the 3D line's volume-frame shift).
    """
    if p.has_shifts_2d == 0:
        return 0.0
    var sb = 0 if p.bv_shift_2d == 1 else i_bv
    var s2 = (sb * p.bp + i_bp) * 2
    return (
        ky * shifts_2d[unsafe_offset=s2] + kx * shifts_2d[unsafe_offset=s2 + 1]
    ) * p.two_pi_over_sidelength()


@always_inline
def _line_3d_shift_phase(
    p: LineParams,
    shifts_3d: Float32Ptr,
    i_bv: Int,
    i_bp: Int,
    kz: Float32,
    ky: Float32,
    kx: Float32,
) -> Float32:
    """Shift phase for a central *line*: the 3D (zyx, volume-frame) ramp only.

    A bare line has no image plane, so the 2D projection-plane shift is dropped
    (see the slice kernel's `_slice_3d_shift_phase`). The 3D shift `t` is applied in the
    volume frame before rotation, so its ramp uses the rotated sample coordinate
    `k = s*u`; for a line this collapses to the design's per-node scalar slope
    `s*(u . t)`.
    """
    if p.has_shifts_3d == 0:
        return 0.0
    var sb3 = 0 if p.bv_shift_3d == 1 else i_bv
    var s3 = (sb3 * p.bp + i_bp) * 3
    return (
        kz * shifts_3d[unsafe_offset=s3]
        + ky * shifts_3d[unsafe_offset=s3 + 1]
        + kx * shifts_3d[unsafe_offset=s3 + 2]
    ) * p.two_pi_over_sidelength()


@always_inline
def _rotated_coord(
    rot: Float32Ptr, rot_base: Int, sx: Float32, sy: Float32, sz: Float32
) -> SIMD[DType.float32, 4]:
    """Rotate a central-slice frequency (z=sz, y=sy, x=sx) into a volume coordinate.

    Rotation matrices are **zyx** convention: rows and columns are both ordered
    (z, y, x), stored row-major as `rot[row*3 + col]`. `sz` is the Ewald z-offset
    of the slice (0 for a flat slice), so the z-input column (cols 0/3/6) only
    contributes when curvature is enabled.

    Returns the sample coordinate (kz, ky, kx) in lanes 0..2 (lane 3 unused).
    """
    var kz = (
        rot[unsafe_offset=rot_base + 0] * sz
        + rot[unsafe_offset=rot_base + 1] * sy
        + rot[unsafe_offset=rot_base + 2] * sx
    )
    var ky = (
        rot[unsafe_offset=rot_base + 3] * sz
        + rot[unsafe_offset=rot_base + 4] * sy
        + rot[unsafe_offset=rot_base + 5] * sx
    )
    var kx = (
        rot[unsafe_offset=rot_base + 6] * sz
        + rot[unsafe_offset=rot_base + 7] * sy
        + rot[unsafe_offset=rot_base + 8] * sx
    )
    return SIMD[DType.float32, 4](kz, ky, kx, 0.0)


@always_inline
def _cubic_kernel(s_in: Float32) -> Float32:
    """Catmull-Rom cubic convolution weight (a = -0.5), support |s| <= 2."""
    var s = -s_in if s_in < 0 else s_in
    var a: Float32 = -0.5
    if s <= 1.0:
        return (a + 2.0) * s * s * s - (a + 3.0) * s * s + 1.0
    if s <= 2.0:
        return a * s * s * s - 5.0 * a * s * s + 8.0 * a * s - 4.0 * a
    return 0.0


@always_inline
def _cubic_kernel_derivative(s_in: Float32) -> Float32:
    """d/ds of `_cubic_kernel` (needed for spatial gradients of tricubic interp).
    """
    var sign: Float32 = -1.0 if s_in < 0 else 1.0
    var s = -s_in if s_in < 0 else s_in
    var a: Float32 = -0.5
    if s <= 1.0:
        return sign * (3.0 * (a + 2.0) * s * s - 2.0 * (a + 3.0) * s)
    if s <= 2.0:
        return sign * (3.0 * a * s * s - 10.0 * a * s + 8.0 * a)
    return 0.0
