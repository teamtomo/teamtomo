"""CPU entry points of the Mojo image-interpolation kernels (Python module).

Compiled on first use (see `_mojo_backend/_kernels.py`). The
per-sample math lives in `_interp.mojo` and is shared with the GPU module; here
each entry point reads its scalar parameters once (`_read_params`), picks the
`(ndim, interp)` specialisation, and runs the samples in parallel chunks with
`parallelize`. Gather kernels run in independent chunks of samples; scatter
kernels partition the samples by slab first so that no two concurrent work items
write the same memory (see "Atomic-free parallel scatter" below). How many
workers a launch gets -- often one, on the calling thread -- is decided by
`_n_workers`.

Every entry point takes `(bufs, params)`: `bufs` is the tuple of CPU tensors
(see each docstring for the order), of which only the addresses are read, and
`params` a `KernelParams` NamedTuple read by field name. How the inputs lie is
`params.layout` and `params.strided` (see `_common.mojo`): each entry point
turns its inputs into the `TileTensor`s of that layout, then picks the
`(ndim, interp)` specialisation. Outputs that are accumulated into (gradient
images, inserted images / weights) are prepared by the caller.

The per-sample `body` closures are `@always_inline`: called through a closure,
the serial loop reloads every tensor's pointer and strides per sample, which
cost 25-60% in the backward and insertion kernels.
"""

from std.math import ceildiv, floor, round
from std.memory.alloc import unsafe_alloc
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.sys import num_physical_cores

from max.algorithm import parallelize
from teamtomo_spline import BSPLINE, CATMULL_ROM

from layout.layout import TensorLayout

from _common import (
    CUBIC,
    DENSE,
    DenseImage,
    StridedImage,
    UnitXImage,
    LINEAR,
    NEAREST,
    UNIT_X,
    F32Ptr,
    InterpParams,
    Tensor,
    _ptr,
    _read_params,
    _stride,
    dense_coords,
    dense_image,
    dense_samples,
    strided_coords,
    strided_image,
    strided_samples,
    unit_x_image,
)
from _deform import (
    DeformParams,
    I32Ptr,
    _x_interval,
    deform_row_cpu,
    read_deform_params,
)
from _deform_grad import deform_backward_row_cpu, row_tap_range
from _interp import (
    _base_index,
    _insert_backward_one,
    _insert_one,
    _inside,
    _sample_backward_one,
    _sample_one,
    _taps,
)

# Samples per parallel work item. Small enough to balance 18+ cores on
# moderate `n`, large enough that the per-item dispatch cost is negligible.
comptime CHUNK = 1024
# Fewest samples a worker is given. A launch with fewer than twice this many
# runs on the calling thread and never touches the thread pool: waking the
# pool costs tens of microseconds and its workers then spin for a while, so
# many small launches would keep every core busy for nothing.
comptime MIN_SAMPLES_PER_WORKER = 8192

# The partitioned scatter (below) trades the serial loop's random writes for
# local ones, at the price of bucketing the samples and reading them out of
# order. That only pays when the random writes miss the cache, which for a
# target (image + weights) of at most this many bytes they don't.
comptime CACHED_TARGET_BYTES = 16 * 1024 * 1024
# So into a cached target the scatter stays serial unless it can use at least
# this many workers on this many samples each.
comptime CACHED_SCATTER_MIN_WORKERS = 8
comptime CACHED_SCATTER_SAMPLES_PER_WORKER = 65536


@always_inline
def _n_workers(p: InterpParams) -> Int:
    """Workers for this launch: 1 means "serially, on the calling thread".

    Never more than torch's intra-op thread count (`p.threads`, i.e.
    `torch.get_num_threads()`: the user's `torch.set_num_threads(1)` means one
    thread here too) nor than the physical cores, and no more than the samples
    can keep busy (`MIN_SAMPLES_PER_WORKER` each).
    """
    var workers = min(p.threads, num_physical_cores())
    workers = min(workers, p.n // MIN_SAMPLES_PER_WORKER)
    return max(workers, 1)


@always_inline
def _n_scatter_workers(p: InterpParams, target_floats: Int) -> Int:
    """`_n_workers` for a scatter into a target of `target_floats` float32s."""
    var workers = _n_workers(p)
    if target_floats * 4 <= CACHED_TARGET_BYTES:
        workers = min(workers, p.n // CACHED_SCATTER_SAMPLES_PER_WORKER)
        if workers < CACHED_SCATTER_MIN_WORKERS:
            return 1
    return workers


@always_inline
def _run_chunked[
    Body: def(Int) -> None
](body: Body, n: Int, workers: Int):
    """Run `body(s)` for every sample `s` in `[0, n)`, on `workers` threads."""
    if workers <= 1:
        for s in range(n):
            body(s)
        return
    var n_chunks = ceildiv(n, CHUNK)

    def worker(ci: Int) {imm body, imm n}:
        var s0 = ci * CHUNK
        var s1 = min(n, s0 + CHUNK)
        for s in range(s0, s1):
            body(s)

    parallelize(worker, n_chunks, workers)


# ---------------------------------------------------------------------------
# Atomic-free parallel scatter
#
# A scatter kernel adds each sample into up to T**ndim voxels. Running samples
# concurrently therefore needs atomics -- which on CPUs are CAS loops on float
# and, worse, make cores fight over the same cache lines. Instead the samples
# are bucketed by the SLAB of axis 0 their stencil starts in (a parallel counting
# sort), and slabs are then processed in two rounds -- even slabs, then odd
# slabs -- one work item per slab. A slab at least T voxels wide only ever
# receives writes from its own samples and from the slab below it, so within a
# round no two work items touch the same memory and the plain add is exact.
# ---------------------------------------------------------------------------


@always_inline
def _slab_of[
    CL: TensorLayout, //, ndim: Int, interp: Int
](coords: Tensor[CL], s: Int, p: InterpParams, slab_w: Int) -> Int:
    """Slab index of sample `s` along axis 0, or -1 if it lies outside the image."""
    var x = coords.unsafe_ptr()[unsafe_offset=s * _stride[0](coords)]
    var d0 = p.dim(0)
    if not _inside(x, d0):
        return -1
    # clamped into the image like the stencil's taps, so the slab index is
    # always a valid one (CUBIC starts one voxel below; and `Float32(d0 - 1)`
    # can round up to `d0` for extents beyond 2**24)
    var b = _base_index[interp](x)
    if b < 0:
        b = 0
    elif b >= d0:
        b = d0 - 1
    return b // slab_w


struct Partition:
    """Samples grouped by slab: `order[start[k] : start[k + 1]]` lists slab k's samples."""

    var n_slabs: Int
    var slab_w: Int
    var start: List[Int]
    var order: List[Int]

    def __init__(out self, n_slabs: Int, slab_w: Int, n: Int):
        self.n_slabs = n_slabs
        self.slab_w = slab_w
        self.start = List[Int](length=n_slabs + 1, fill=0)
        self.order = List[Int](length=n, fill=0)


def _partition[
    CL: TensorLayout, //, ndim: Int, interp: Int
](coords: Tensor[CL], p: InterpParams, n_workers: Int) -> Partition:
    """Counting-sort the samples by slab (parallel over chunks of samples)."""
    comptime T = _taps[interp]()
    var d0 = p.dim(0)
    # ~4 slabs per worker and round so the rounds stay balanced; never narrower
    # than the stencil so a sample only reaches into the next slab up
    var slab_w = max(T, ceildiv(d0, 8 * n_workers))
    var n_slabs = ceildiv(d0, slab_w)
    var part = Partition(n_slabs, slab_w, p.n)
    var n_chunks = ceildiv(p.n, CHUNK)
    var hist = List[Int](length=n_chunks * n_slabs, fill=0)

    # per-chunk histograms
    def count(
        ci: Int,
    ) {mut hist, imm coords, imm p, imm slab_w, imm n_slabs}:
        var s1 = min(p.n, (ci + 1) * CHUNK)
        for s in range(ci * CHUNK, s1):
            var k = _slab_of[ndim, interp](coords, s, p, slab_w)
            if k >= 0:
                hist[ci * n_slabs + k] += 1

    parallelize(count, n_chunks, n_workers)

    # exclusive prefix over (slab, chunk); hist becomes each chunk's write cursor
    var total = 0
    for k in range(n_slabs):
        part.start[k] = total
        for ci in range(n_chunks):
            var c = hist[ci * n_slabs + k]
            hist[ci * n_slabs + k] = total
            total += c
    part.start[n_slabs] = total

    def place(
        ci: Int,
    ) {mut hist, mut part, imm coords, imm p, imm slab_w, imm n_slabs}:
        var s1 = min(p.n, (ci + 1) * CHUNK)
        for s in range(ci * CHUNK, s1):
            var k = _slab_of[ndim, interp](coords, s, p, slab_w)
            if k >= 0:
                var at = hist[ci * n_slabs + k]
                part.order[at] = s
                hist[ci * n_slabs + k] = at + 1

    parallelize(place, n_chunks, n_workers)
    return part^


@always_inline
def _run_slabs[
    Body: def(Int) -> None
](body: Body, part: Partition, parity: Int, n_workers: Int):
    """Run `body(s)` for the samples of every slab with the given parity, in parallel.

    (`parity` is an argument rather than a captured loop variable: a
    closure does not capture a `for` induction variable reliably.)
    """
    var n_items = (part.n_slabs - parity + 1) // 2

    def worker(i: Int) {imm body, imm part, imm parity}:
        var k = 2 * i + parity
        for j in range(part.start[k], part.start[k + 1]):
            body(part.order[j])

    parallelize(worker, n_items, n_workers)


@always_inline
def _run_partitioned[
    Body: def(Int) -> None
](body: Body, part: Partition, n_workers: Int):
    """Run `body(s)` for every bucketed sample, even slabs first, then odd slabs."""
    _run_slabs(body, part, 0, n_workers)
    _run_slabs(body, part, 1, n_workers)


# ---------------------------------------------------------------------------
# sample_forward: bufs = (image, coords, out)
# ---------------------------------------------------------------------------


def _sample_forward_cpu[
    IL: TensorLayout, CL: TensorLayout, //, ndim: Int, interp: Int, runs: Bool
](img: Tensor[IL], coords: Tensor[CL], dst: F32Ptr, p: InterpParams):
    """`runs`: whether `img` may be channels-last (see `_interp.mojo`)."""

    @always_inline
    def body(s: Int) {imm}:
        _sample_one[ndim, interp, runs=runs](img, coords, dst, s, p)

    _run_chunked(body, p.n, _n_workers(p))


def _sample_forward_as[
    ndim: Int, interp: Int
](
    img: F32Ptr, coords: F32Ptr, dst: F32Ptr, strided: PythonObject, p: InterpParams
) raises:
    """The launch, with its inputs laid out as `p.layout` says.

    Only a STRIDED image can be channels-last (DENSE and UNIT_X fix the x stride
    at one voxel): the others are built without that path, which slowed the
    contiguous 3D backward by ~30% just by being there.
    """
    if p.layout == DENSE:
        _sample_forward_cpu[ndim, interp, False](
            dense_image(img, p), dense_coords[ndim](coords, p), dst, p
        )
    elif p.layout == UNIT_X:
        _sample_forward_cpu[ndim, interp, False](
            unit_x_image(img, strided, p), strided_coords(coords, strided, p), dst, p
        )
    else:
        _sample_forward_cpu[ndim, interp, True](
            strided_image(img, strided, p), strided_coords(coords, strided, p), dst, p
        )


def sample_forward(bufs: PythonObject, params_obj: PythonObject) raises -> PythonObject:
    """Interpolate: samples = image[coords]; bufs = (image, coords, samples)."""
    var p = _read_params(params_obj)
    var strided = params_obj.strided if p.layout != DENSE else PythonObject(None)
    var img = _ptr(bufs[0])
    var coords = _ptr(bufs[1])
    var dst = _ptr(bufs[2])
    if p.ndim == 3:
        if p.interp == NEAREST:
            _sample_forward_as[3, NEAREST](img, coords, dst, strided, p)
        elif p.interp == LINEAR:
            _sample_forward_as[3, LINEAR](img, coords, dst, strided, p)
        else:
            _sample_forward_as[3, CUBIC](img, coords, dst, strided, p)
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _sample_forward_as[2, NEAREST](img, coords, dst, strided, p)
        elif p.interp == LINEAR:
            _sample_forward_as[2, LINEAR](img, coords, dst, strided, p)
        else:
            _sample_forward_as[2, CUBIC](img, coords, dst, strided, p)
    else:
        if p.interp == NEAREST:
            _sample_forward_as[1, NEAREST](img, coords, dst, strided, p)
        elif p.interp == LINEAR:
            _sample_forward_as[1, LINEAR](img, coords, dst, strided, p)
        else:
            _sample_forward_as[1, CUBIC](img, coords, dst, strided, p)
    return PythonObject(0)


# ---------------------------------------------------------------------------
# sample_backward: bufs = (image, coords, grad_samples, grad_image, grad_coords)
# ---------------------------------------------------------------------------


def _sample_backward_cpu[
    IL: TensorLayout,
    CL: TensorLayout,
    SL: TensorLayout,
    //,
    ndim: Int,
    interp: Int,
    runs: Bool,
](
    img: Tensor[IL],
    coords: Tensor[CL],
    gout: Tensor[SL],
    gimg: Tensor[IL],
    gcoords: F32Ptr,
    p: InterpParams,
):
    """`gimg` is the image gradient, laid out like `img` (its stencil's image).
    `runs` as in `_sample_forward_cpu`.

    The tensors are arguments, not locals: a local that only a closure uses is
    not kept alive for it.
    """

    @always_inline
    def body(s: Int) {imm}:
        _sample_backward_one[ndim, interp, atomic=False, runs=runs](
            img, coords, gout, gimg, gcoords, s, p
        )

    if p.need_grad_image == 0:
        # grad_coords only: a gather, every sample owns its output slot
        _run_chunked(body, p.n, _n_workers(p))
        return
    var workers = _n_scatter_workers(p, p.c * p.inner * p.spatial_size())
    if workers <= 1:
        for s in range(p.n):
            body(s)
        return
    # samples outside the image are not visited: their grad_coords stay at the
    # caller's zero initialisation
    var part = _partition[ndim, interp](coords, p, workers)
    _run_partitioned(body, part, workers)


def _sample_backward_as[
    ndim: Int, interp: Int
](
    img: F32Ptr,
    coords: F32Ptr,
    gout: F32Ptr,
    gimg: F32Ptr,
    gcoords: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    """The launch, with its inputs laid out as `p.layout` says."""
    if p.layout == DENSE:
        var t = dense_image(img, p)
        _sample_backward_cpu[ndim, interp, False](
            t, dense_coords[ndim](coords, p), dense_samples(gout, p), Tensor[DenseImage](gimg, t.layout), gcoords, p
        )
    elif p.layout == UNIT_X:
        var t = unit_x_image(img, strided, p)
        _sample_backward_cpu[ndim, interp, False](
            t, strided_coords(coords, strided, p), strided_samples(gout, strided, p), Tensor[UnitXImage](gimg, t.layout), gcoords, p
        )
    else:
        var t = strided_image(img, strided, p)
        _sample_backward_cpu[ndim, interp, True](
            t, strided_coords(coords, strided, p), strided_samples(gout, strided, p), Tensor[StridedImage](gimg, t.layout), gcoords, p
        )


def sample_backward(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Adjoint of `sample_forward`.

    bufs = (image, coords, grad_samples, grad_image, grad_coords). `grad_image`
    has the image's layout and is accumulated into (pre-zeroed by the caller)
    when `need_grad_image`; `grad_coords` is written when `need_grad_coords`.
    Unused outputs may be any valid buffer.
    """
    var p = _read_params(params_obj)
    var strided = params_obj.strided if p.layout != DENSE else PythonObject(None)
    var img = _ptr(bufs[0])
    var coords = _ptr(bufs[1])
    var gout = _ptr(bufs[2])
    var gimg = _ptr(bufs[3])
    var gcoords = _ptr(bufs[4])
    if p.ndim == 3:
        if p.interp == NEAREST:
            _sample_backward_as[3, NEAREST](img, coords, gout, gimg, gcoords, strided, p)
        elif p.interp == LINEAR:
            _sample_backward_as[3, LINEAR](img, coords, gout, gimg, gcoords, strided, p)
        else:
            _sample_backward_as[3, CUBIC](img, coords, gout, gimg, gcoords, strided, p)
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _sample_backward_as[2, NEAREST](img, coords, gout, gimg, gcoords, strided, p)
        elif p.interp == LINEAR:
            _sample_backward_as[2, LINEAR](img, coords, gout, gimg, gcoords, strided, p)
        else:
            _sample_backward_as[2, CUBIC](img, coords, gout, gimg, gcoords, strided, p)
    else:
        if p.interp == NEAREST:
            _sample_backward_as[1, NEAREST](img, coords, gout, gimg, gcoords, strided, p)
        elif p.interp == LINEAR:
            _sample_backward_as[1, LINEAR](img, coords, gout, gimg, gcoords, strided, p)
        else:
            _sample_backward_as[1, CUBIC](img, coords, gout, gimg, gcoords, strided, p)
    return PythonObject(0)


# ---------------------------------------------------------------------------
# insert_forward: bufs = (values, coords, image, weights)
#
# The image is contiguous; the values and coordinates are DENSE or strided.
# ---------------------------------------------------------------------------


def _insert_forward_cpu[
    SL: TensorLayout, CL: TensorLayout, //, ndim: Int, interp: Int
](
    values: Tensor[SL],
    coords: Tensor[CL],
    img: Tensor[DenseImage],
    wimg: F32Ptr,
    p: InterpParams,
):
    @always_inline
    def body(s: Int) {imm}:
        _insert_one[ndim, interp, atomic=False](values, coords, img, wimg, s, p)

    var workers = _n_scatter_workers(
        p, (p.c * p.inner + p.has_weights) * p.spatial_size()
    )
    if workers <= 1:
        for s in range(p.n):
            body(s)
        return
    var part = _partition[ndim, interp](coords, p, workers)
    _run_partitioned(body, part, workers)


def _insert_forward_as[
    ndim: Int, interp: Int
](
    values: F32Ptr,
    coords: F32Ptr,
    img: F32Ptr,
    wimg: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    """The launch, with its inputs laid out as `p.layout` says."""
    if p.layout == DENSE:
        _insert_forward_cpu[ndim, interp](
            dense_samples(values, p),
            dense_coords[ndim](coords, p),
            dense_image(img, p),
            wimg,
            p,
        )
    else:
        _insert_forward_cpu[ndim, interp](
            strided_samples(values, strided, p),
            strided_coords(coords, strided, p),
            dense_image(img, p),
            wimg,
            p,
        )


def insert_forward(bufs: PythonObject, params_obj: PythonObject) raises -> PythonObject:
    """Splat: image += splat(values); weights += splat(1). bufs = (values, coords, image, weights).

    `image` and `weights` are accumulated into IN PLACE (they may already hold
    data). `weights` is only touched when `has_weights`.
    """
    var p = _read_params(params_obj)
    var strided = params_obj.strided if p.layout != DENSE else PythonObject(None)
    var values = _ptr(bufs[0])
    var coords = _ptr(bufs[1])
    var img = _ptr(bufs[2])
    var wimg = _ptr(bufs[3])
    if p.ndim == 3:
        if p.interp == NEAREST:
            _insert_forward_as[3, NEAREST](values, coords, img, wimg, strided, p)
        elif p.interp == LINEAR:
            _insert_forward_as[3, LINEAR](values, coords, img, wimg, strided, p)
        else:
            _insert_forward_as[3, CUBIC](values, coords, img, wimg, strided, p)
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _insert_forward_as[2, NEAREST](values, coords, img, wimg, strided, p)
        elif p.interp == LINEAR:
            _insert_forward_as[2, LINEAR](values, coords, img, wimg, strided, p)
        else:
            _insert_forward_as[2, CUBIC](values, coords, img, wimg, strided, p)
    else:
        if p.interp == NEAREST:
            _insert_forward_as[1, NEAREST](values, coords, img, wimg, strided, p)
        elif p.interp == LINEAR:
            _insert_forward_as[1, LINEAR](values, coords, img, wimg, strided, p)
        else:
            _insert_forward_as[1, CUBIC](values, coords, img, wimg, strided, p)
    return PythonObject(0)


# ---------------------------------------------------------------------------
# insert_backward:
#   bufs = (values, coords, grad_image, grad_weights, grad_values, grad_coords)
# ---------------------------------------------------------------------------


def _insert_backward_cpu[
    SL: TensorLayout, CL: TensorLayout, //, ndim: Int, interp: Int
](
    values: Tensor[SL],
    coords: Tensor[CL],
    gimg: Tensor[DenseImage],
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
    p: InterpParams,
):
    @always_inline
    def body(s: Int) {imm}:
        _insert_backward_one[ndim, interp](
            values, coords, gimg, gwimg, gvalues, gcoords, s, p
        )

    _run_chunked(body, p.n, _n_workers(p))


def _insert_backward_as[
    ndim: Int, interp: Int
](
    values: F32Ptr,
    coords: F32Ptr,
    gimg: F32Ptr,
    gwimg: F32Ptr,
    gvalues: F32Ptr,
    gcoords: F32Ptr,
    strided: PythonObject,
    p: InterpParams,
) raises:
    """The launch, with its inputs laid out as `p.layout` says."""
    if p.layout == DENSE:
        _insert_backward_cpu[ndim, interp](
            dense_samples(values, p),
            dense_coords[ndim](coords, p),
            dense_image(gimg, p),
            gwimg,
            gvalues,
            gcoords,
            p,
        )
    else:
        _insert_backward_cpu[ndim, interp](
            strided_samples(values, strided, p),
            strided_coords(coords, strided, p),
            dense_image(gimg, p),
            gwimg,
            gvalues,
            gcoords,
            p,
        )


def insert_backward(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Adjoint of `insert_forward`.

    bufs = (values, coords, grad_image, grad_weights, grad_values, grad_coords).
    `grad_values` is written when `need_grad_values`, `grad_coords` when
    `need_grad_coords` (using `grad_weights` too when `has_grad_weights`).
    """
    var p = _read_params(params_obj)
    var strided = params_obj.strided if p.layout != DENSE else PythonObject(None)
    var values = _ptr(bufs[0])
    var coords = _ptr(bufs[1])
    var gimg = _ptr(bufs[2])
    var gwimg = _ptr(bufs[3])
    var gvalues = _ptr(bufs[4])
    var gcoords = _ptr(bufs[5])
    if p.ndim == 3:
        if p.interp == NEAREST:
            _insert_backward_as[3, NEAREST](values, coords, gimg, gwimg, gvalues, gcoords, strided, p)
        elif p.interp == LINEAR:
            _insert_backward_as[3, LINEAR](values, coords, gimg, gwimg, gvalues, gcoords, strided, p)
        else:
            _insert_backward_as[3, CUBIC](values, coords, gimg, gwimg, gvalues, gcoords, strided, p)
    elif p.ndim == 2:
        if p.interp == NEAREST:
            _insert_backward_as[2, NEAREST](values, coords, gimg, gwimg, gvalues, gcoords, strided, p)
        elif p.interp == LINEAR:
            _insert_backward_as[2, LINEAR](values, coords, gimg, gwimg, gvalues, gcoords, strided, p)
        else:
            _insert_backward_as[2, CUBIC](values, coords, gimg, gwimg, gvalues, gcoords, strided, p)
    else:
        if p.interp == NEAREST:
            _insert_backward_as[1, NEAREST](values, coords, gimg, gwimg, gvalues, gcoords, strided, p)
        elif p.interp == LINEAR:
            _insert_backward_as[1, LINEAR](values, coords, gimg, gwimg, gvalues, gcoords, strided, p)
        else:
            _insert_backward_as[1, CUBIC](values, coords, gimg, gwimg, gvalues, gcoords, strided, p)
    return PythonObject(0)


# ---------------------------------------------------------------------------
# apply_deformation_field: bufs = (frames, shifts, out, acc)
# ---------------------------------------------------------------------------

# Fewest frame pixels a worker is given; rows are dealt out in this many items
# per worker, to balance rows that cost more (a sample's taps spread over more
# cache lines where the shifts vary more).
comptime MIN_PIXELS_PER_WORKER = 65536
comptime ROW_ITEMS_PER_WORKER = 8


def _fill_columns(x_interval: I32Ptr, x_t: F32Ptr, p: DeformParams):
    """Each column's x knot interval and the position in it."""
    for x in range(Int(p.w)):
        var i = 0
        var t: Float32 = 0.0
        _x_interval(x, p, i, t)
        x_interval[unsafe_offset=x] = Int32(i)
        x_t[unsafe_offset=x] = t


def _deform_cpu[
    kind: Int, interp: Int, write: Bool, sum: Bool
](frames: F32Ptr, shifts: F32Ptr, dst: F32Ptr, acc: F32Ptr, p: DeformParams):
    var h = Int(p.h)
    var wd = Int(p.w)
    # each column's x knot interval and the position in it: the same in every
    # row and frame
    var x_interval = unsafe_alloc[Int32](wd)
    var x_t = unsafe_alloc[Float32](wd)
    var xi = I32Ptr(unsafe_from_address=Int(x_interval))
    var xt = F32Ptr(unsafe_from_address=Int(x_t))
    _fill_columns(xi, xt, p)
    var table_size = 8 * p.intervals()
    var workers = min(Int(p.threads), num_physical_cores())
    var pixels = Int(p.t) * h * wd
    workers = max(min(workers, pixels // MIN_PIXELS_PER_WORKER, h), 1)
    var n_items = min(h, workers * ROW_ITEMS_PER_WORKER)
    var rows_per_item = ceildiv(h, n_items)
    n_items = ceildiv(h, rows_per_item)

    def item(
        ci: Int,
    ) {imm h, imm rows_per_item, imm table_size, imm frames, imm shifts, imm dst, imm acc, imm xi, imm xt, imm p}:
        var table_mem = unsafe_alloc[Float32](table_size)
        var table = F32Ptr(unsafe_from_address=Int(table_mem))
        for y in range(ci * rows_per_item, min(h, (ci + 1) * rows_per_item)):
            deform_row_cpu[kind, interp, write, sum](
                y, frames, shifts, dst, acc, xi, xt, table, p
            )
        table_mem.unsafe_free()

    if workers <= 1:
        for ci in range(n_items):
            item(ci)
    else:
        parallelize(item, n_items, workers)
    x_interval.unsafe_free()
    x_t.unsafe_free()


def _deform_dispatch_output[
    kind: Int, interp: Int
](
    frames: F32Ptr,
    shifts: F32Ptr,
    dst: F32Ptr,
    acc: F32Ptr,
    p: DeformParams,
    write: Bool,
    sum: Bool,
):
    if write and sum:
        _deform_cpu[kind, interp, True, True](frames, shifts, dst, acc, p)
    elif sum:
        _deform_cpu[kind, interp, False, True](frames, shifts, dst, acc, p)
    else:
        _deform_cpu[kind, interp, True, False](frames, shifts, dst, acc, p)


def apply_deformation_field(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Resample frames through per-frame spline shift fields.

    bufs = addresses of (frames, shifts, out, acc); see `_deform.mojo`.
    """
    var p = read_deform_params(params_obj)
    var kind = Int(py=params_obj.spline)
    var interp = Int(py=params_obj.interp)
    var write = Int(py=params_obj.write) != 0
    var sum = Int(py=params_obj.sum) != 0
    if p.t == 0 or p.h == 0 or p.w == 0:
        return PythonObject(0)
    var frames = _ptr(bufs[0])
    var shifts = _ptr(bufs[1])
    var dst = _ptr(bufs[2])
    var acc = _ptr(bufs[3])
    if kind == BSPLINE:
        if interp == LINEAR:
            _deform_dispatch_output[BSPLINE, LINEAR](
                frames, shifts, dst, acc, p, write, sum
            )
        else:
            _deform_dispatch_output[BSPLINE, CUBIC](
                frames, shifts, dst, acc, p, write, sum
            )
    else:
        if interp == LINEAR:
            _deform_dispatch_output[CATMULL_ROM, LINEAR](
                frames, shifts, dst, acc, p, write, sum
            )
        else:
            _deform_dispatch_output[CATMULL_ROM, CUBIC](
                frames, shifts, dst, acc, p, write, sum
            )
    return PythonObject(0)


# ---------------------------------------------------------------------------
# apply_deformation_field_backward:
# bufs = (frames, shifts, grad_out, grad_acc, grad_frames, grad_rows)
#
# Rows write disjoint parts of `grad_rows`, but their samples overlap in
# `grad_frames`. So with a frames gradient, either whole frames are dealt out to
# the workers or, where that would leave many of them idle (few frames), bands
# of rows of one frame at a time: each band scatters into a buffer of its own
# that spans the frame rows it samples, and the buffers are then added up, in
# order. Either way the result does not depend on thread timing.
# ---------------------------------------------------------------------------

# Least fraction of the workers kept busy for whole frames to be dealt out.
comptime MIN_FRAME_EFFICIENCY = 0.8
comptime BANDS_PER_WORKER = 4


def _deform_backward_cpu[
    kind: Int, interp: Int, grad_frames: Bool, grad_shifts: Bool
](
    frames: F32Ptr,
    shifts: F32Ptr,
    grad_out: F32Ptr,
    grad_acc: F32Ptr,
    dst: F32Ptr,
    grad_rows: F32Ptr,
    p: DeformParams,
):
    var T = Int(p.t)
    var h = Int(p.h)
    var wd = Int(p.w)
    var plane = h * wd
    var x_interval = unsafe_alloc[Int32](wd)
    var x_t = unsafe_alloc[Float32](wd)
    var xi = I32Ptr(unsafe_from_address=Int(x_interval))
    var xt = F32Ptr(unsafe_from_address=Int(x_t))
    _fill_columns(xi, xt, p)
    var table_size = 16 * p.intervals()
    var workers = min(Int(p.threads), num_physical_cores())
    workers = max(min(workers, T * plane // MIN_PIXELS_PER_WORKER), 1)

    # rows [y0, y1) of frame f, its gradient written to `out` from row `row0` on
    def run_rows(
        f: Int, y0: Int, y1: Int, out_address: Int, row0: Int
    ) {imm table_size, imm frames, imm shifts, imm grad_out, imm grad_acc, imm grad_rows, imm xi, imm xt, imm p}:
        var table_mem = unsafe_alloc[Float32](table_size)
        var table = F32Ptr(unsafe_from_address=Int(table_mem))
        for y in range(y0, y1):
            deform_backward_row_cpu[kind, interp, grad_frames, grad_shifts](
                f,
                y,
                frames,
                shifts,
                grad_out,
                grad_acc,
                F32Ptr(unsafe_from_address=out_address),
                row0,
                grad_rows,
                xi,
                xt,
                table,
                p,
            )
        table_mem.unsafe_free()

    var rounds = ceildiv(T, workers)
    var efficiency = Float64(T) / Float64(rounds * workers)
    var base = Int(dst)
    if workers == 1:
        for f in range(T):
            var at = base + 4 * f * plane if grad_frames else base
            run_rows(f, 0, h, at, 0)
    elif not grad_frames:
        # nothing shared: items are (frame, rows), as many as balance well
        var bands = min(h, ceildiv(workers * ROW_ITEMS_PER_WORKER, T))
        var rows = ceildiv(h, bands)
        bands = ceildiv(h, rows)

        def band_of_any_frame(
            item: Int,
        ) {imm run_rows, imm bands, imm rows, imm h, imm base}:
            var b = item % bands
            run_rows(item // bands, b * rows, min(h, (b + 1) * rows), base, 0)

        parallelize(band_of_any_frame, T * bands, workers)
    elif efficiency >= MIN_FRAME_EFFICIENCY:

        def whole_frame(f: Int) {imm run_rows, imm h, imm base, imm plane}:
            run_rows(f, 0, h, base + 4 * f * plane, 0)

        parallelize(whole_frame, T, workers)
    else:
        var bands = min(h, workers * BANDS_PER_WORKER)
        var rows = ceildiv(h, bands)
        bands = ceildiv(h, rows)
        var lo = List[Int](length=bands, fill=0)
        var hi = List[Int](length=bands, fill=0)
        var buffers = List[Int](length=bands, fill=0)
        for f in range(T):

            def scatter_band(
                b: Int,
            ) {mut lo, mut hi, mut buffers, imm run_rows, imm f, imm rows, imm h, imm wd, imm table_size, imm shifts, imm xi, imm xt, imm p}:
                var y0 = b * rows
                var y1 = min(h, y0 + rows)
                var first = h
                var last = 0
                var table_mem = unsafe_alloc[Float32](table_size)
                var table = F32Ptr(unsafe_from_address=Int(table_mem))
                for y in range(y0, y1):
                    row_tap_range[kind](
                        f, y, shifts, xi, xt, table, p, first, last
                    )
                table_mem.unsafe_free()
                var size = (last - first) * wd
                var mem = unsafe_alloc[Float32](size)
                for j in range(size):
                    mem[unsafe_offset=j] = 0.0
                run_rows(f, y0, y1, Int(mem), first)
                lo[b] = first
                hi[b] = last
                buffers[b] = Int(mem)

            def add_bands(
                b: Int,
            ) {imm lo, imm hi, imm buffers, imm f, imm rows, imm bands, imm h, imm wd, imm dst, imm plane}:
                for other in range(bands):
                    var src = F32Ptr(unsafe_from_address=buffers[other])
                    var begin = max(b * rows, lo[other])
                    var end = min(min(h, (b + 1) * rows), hi[other])
                    for y in range(begin, end):
                        var to = dst.unsafe_offset(f * plane + y * wd)
                        var row = src.unsafe_offset((y - lo[other]) * wd)
                        for x in range(wd):
                            to[unsafe_offset=x] += row[unsafe_offset=x]

            parallelize(scatter_band, bands, workers)
            parallelize(add_bands, bands, workers)
            for b in range(bands):
                F32Ptr(unsafe_from_address=buffers[b]).unsafe_free()
    x_interval.unsafe_free()
    x_t.unsafe_free()


def _deform_backward_dispatch[
    kind: Int, interp: Int
](
    frames: F32Ptr,
    shifts: F32Ptr,
    grad_out: F32Ptr,
    grad_acc: F32Ptr,
    dst: F32Ptr,
    grad_rows: F32Ptr,
    p: DeformParams,
    need_frames: Bool,
    need_shifts: Bool,
):
    if need_frames and need_shifts:
        _deform_backward_cpu[kind, interp, True, True](
            frames, shifts, grad_out, grad_acc, dst, grad_rows, p
        )
    elif need_frames:
        _deform_backward_cpu[kind, interp, True, False](
            frames, shifts, grad_out, grad_acc, dst, grad_rows, p
        )
    else:
        _deform_backward_cpu[kind, interp, False, True](
            frames, shifts, grad_out, grad_acc, dst, grad_rows, p
        )


def apply_deformation_field_backward(
    bufs: PythonObject, params_obj: PythonObject
) raises -> PythonObject:
    """Adjoint of `apply_deformation_field`; see `_deform_grad.mojo`.

    bufs = addresses of (frames, shifts, grad_out, grad_acc, grad_frames,
    grad_rows).
    """
    var p = read_deform_params(params_obj)
    if p.t == 0 or p.h == 0 or p.w == 0:
        return PythonObject(0)
    var kind = Int(py=params_obj.spline)
    var interp = Int(py=params_obj.interp)
    var need_frames = Int(py=params_obj.need_grad_frames) != 0
    var need_shifts = Int(py=params_obj.need_grad_shifts) != 0
    var frames = _ptr(bufs[0])
    var shifts = _ptr(bufs[1])
    var grad_out = _ptr(bufs[2])
    var grad_acc = _ptr(bufs[3])
    var dst = _ptr(bufs[4])
    var grad_rows = _ptr(bufs[5])
    if kind == BSPLINE:
        if interp == LINEAR:
            _deform_backward_dispatch[BSPLINE, LINEAR](
                frames, shifts, grad_out, grad_acc, dst, grad_rows, p, need_frames, need_shifts
            )
        else:
            _deform_backward_dispatch[BSPLINE, CUBIC](
                frames, shifts, grad_out, grad_acc, dst, grad_rows, p, need_frames, need_shifts
            )
    else:
        if interp == LINEAR:
            _deform_backward_dispatch[CATMULL_ROM, LINEAR](
                frames, shifts, grad_out, grad_acc, dst, grad_rows, p, need_frames, need_shifts
            )
        else:
            _deform_backward_dispatch[CATMULL_ROM, CUBIC](
                frames, shifts, grad_out, grad_acc, dst, grad_rows, p, need_frames, need_shifts
            )
    return PythonObject(0)


@export
def PyInit_image_interpolation_cpu() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("image_interpolation_cpu")
        m.def_function[sample_forward](
            "sample_forward", docstring="Interpolate an image at coordinates (CPU)."
        )
        m.def_function[sample_backward](
            "sample_backward", docstring="Adjoint of sample_forward (CPU)."
        )
        m.def_function[insert_forward](
            "insert_forward", docstring="Splat values into an image (CPU)."
        )
        m.def_function[insert_backward](
            "insert_backward", docstring="Adjoint of insert_forward (CPU)."
        )
        m.def_function[apply_deformation_field](
            "apply_deformation_field",
            docstring="Resample frames through spline shift fields (CPU).",
        )
        m.def_function[apply_deformation_field_backward](
            "apply_deformation_field_backward",
            docstring="Adjoint of apply_deformation_field (CPU).",
        )
        return m.finalize()
    except e:
        abort(String("failed to create image_interpolation_cpu module: ", e))
