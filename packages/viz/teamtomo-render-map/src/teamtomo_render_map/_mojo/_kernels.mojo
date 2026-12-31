"""The GPU kernels. Each has a torch reference in `marching_cubes.py` or `raster.py`.

- `count_rows_kernel` and `emit_rows_kernel`, one thread per row of voxels: marching
  cubes in two passes, after the flying edges algorithm (Schroeder et al., 2015).
- `depth_kernel` and `color_kernel`, one thread per view and triangle: rasterise the
  nearest depth, then the colours of the triangles that have it. Views that share an
  image are copies of the mesh in one scene.
- `light_kernel`, one thread per vertex: how much light reaches it, from depth maps.
"""

from std.atomic import Atomic, Ordering
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.math import ceil, floor, max, min, sqrt
from std.memory import MutOpaquePointer

from max.gpu import global_idx

comptime F32Ptr = Pointer[Scalar[DType.float32], UntrackedOrigin[mut=True]]
comptime I32Ptr = Pointer[Scalar[DType.int32], UntrackedOrigin[mut=True]]
comptime F4 = SIMD[DType.float32, 4]
comptime BLOCK = 256
comptime DEPTH_SCALE = Float32(1073741824.0)  # 2^30


@fieldwise_init
struct Sizes(Copyable, DevicePassable, Movable):
    """Four array sizes and a number; each kernel says what they are."""

    comptime device_type = Self

    var a: Int64
    var b: Int64
    var c: Int64
    var d: Int64
    var value: Float32

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)

    @staticmethod
    def get_type_name() -> String:
        return "Sizes"


@always_inline
def _corners(volume: F32Ptr, i: Int, h_step: Int, d_step: Int, level: Float32) -> Int32:
    """Which of the voxels at `i` in rows (z, y), (z, y+1), (z+1, y), (z+1, y+1) are in.

    One bit each, at 0, 2, 4 and 6: the corners of a cell with x = 0.
    """
    var bits = Int32(0)
    if volume[unsafe_offset=i] > level:
        bits |= 1
    if volume[unsafe_offset=i + h_step] > level:
        bits |= 4
    if volume[unsafe_offset=i + d_step] > level:
        bits |= 16
    if volume[unsafe_offset=i + d_step + h_step] > level:
        bits |= 64
    return bits


def count_rows_kernel(
    volume: F32Ptr,  # (d, h, w)
    triangles: I32Ptr,  # (256,) triangles of each case
    counts: I32Ptr,  # out (d * h, 4) cut edges along x, y, z and triangles
    p: Sizes,  # d, h, w, -, level
):
    var row = global_idx.x
    var d = Int(p.a)
    var h = Int(p.b)
    var w = Int(p.c)
    if row >= d * h:
        return
    # a row at the far side of the volume is its own neighbour: no edge there is cut
    var h_step = w if row % h + 1 < h else 0
    var d_step = h * w if row // h + 1 < d else 0
    var cells = h_step != 0 and d_step != 0
    var nx = Int32(0)
    var ny = Int32(0)
    var nz = Int32(0)
    var nt = Int32(0)
    var i = row * w
    var here = _corners(volume, i, h_step, d_step, p.value)
    for x in range(w):
        ny += (here ^ (here >> 2)) & 1
        nz += (here ^ (here >> 4)) & 1
        if x + 1 == w:
            break
        var next = _corners(volume, i + x + 1, h_step, d_step, p.value)
        nx += (here ^ next) & 1
        var cell = here | (next << 1)
        if cells and cell != 0 and cell != 255:
            nt += triangles[unsafe_offset=Int(cell)]
        here = next
    counts[unsafe_offset=4 * row] = nx
    counts[unsafe_offset=4 * row + 1] = ny
    counts[unsafe_offset=4 * row + 2] = nz
    counts[unsafe_offset=4 * row + 3] = nt


@always_inline
def _gradient(volume: F32Ptr, z: Int, y: Int, x: Int, d: Int, h: Int, w: Int) -> F4:
    """Central differences at a voxel, zyx0, one-sided at the faces of the volume."""
    var i = (z * h + y) * w + x
    var z0 = h * w if z > 0 else 0
    var z1 = h * w if z + 1 < d else 0
    var y0 = w if y > 0 else 0
    var y1 = w if y + 1 < h else 0
    var x0 = 1 if x > 0 else 0
    var x1 = 1 if x + 1 < w else 0
    return F4(
        (volume[unsafe_offset=i + z1] - volume[unsafe_offset=i - z0])
        * (Float32(0.5) if z0 != 0 and z1 != 0 else Float32(1)),
        (volume[unsafe_offset=i + y1] - volume[unsafe_offset=i - y0])
        * (Float32(0.5) if y0 != 0 and y1 != 0 else Float32(1)),
        (volume[unsafe_offset=i + x1] - volume[unsafe_offset=i - x0])
        * (Float32(0.5) if x0 != 0 and x1 != 0 else Float32(1)),
        0,
    )


@always_inline
def _emit_vertex[
    axis: Int
](
    volume: F32Ptr,
    vertices: F32Ptr,
    normals: F32Ptr,
    index: Int32,
    z: Int,
    y: Int,
    x: Int,
    d: Int,
    h: Int,
    w: Int,
    level: Float32,
):
    """Write the point where the surface cuts the edge that leaves a voxel."""
    comptime oz = 1 if axis == 0 else 0
    comptime oy = 1 if axis == 1 else 0
    comptime ox = 1 if axis == 2 else 0
    var a = volume[unsafe_offset=(z * h + y) * w + x]
    var b = volume[unsafe_offset=((z + oz) * h + y + oy) * w + x + ox]
    var t = (level - a) / (b - a)
    var g = (1 - t) * _gradient(volume, z, y, x, d, h, w) + t * _gradient(
        volume, z + oz, y + oy, x + ox, d, h, w
    )
    var length = sqrt((g * g).reduce_add())
    var scale = -1 / length if length > 0 else Float32(0)
    var o = 3 * Int(index)
    vertices[unsafe_offset=o] = Float32(z) + t * Float32(oz)
    vertices[unsafe_offset=o + 1] = Float32(y) + t * Float32(oy)
    vertices[unsafe_offset=o + 2] = Float32(x) + t * Float32(ox)
    normals[unsafe_offset=o] = g[0] * scale
    normals[unsafe_offset=o + 1] = g[1] * scale
    normals[unsafe_offset=o + 2] = g[2] * scale


def emit_rows_kernel(
    volume: F32Ptr,  # (d, h, w)
    triangles: I32Ptr,  # (256,) triangles of each case
    edges: I32Ptr,  # (256, 5, 3) their edges
    counts: I32Ptr,  # (d * h, 4)
    first: I32Ptr,  # (d * h, 4) index of a row's first vertex of each kind, triangle
    vertices: F32Ptr,  # out (v, 3)
    normals: F32Ptr,  # out (v, 3)
    faces: I32Ptr,  # out (f, 3)
    p: Sizes,  # d, h, w, -, level
):
    var row = global_idx.x
    var d = Int(p.a)
    var h = Int(p.b)
    var w = Int(p.c)
    if row >= d * h:
        return
    var c = 4 * row
    if (
        counts[unsafe_offset=c]
        + counts[unsafe_offset=c + 1]
        + counts[unsafe_offset=c + 2]
        + counts[unsafe_offset=c + 3]
        == 0
    ):
        return
    var z = row // h
    var y = row % h
    var h_step = w if y + 1 < h else 0
    var d_step = h * w if z + 1 < d else 0
    var cells = h_step != 0 and d_step != 0
    var up = 4 if h_step != 0 else 0
    var over = 4 * h if d_step != 0 else 0
    # the next vertex of the edges along x in the four rows, along y in the rows at
    # z and z + 1, and along z in the rows at y and y + 1
    var x0 = first[unsafe_offset=c]
    var x1 = first[unsafe_offset=c + up]
    var x2 = first[unsafe_offset=c + over]
    var x3 = first[unsafe_offset=c + over + up]
    var y0 = first[unsafe_offset=c + 1]
    var y1 = first[unsafe_offset=c + over + 1]
    var z0 = first[unsafe_offset=c + 2]
    var z1 = first[unsafe_offset=c + up + 2]
    var face = Int(first[unsafe_offset=c + 3])
    var i = row * w
    var here = _corners(volume, i, h_step, d_step, p.value)
    for x in range(w):
        var cut_y0 = (here ^ (here >> 2)) & 1
        var cut_z0 = (here ^ (here >> 4)) & 1
        if cut_y0 != 0:
            _emit_vertex[1](volume, vertices, normals, y0, z, y, x, d, h, w, p.value)
        if cut_z0 != 0:
            _emit_vertex[0](volume, vertices, normals, z0, z, y, x, d, h, w, p.value)
        if x + 1 == w:
            break
        var next = _corners(volume, i + x + 1, h_step, d_step, p.value)
        var cut_x = here ^ next
        if cut_x & 1 != 0:
            _emit_vertex[2](volume, vertices, normals, x0, z, y, x, d, h, w, p.value)
        var cell = here | (next << 1)
        var y0_next = y0 + cut_y0
        var z0_next = z0 + cut_z0
        var y1_next = y1 + (((here >> 4) ^ (here >> 6)) & 1)
        var z1_next = z1 + (((here >> 2) ^ (here >> 6)) & 1)
        if cells and cell != 0 and cell != 255:
            var n = Int(triangles[unsafe_offset=Int(cell)])
            for k in range(3 * n):
                var e = edges[unsafe_offset=15 * Int(cell) + k]
                var v: Int32
                if e < 4:
                    v = x0 if e == 0 else (x1 if e == 1 else (x2 if e == 2 else x3))
                elif e < 8:
                    v = (y0 if e == 4 else y0_next) if e < 6 else (
                        y1 if e == 6 else y1_next
                    )
                else:
                    v = (z0 if e == 8 else z0_next) if e < 10 else (
                        z1 if e == 10 else z1_next
                    )
                faces[unsafe_offset=3 * face + k] = v
            face += n
        x0 += cut_x & 1
        x1 += (cut_x >> 2) & 1
        x2 += (cut_x >> 4) & 1
        x3 += (cut_x >> 6) & 1
        y0 = y0_next
        y1 = y1_next
        z0 = z0_next
        z1 = z1_next
        here = next


@always_inline
def _project(vertices: F32Ptr, views: F32Ptr, vertex: Int, view: Int) -> F4:
    """Depth, row and column of a vertex in a view."""
    var o = 3 * vertex
    var m = 12 * view
    var z = vertices[unsafe_offset=o]
    var y = vertices[unsafe_offset=o + 1]
    var x = vertices[unsafe_offset=o + 2]
    var out = F4(0)
    comptime for i in range(3):
        out[i] = (
            views[unsafe_offset=m + 4 * i] * z
            + views[unsafe_offset=m + 4 * i + 1] * y
            + views[unsafe_offset=m + 4 * i + 2] * x
            + views[unsafe_offset=m + 4 * i + 3]
        )
    return out


@always_inline
def _raster[
    color: Bool
](
    vertices: F32Ptr,
    faces: I32Ptr,
    views: F32Ptr,
    depth: I32Ptr,
    colors: F32Ptr,
    image: F32Ptr,
    p: Sizes,
):
    var i = global_idx.x
    var n_faces = Int(p.b)
    var h = Int(p.c)
    var w = Int(p.d)
    if i >= Int(p.a) * n_faces:
        return
    var view = i // n_faces
    var first_row = 0 if p.value != 0 else view * h
    var f = 3 * (i % n_faces)
    var i0 = Int(faces[unsafe_offset=f])
    var i1 = Int(faces[unsafe_offset=f + 1])
    var i2 = Int(faces[unsafe_offset=f + 2])
    var a = _project(vertices, views, i0, view)
    var b = _project(vertices, views, i1, view)
    var c = _project(vertices, views, i2, view)
    var area = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])
    if area == 0:
        return
    var top = max(Int(ceil(min(a[1], min(b[1], c[1])))), 0)
    var bottom = min(Int(floor(max(a[1], max(b[1], c[1])))), h - 1)
    var left = max(Int(ceil(min(a[2], min(b[2], c[2])))), 0)
    var right = min(Int(floor(max(a[2], max(b[2], c[2])))), w - 1)
    var near = min(a[0], min(b[0], c[0]))
    var far = max(a[0], max(b[0], c[0]))
    for row in range(top, bottom + 1):
        for column in range(left, right + 1):
            var y = Float32(row)
            var x = Float32(column)
            var wa = (
                (b[1] - y) * (c[2] - x) - (b[2] - x) * (c[1] - y)
            ) / area
            var wb = (
                (c[1] - y) * (a[2] - x) - (c[2] - x) * (a[1] - y)
            ) / area
            var wc = 1 - wa - wb
            # the tolerance closes pinholes between triangles that share an edge
            if wa < -1e-4 or wb < -1e-4 or wc < -1e-4:
                continue
            var value = min(max(wa * a[0] + wb * b[0] + wc * c[0], near), far)
            var stored = Int32(min(max(value, 0), 1) * DEPTH_SCALE)
            var pixel = (first_row + row) * w + column
            comptime if color:
                if depth[unsafe_offset=pixel] == stored:
                    comptime for k in range(3):
                        image[unsafe_offset=3 * pixel + k] = (
                            wa * colors[unsafe_offset=3 * i0 + k]
                            + wb * colors[unsafe_offset=3 * i1 + k]
                            + wc * colors[unsafe_offset=3 * i2 + k]
                        )
            else:
                Atomic.min[ordering=Ordering.relaxed](
                    depth.unsafe_offset(pixel), stored
                )


def depth_kernel(
    vertices: F32Ptr,  # (v, 3) zyx
    faces: I32Ptr,  # (f, 3)
    views: F32Ptr,  # (n, 3, 4) zyx1 to depth, row, column
    depth: I32Ptr,  # in and out (n or 1, h, w), nearest depth times 2^30
    p: Sizes,  # n, f, h, w, whether all views share one image
):
    _raster[False](vertices, faces, views, depth, vertices, vertices, p)


def color_kernel(
    vertices: F32Ptr,  # (v, 3) zyx
    faces: I32Ptr,  # (f, 3)
    views: F32Ptr,  # (n, 3, 4) zyx1 to depth, row, column
    depth: I32Ptr,  # (n or 1, h, w) from `depth_kernel`
    colors: F32Ptr,  # (v, 3)
    image: F32Ptr,  # in and out (n or 1, h, w, 3)
    p: Sizes,  # n, f, h, w, whether all views share one image
):
    _raster[True](vertices, faces, views, depth, colors, image, p)


def light_kernel(
    vertices: F32Ptr,  # (v, 3) zyx
    normals: F32Ptr,  # (v, 3)
    views: F32Ptr,  # (n, 3, 4) zyx1 to depth, row, column
    directions: F32Ptr,  # (n, 3) unit vectors, the way the light travels
    depth: I32Ptr,  # (n, h, w)
    light: F32Ptr,  # out (v,)
    p: Sizes,  # n, v, h, w, bias
):
    var i = global_idx.x
    if i >= Int(p.b):
        return
    var h = Int(p.c)
    var w = Int(p.d)
    var total = Float32(0)
    for view in range(Int(p.a)):
        var facing = Float32(0)
        comptime for k in range(3):
            facing -= (
                normals[unsafe_offset=3 * i + k] * directions[unsafe_offset=3 * view + k]
            )
        if facing <= 0:
            continue
        var q = _project(vertices, views, i, view)
        var limit = Int32(min(max(q[0] - p.value, 0), 1) * DEPTH_SCALE)
        var y0 = floor(q[1])
        var x0 = floor(q[2])
        var fy = q[1] - y0
        var fx = q[2] - x0
        var lit = Float32(0)
        for corner in range(4):
            var y = min(max(Int(y0) + (corner >> 1), 0), h - 1)
            var x = min(max(Int(x0) + (corner & 1), 0), w - 1)
            if depth[unsafe_offset=(view * h + y) * w + x] >= limit:
                lit += (fy if corner >> 1 == 1 else 1 - fy) * (
                    fx if corner & 1 == 1 else 1 - fx
                )
        total += facing * lit
    # an unshadowed point sees a mean cosine of 1/4 over the sphere
    light[unsafe_offset=i] = total / (0.25 * Float32(Int(p.a)))
