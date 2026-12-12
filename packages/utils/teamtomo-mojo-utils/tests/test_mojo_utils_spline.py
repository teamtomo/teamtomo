"""The shared spline code, ``teamtomo_spline.mojo``, built into a test module.

Built with the real compiler, so these need ``mojo`` (a few seconds on the
first run; the build is cached). The module evaluates a spline grid at points
with ``contract`` and scatters into one with ``scatter``, and evaluates a row
through ``interval_polynomial``. The values are checked against a direct
float64 implementation of torch-cubic-spline-grids' semantics (padding the grid
by linear extrapolation), and the scatter against the contraction (adjoint).
"""

import itertools

import pytest
import torch

from teamtomo_mojo_utils import MOJO_INCLUDE_DIR, MojoNotInstalledError, build

ROOT_FILE = """
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from teamtomo_spline import (
    BSPLINE,
    CATMULL_ROM,
    F32Ptr,
    I4,
    W4,
    axis_weights,
    contract,
    fold_taps,
    fold_taps_adjoint,
    interval_polynomial,
    interval_polynomial_adjoint,
    knot_interval,
    scatter,
)


def _ptr(t: PythonObject) raises -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(py=t.data_ptr()))


def _points[
    ndim: Int, kind: Int, adjoint: Bool
](grid: F32Ptr, coords: F32Ptr, values: F32Ptr, n: Int, res: List[Int]):
    var size = 1
    for a in range(ndim):
        size *= res[a]
    for s in range(n):
        var w = Array[W4, ndim](fill=W4(0))
        var offsets = Array[I4, ndim](fill=I4(0))
        var stride = 1
        comptime for j in range(ndim):
            comptime a = ndim - 1 - j
            var wa = W4(0)
            var oa = I4(0)
            axis_weights[kind](
                coords[unsafe_offset=s * ndim + a], res[a], stride, wa, oa
            )
            w[a] = wa
            offsets[a] = oa
            stride *= res[a]
        comptime if adjoint:
            scatter[ndim, False](grid, 0, values[unsafe_offset=s], w, offsets)
        else:
            values[unsafe_offset=s] = contract[ndim](grid, 0, w, offsets)


def _run[adjoint: Bool](
    grid: F32Ptr, coords: F32Ptr, values: F32Ptr, n: Int, kind: Int, res: List[Int]
):
    var ndim = len(res)
    if kind == BSPLINE:
        if ndim == 1:
            _points[1, BSPLINE, adjoint](grid, coords, values, n, res)
        elif ndim == 2:
            _points[2, BSPLINE, adjoint](grid, coords, values, n, res)
        else:
            _points[3, BSPLINE, adjoint](grid, coords, values, n, res)
    else:
        if ndim == 1:
            _points[1, CATMULL_ROM, adjoint](grid, coords, values, n, res)
        elif ndim == 2:
            _points[2, CATMULL_ROM, adjoint](grid, coords, values, n, res)
        else:
            _points[3, CATMULL_ROM, adjoint](grid, coords, values, n, res)


def evaluate(
    grid: PythonObject, coords: PythonObject, values: PythonObject, kind: PythonObject
) raises -> PythonObject:
    var res = List[Int]()
    for d in grid.shape:
        res.append(Int(py=d))
    var n = Int(py=coords.shape[0])
    _run[False](_ptr(grid), _ptr(coords), _ptr(values), n, Int(py=kind), res)
    return PythonObject(0)


def scatter_into(
    grid: PythonObject, coords: PythonObject, values: PythonObject, kind: PythonObject
) raises -> PythonObject:
    var res = List[Int]()
    for d in grid.shape:
        res.append(Int(py=d))
    var n = Int(py=coords.shape[0])
    _run[True](_ptr(grid), _ptr(coords), _ptr(values), n, Int(py=kind), res)
    return PythonObject(0)


def evaluate_by_interval(
    points: PythonObject, coords: PythonObject, values: PythonObject, kind: PythonObject
) raises -> PythonObject:
    var p = _ptr(points)
    var u = _ptr(coords)
    var out = _ptr(values)
    var n = Int(py=points.shape[0])
    for s in range(Int(py=coords.shape[0])):
        var i = 0
        var t: Float32 = 0.0
        knot_interval(u[unsafe_offset=s], n, i, t)
        var v = W4(0)
        comptime for k in range(4):
            v[k] = p[unsafe_offset=min(max(i - 1 + k, 0), n - 1)]
        var c: W4
        if Int(py=kind) == BSPLINE:
            c = interval_polynomial[BSPLINE](fold_taps(v, i, n))
        else:
            c = interval_polynomial[CATMULL_ROM](fold_taps(v, i, n))
        out[unsafe_offset=s] = ((c[3] * t + c[2]) * t + c[1]) * t + c[0]
    return PythonObject(0)


def scatter_by_interval(
    points: PythonObject, coords: PythonObject, values: PythonObject, kind: PythonObject
) raises -> PythonObject:
    var p = _ptr(points)
    var u = _ptr(coords)
    var g = _ptr(values)
    var n = Int(py=points.shape[0])
    for s in range(Int(py=coords.shape[0])):
        var i = 0
        var t: Float32 = 0.0
        knot_interval(u[unsafe_offset=s], n, i, t)
        var c = g[unsafe_offset=s] * W4(1.0, t, t * t, t * t * t)
        var v: W4
        if Int(py=kind) == BSPLINE:
            v = fold_taps_adjoint(interval_polynomial_adjoint[BSPLINE](c), i, n)
        else:
            v = fold_taps_adjoint(interval_polynomial_adjoint[CATMULL_ROM](c), i, n)
        comptime for k in range(4):
            p[unsafe_offset=min(max(i - 1 + k, 0), n - 1)] += v[k]
    return PythonObject(0)


@export
def PyInit_spline_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("spline_test")
        m.def_function[evaluate]("evaluate")
        m.def_function[scatter_into]("scatter_into")
        m.def_function[evaluate_by_interval]("evaluate_by_interval")
        m.def_function[scatter_by_interval]("scatter_by_interval")
        return m.finalize()
    except e:
        abort(String("failed to create spline_test: ", e))
"""

KINDS = {"bspline": 0, "catmull_rom": 1}
BASIS = {
    "bspline": torch.tensor(
        [[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1]],
        dtype=torch.float64,
    )
    / 6,
    "catmull_rom": torch.tensor(
        [[0, 2, 0, 0], [-1, 0, 1, 0], [2, -5, 4, -1], [-1, 3, -3, 1]],
        dtype=torch.float64,
    )
    / 2,
}


def _mojo_installed():
    try:
        build.effective_target()
    except MojoNotInstalledError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _mojo_installed(), reason="needs mojo")


@pytest.fixture(scope="module")
def module(tmp_path_factory):
    source_dir = tmp_path_factory.mktemp("spline_test")
    (source_dir / "spline_test.mojo").write_text(ROOT_FILE)
    return build.load_extension("spline_test", source_dir, [MOJO_INCLUDE_DIR])


def _reference_1d(points, u, kind):
    """Spline of 1D control points ``points`` at ``u`` (float64, padded grid)."""
    n = len(points)
    if n == 1:
        return points.expand(len(u))
    padded = torch.cat(
        [2 * points[:1] - points[1:2], points, 2 * points[-1:] - points[-2:-1]]
    )
    x = u.clamp(0, 1) * (n - 1)
    i = torch.clamp(torch.floor(x), max=n - 2).long()
    t = x - i
    powers = torch.stack([torch.ones_like(t), t, t**2, t**3], -1)
    weights = powers @ BASIS[kind]
    taps = padded[i[:, None] + torch.arange(4)]  # padded index i + k = p[i - 1 + k]
    return (weights * taps).sum(-1)


def _reference(grid, coords, kind):
    """Tensor-product spline at each point: one axis at a time, last axis first."""
    values = []
    for point in coords:
        g = grid
        for a in reversed(range(grid.ndim)):
            g = _reference_1d_along_last(g, point[a], kind)
        values.append(g)
    return torch.stack(values)


def _reference_1d_along_last(g, u, kind):
    flat = g.reshape(-1, g.shape[-1])
    out = torch.stack([_reference_1d(row, u[None], kind)[0] for row in flat])
    return out.reshape(g.shape[:-1])


SHAPES = [(1,), (2,), (5,), (2, 3), (4, 1), (3, 4, 5), (1, 6, 2)]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_contract_matches_reference(module, kind, shape):
    generator = torch.Generator().manual_seed(0)
    grid = torch.randn(shape, generator=generator, dtype=torch.float64)
    # spill past [0, 1] (clamped) and hit the knots and ends exactly
    coords = torch.rand((64, len(shape)), generator=generator, dtype=torch.float64)
    coords = coords * 1.2 - 0.1
    coords[:4] = torch.tensor([0.0, 1.0, 0.5, 1 / 3])[:, None]
    values = torch.empty(64, dtype=torch.float32)
    module.evaluate(grid.float(), coords.float(), values, KINDS[kind])
    expected = _reference(grid, coords.float().double(), kind)
    torch.testing.assert_close(values.double(), expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4)], ids=str)
def test_scatter_is_the_adjoint_of_contract(module, kind, shape):
    generator = torch.Generator().manual_seed(1)
    coords = torch.rand((50, len(shape)), generator=generator)
    grid = torch.randn(shape, generator=generator)
    cotangent = torch.randn(50, generator=generator)
    values = torch.empty(50)
    module.evaluate(grid, coords, values, KINDS[kind])
    scattered = torch.zeros(shape)
    module.scatter_into(scattered, coords, cotangent, KINDS[kind])
    # <A g, c> == <g, A^T c>
    torch.testing.assert_close(
        (values * cotangent).sum(), (grid * scattered).sum(), atol=1e-4, rtol=1e-5
    )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [2, 3, 7])
def test_interval_polynomial_matches_contract(module, kind, n):
    generator = torch.Generator().manual_seed(2)
    points = torch.randn(n, generator=generator)
    u = torch.cat([torch.linspace(0, 1, 101), torch.tensor([-0.5, 1.5])])
    by_interval = torch.empty_like(u)
    module.evaluate_by_interval(points, u, by_interval, KINDS[kind])
    contracted = torch.empty_like(u)
    module.evaluate(points, u[:, None].contiguous(), contracted, KINDS[kind])
    torch.testing.assert_close(by_interval, contracted, atol=1e-5, rtol=0)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [2, 3, 7])
def test_interval_polynomial_adjoint_matches_scatter(module, kind, n):
    generator = torch.Generator().manual_seed(4)
    u = torch.cat([torch.linspace(0, 1, 101), torch.tensor([-0.5, 1.5])])
    cotangent = torch.randn(len(u), generator=generator)
    by_interval = torch.zeros(n)
    module.scatter_by_interval(by_interval, u, cotangent, KINDS[kind])
    scattered = torch.zeros(n)
    module.scatter_into(scattered, u[:, None].contiguous(), cotangent, KINDS[kind])
    torch.testing.assert_close(by_interval, scattered, atol=2e-5, rtol=0)


def test_reference_matches_torch_cubic_spline_grids():
    """The test's own reference is torch-cubic-spline-grids' spline."""
    grids = pytest.importorskip("torch_cubic_spline_grids")
    generator = torch.Generator().manual_seed(3)
    for kind, cls in (
        ("bspline", grids.CubicBSplineGrid2d),
        ("catmull_rom", grids.CubicCatmullRomGrid2d),
    ):
        for shape in itertools.product((1, 2, 5), (3, 4)):
            data = torch.randn(shape, dtype=torch.float64, generator=generator)
            coords = torch.rand((20, 2), dtype=torch.float64, generator=generator)
            with torch.no_grad():
                expected = cls.from_grid_data(data[None].float())(coords.float())
            torch.testing.assert_close(
                _reference(data, coords.float().double(), kind),
                expected.reshape(-1).double(),
                atol=5e-5,  # torch-cubic-spline-grids evaluates in float32
                rtol=0,
            )
