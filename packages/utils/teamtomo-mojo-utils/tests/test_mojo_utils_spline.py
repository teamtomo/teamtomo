"""The shared spline code, ``teamtomo_spline.mojo``, built into a test module.

Built with the real compiler, so these need ``mojo`` (a few seconds on the
first run; the build is cached). ``_mojo/spline_test.mojo`` evaluates a spline
grid at points with ``contract``, scatters into one with ``scatter``, and
evaluates a row through ``interval_polynomial``.
The values are checked against a direct float64 implementation of
torch-cubic-spline-grids' semantics (padding the grid by linear extrapolation),
and the scatter against the contraction (adjoint).
"""

import itertools
import pathlib

import pytest
import torch

from teamtomo_mojo_utils import MOJO_INCLUDE_DIR, MojoNotInstalledError, build

MOJO_DIR = pathlib.Path(__file__).parent / "_mojo"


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
def module():
    return build.load_extension("spline_test", MOJO_DIR, [MOJO_INCLUDE_DIR])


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
