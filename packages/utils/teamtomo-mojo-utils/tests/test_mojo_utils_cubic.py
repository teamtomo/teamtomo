"""The shared Keys cubic weights, ``teamtomo_cubic.mojo``, built into a test module.

Built with the real compiler, so these need ``mojo``. The module evaluates the
shared weights (``keys_weight``, ``keys_weight_derivative``, ``keys_taps``,
``keys_taps_derivative``) next to verbatim copies of the per-package versions
they replaced: torch-fourier-slice's (a = -0.5, expanded polynomials) and
torch-image-interpolation's (a = -0.75, Horner; and its ``KEYS_*`` tap cubics).
The shared weights must match those to float32 rounding (bit for bit for
torch-image-interpolation, whose form they keep), and a float64 reference.
"""

import pytest
import torch

from teamtomo_mojo_utils import MOJO_INCLUDE_DIR, MojoNotInstalledError, build

ROOT_FILE = """
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from teamtomo_cubic import (
    keys_taps,
    keys_taps_derivative,
    keys_weight,
    keys_weight_derivative,
)

comptime F32Ptr = Pointer[Scalar[DType.float32], UntrackedOrigin[mut=True]]
comptime W4 = SIMD[DType.float32, 4]


# torch-fourier-slice's weights before the shared module (a = -0.5)
def _tfs_old(s_in: Float32) -> Float32:
    var s = -s_in if s_in < 0 else s_in
    var a: Float32 = -0.5
    if s <= 1.0:
        return (a + 2.0) * s * s * s - (a + 3.0) * s * s + 1.0
    if s <= 2.0:
        return a * s * s * s - 5.0 * a * s * s + 8.0 * a * s - 4.0 * a
    return 0.0


def _tfs_old_derivative(s_in: Float32) -> Float32:
    var sign: Float32 = -1.0 if s_in < 0 else 1.0
    var s = -s_in if s_in < 0 else s_in
    var a: Float32 = -0.5
    if s <= 1.0:
        return sign * (3.0 * (a + 2.0) * s * s - 2.0 * (a + 3.0) * s)
    if s <= 2.0:
        return sign * (3.0 * a * s * s - 10.0 * a * s + 8.0 * a)
    return 0.0


# torch-image-interpolation's weights before the shared module (a = -0.75)
comptime CUBIC_A: Float32 = -0.75


def _tii_old(s_in: Float32) -> Float32:
    var s = -s_in if s_in < 0 else s_in
    var a = CUBIC_A
    if s < 1.0:
        return ((a + 2.0) * s - (a + 3.0)) * s * s + 1.0
    if s < 2.0:
        return ((a * s - 5.0 * a) * s + 8.0 * a) * s - 4.0 * a
    return 0.0


def _tii_old_derivative(s_in: Float32) -> Float32:
    var sign: Float32 = -1.0 if s_in < 0 else 1.0
    var s = -s_in if s_in < 0 else s_in
    var a = CUBIC_A
    if s < 1.0:
        return sign * (3.0 * (a + 2.0) * s * s - 2.0 * (a + 3.0) * s)
    if s < 2.0:
        return sign * (3.0 * a * s * s - 10.0 * a * s + 8.0 * a)
    return 0.0


comptime KEYS_0 = W4(0.0, 1.0, 0.0, 0.0)
comptime KEYS_1 = W4(CUBIC_A, 0.0, -CUBIC_A, 0.0)
comptime KEYS_2 = W4(
    -2.0 * CUBIC_A, -(CUBIC_A + 3.0), 2.0 * CUBIC_A + 3.0, CUBIC_A
)
comptime KEYS_3 = W4(CUBIC_A, CUBIC_A + 2.0, -(CUBIC_A + 2.0), -CUBIC_A)


def _ptr(t: PythonObject) raises -> F32Ptr:
    return F32Ptr(unsafe_from_address=Int(py=t.data_ptr()))


def weights(s: PythonObject, dst: PythonObject) raises -> PythonObject:
    # out: (8, n) -- new/old weight and derivative, a = -0.5 then a = -0.75
    var x = _ptr(s)
    var o = _ptr(dst)
    var n = Int(py=s.shape[0])
    for i in range(n):
        var v = x[unsafe_offset=i]
        o[unsafe_offset=0 * n + i] = keys_weight[-0.5](v)
        o[unsafe_offset=1 * n + i] = _tfs_old(v)
        o[unsafe_offset=2 * n + i] = keys_weight_derivative[-0.5](v)
        o[unsafe_offset=3 * n + i] = _tfs_old_derivative(v)
        o[unsafe_offset=4 * n + i] = keys_weight[CUBIC_A](v)
        o[unsafe_offset=5 * n + i] = _tii_old(v)
        o[unsafe_offset=6 * n + i] = keys_weight_derivative[CUBIC_A](v)
        o[unsafe_offset=7 * n + i] = _tii_old_derivative(v)
    return PythonObject(0)


def taps(t: PythonObject, dst: PythonObject) raises -> PythonObject:
    # out: (n, 6, 4) -- new/old taps and derivative at a = -0.75, new at -0.5
    var x = _ptr(t)
    var o = _ptr(dst)
    for i in range(Int(py=t.shape[0])):
        var v = SIMD[DType.float32, 1](x[unsafe_offset=i])
        var w = keys_taps[CUBIC_A, 1](v)
        var dw = keys_taps_derivative[CUBIC_A, 1](v)
        var wc = keys_taps[-0.5, 1](v)
        var dwc = keys_taps_derivative[-0.5, 1](v)
        comptime for k in range(4):
            var tv = v[0]
            o[unsafe_offset=i * 24 + 0 + k] = w[k][0]
            o[unsafe_offset=i * 24 + 4 + k] = (
                (KEYS_3[k] * tv + KEYS_2[k]) * tv + KEYS_1[k]
            ) * tv + KEYS_0[k]
            o[unsafe_offset=i * 24 + 8 + k] = dw[k][0]
            o[unsafe_offset=i * 24 + 12 + k] = (
                3.0 * KEYS_3[k] * tv + 2.0 * KEYS_2[k]
            ) * tv + KEYS_1[k]
            o[unsafe_offset=i * 24 + 16 + k] = wc[k][0]
            o[unsafe_offset=i * 24 + 20 + k] = dwc[k][0]
    return PythonObject(0)


@export
def PyInit_cubic_test() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("cubic_test")
        m.def_function[weights]("weights")
        m.def_function[taps]("taps")
        return m.finalize()
    except e:
        abort(String("failed to create cubic_test: ", e))
"""


def _mojo_installed():
    try:
        build.effective_target()
    except MojoNotInstalledError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _mojo_installed(), reason="needs mojo")


@pytest.fixture(scope="module")
def module(tmp_path_factory):
    source_dir = tmp_path_factory.mktemp("cubic_test")
    (source_dir / "cubic_test.mojo").write_text(ROOT_FILE)
    return build.load_extension("cubic_test", source_dir, [MOJO_INCLUDE_DIR])


def _keys(s, a):
    """Keys kernel and its derivative, float64."""
    x = s.abs()
    inner = (a + 2) * x**3 - (a + 3) * x**2 + 1
    outer = a * x**3 - 5 * a * x**2 + 8 * a * x - 4 * a
    w = torch.where(x <= 1, inner, torch.where(x < 2, outer, torch.zeros_like(x)))
    d_inner = 3 * (a + 2) * x**2 - 2 * (a + 3) * x
    d_outer = 3 * a * x**2 - 10 * a * x + 8 * a
    dw = torch.where(
        x <= 1, d_inner, torch.where(x < 2, d_outer, torch.zeros_like(x))
    ) * torch.sign(s)
    return w, dw


def _offsets():
    s = torch.linspace(-2.5, 2.5, 10001, dtype=torch.float32)
    # the piece boundaries exactly, and either side of them
    edges = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)
    near = torch.cat([edges, edges.nextafter(edges + 1), edges.nextafter(edges - 1)])
    return torch.cat([s, near, -near])


def test_weights_match_previous_and_reference(module):
    s = _offsets()
    out = torch.empty(8, s.shape[0], dtype=torch.float32)
    module.weights(s, out)
    new_c, old_c, new_dc, old_dc, new_t, old_t, new_dt, old_dt = out
    # torch-image-interpolation: the same expressions, so bit for bit
    assert torch.equal(new_t, old_t)
    assert torch.equal(new_dt, old_dt)
    # torch-fourier-slice: the same derivative; the weight is Horner instead of
    # expanded, so equal to float32 rounding -- the expanded outer piece
    # (a s^3 - 5a s^2 + 8a s - 4a, terms up to ~10 cancelling to ~0 near
    # |s| = 2) is the one off the float64 values by ~1e-6
    torch.testing.assert_close(new_c, old_c, rtol=0, atol=2e-6)
    assert torch.equal(new_dc, old_dc)
    ref_c, _ = _keys(s.double(), -0.5)
    assert (new_c.double() - ref_c).abs().max() <= (old_c.double() - ref_c).abs().max()
    for a, w, dw in ((-0.5, new_c, new_dc), (-0.75, new_t, new_dt)):
        ref_w, ref_dw = _keys(s.double(), a)
        torch.testing.assert_close(w.double(), ref_w, rtol=0, atol=1e-6)
        torch.testing.assert_close(dw.double(), ref_dw, rtol=0, atol=1e-5)


def test_taps_match_previous_and_weights(module):
    t = torch.linspace(0, 1, 1001, dtype=torch.float32)
    out = torch.empty(t.shape[0], 6, 4, dtype=torch.float32)
    module.taps(t, out)
    # torch-image-interpolation's KEYS_* tap cubics: bit for bit
    assert torch.equal(out[:, 0], out[:, 1])
    assert torch.equal(out[:, 2], out[:, 3])
    # each tap k is the kernel at offset t + 1 - k
    s = t.double()[:, None] + 1 - torch.arange(4, dtype=torch.float64)
    for a, w, dw in ((-0.75, out[:, 0], out[:, 2]), (-0.5, out[:, 4], out[:, 5])):
        ref_w, ref_dw = _keys(s, a)
        torch.testing.assert_close(w.double(), ref_w, rtol=0, atol=1e-6)
        # d/dt of the tap is d/ds of the kernel (ds/dt = 1)
        torch.testing.assert_close(dw.double(), ref_dw, rtol=0, atol=1e-5)
