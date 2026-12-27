"""The shared Keys cubic weights, ``teamtomo_cubic.mojo``, built into a test module.

Built with the real compiler, so these need ``mojo`` (a few seconds on the first
run; the build is cached). ``_mojo/cubic_test.mojo`` evaluates the shared weights
at the ``a`` of torch-fourier-slice (-0.5) and torch-image-interpolation (-0.75),
checked here against a float64 reference.
"""

import pathlib

import pytest
import torch

from teamtomo_mojo_utils import MOJO_INCLUDE_DIR, MojoNotInstalledError, build

MOJO_DIR = pathlib.Path(__file__).parent / "_mojo"


def _mojo_installed():
    try:
        build.effective_target()
    except MojoNotInstalledError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _mojo_installed(), reason="needs mojo")


@pytest.fixture(scope="module")
def module():
    return build.load_extension("cubic_test", MOJO_DIR, [MOJO_INCLUDE_DIR])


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


def test_weights_match_reference(module):
    s = _offsets()
    out = torch.empty(4, s.shape[0], dtype=torch.float32)
    module.weights(s, out)
    for a, w, dw in ((-0.5, out[0], out[1]), (-0.75, out[2], out[3])):
        ref_w, ref_dw = _keys(s.double(), a)
        torch.testing.assert_close(w.double(), ref_w, rtol=0, atol=1e-6)
        torch.testing.assert_close(dw.double(), ref_dw, rtol=0, atol=1e-5)


def test_taps_match_reference(module):
    t = torch.linspace(0, 1, 1001, dtype=torch.float32)
    out = torch.empty(t.shape[0], 4, 4, dtype=torch.float32)
    module.taps(t, out)
    # each tap k is the kernel at offset t + 1 - k
    s = t.double()[:, None] + 1 - torch.arange(4, dtype=torch.float64)
    for a, w, dw in ((-0.5, out[:, 0], out[:, 1]), (-0.75, out[:, 2], out[:, 3])):
        ref_w, ref_dw = _keys(s, a)
        torch.testing.assert_close(w.double(), ref_w, rtol=0, atol=1e-6)
        # d/dt of the tap is d/ds of the kernel (ds/dt = 1)
        torch.testing.assert_close(dw.double(), ref_dw, rtol=0, atol=1e-5)
