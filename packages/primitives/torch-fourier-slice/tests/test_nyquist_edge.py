"""Sampling at the Nyquist edge of the DFT, on both backends.

The DFT of a sampled volume repeats every ``n`` voxels, so an interpolation stencil
that reaches past the stored rfft has to read the periodic copies (and, for negative
kx, the Hermitian conjugates), not zeros. For even ``n`` this is what fills in the
Nyquist plane, which an fftshifted rfft only stores at ``-n/2`` and a DC-at-origin
rfft only at ``+n/2``. Sample points outside the Nyquist box ``|k_i| <= n/2`` read
as 0.

These compare the backends (the classic torch implementation, the Mojo kernels and
their torch reference) against ``_reference_sample``, a direct implementation of that
rule, with random rotations and no radius cutoff so that many samples sit next to the
edge, and check the Mojo kernels and the reference agree with the classic one
everywhere, edge included.
"""

import itertools
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from _ops import BACKENDS
from scipy.spatial.transform import Rotation

from torch_fourier_slice import (
    reference,
)
from torch_fourier_slice._dft_utils import NYQUIST_TOLERANCE

N_ROTATIONS = 24
# a line only reaches the edge near the axis directions, so use many more
N_LINE_ROTATIONS = 256


def _linear_kernel(s: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, 1.0 - np.abs(s))


def _cubic_kernel(s: np.ndarray) -> np.ndarray:
    """Catmull-Rom (a = -0.5), as in the Mojo kernels."""
    s = np.abs(s)
    a = -0.5
    near = (a + 2) * s**3 - (a + 3) * s**2 + 1
    far = a * s**3 - 5 * a * s**2 + 8 * a * s - 4 * a
    return np.where(s <= 1, near, np.where(s <= 2, far, 0.0))


def _stencil(interpolation: str):
    if interpolation == "cubic":
        return _cubic_kernel, (-1, 0, 1, 2)
    return _linear_kernel, (0, 1)


def _reference_sample(
    dft: np.ndarray, k: np.ndarray, interpolation: str = "linear"
) -> np.ndarray:
    """Interpolate a DC-at-origin rfft of a square/cube at sample coordinates ``k``.

    ``k`` is ``(..., ndim)`` in voxels, ordered like the array's axes. Frequencies
    past the stored grid are read periodically, negative kx as the conjugate at -k,
    and points outside the Nyquist box are 0.
    """
    n = dft.shape[0]
    lo = n // 2 - n + 1

    def wrap(i):
        return np.mod(i - lo, n) + lo

    kernel, offsets = _stencil(interpolation)
    lower = np.floor(k)
    frac = k - lower
    lower = lower.astype(int)
    ndim = k.shape[-1]
    out = np.zeros(k.shape[:-1], dtype=np.complex128)
    for corner in itertools.product(offsets, repeat=ndim):
        weight = np.prod(
            [kernel(frac[..., i] - corner[i]) for i in range(ndim)], axis=0
        )
        idx = [wrap(lower[..., i] + corner[i]) for i in range(ndim)]
        conj = idx[-1] < 0
        idx = [np.where(conj, wrap(-i), i) for i in idx[:-1]] + [np.abs(idx[-1])]
        values = dft[(*(np.mod(i, n) for i in idx[:-1]), idx[-1])]
        out += weight * np.where(conj, values.conj(), values)
    in_box = np.all(np.abs(k) <= n / 2 + 1e-3, axis=-1)
    return np.where(in_box, out, 0)


def _n_edge_samples(k: np.ndarray, n: int, interpolation: str = "linear") -> int:
    """Samples inside the Nyquist box whose stencil leaves the stored grid."""
    _, offsets = _stencil(interpolation)
    lower = np.floor(k).astype(int)
    lo, hi = n // 2 - n + 1, n // 2
    outside = (lower + offsets[0] < lo) | (lower + offsets[-1] > hi)
    in_box = np.all(np.abs(k) <= n / 2 + 1e-3, axis=-1)
    return int(np.sum(np.any(outside, axis=-1) & in_box))


def _rotations(ndim: int) -> torch.Tensor:
    """Random float32 rotation matrices acting on zyx (yx) column vectors."""
    if ndim == 3:
        matrices = Rotation.random(N_ROTATIONS, random_state=7).as_matrix()
    else:
        angles = np.random.default_rng(7).uniform(0, 2 * np.pi, N_LINE_ROTATIONS)
        c, s = np.cos(angles), np.sin(angles)
        matrices = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    return torch.tensor(matrices, dtype=torch.float32)


def _slice_coordinates(n: int, rotations: torch.Tensor) -> np.ndarray:
    """(b, n, n//2+1, 3) zyx sample coordinates of a central slice, DC at origin."""
    ky, kx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.rfftfreq(n) * n, indexing="ij")
    grid = np.stack([np.zeros_like(ky), ky, kx], axis=-1)
    return np.einsum("bij,hwj->bhwi", rotations.double().numpy(), grid)


def _line_coordinates(n: int, rotations: torch.Tensor) -> np.ndarray:
    """(b, n//2+1, 2) yx sample coordinates of a central line, DC at origin."""
    kx = np.fft.rfftfreq(n) * n
    grid = np.stack([np.zeros_like(kx), kx], axis=-1)
    return np.einsum("bij,wj->bwi", rotations.double().numpy(), grid)


def _random_rfft(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    """rfft (DC at origin) of a random real array, so Hermitian symmetric."""
    generator = torch.Generator().manual_seed(seed)
    return torch.fft.rfftn(torch.randn(shape, generator=generator))


def _assert_matches(output: torch.Tensor, reference: np.ndarray, dft: torch.Tensor):
    scale = dft.abs().max().item()
    error = np.abs(output.numpy() - reference).max() / scale
    assert error < 1e-5


@pytest.mark.parametrize("sidelength", [16, 15])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_backend_slices_match_periodic_reference(backend, interpolation, sidelength):
    extract = backend.extract_central_slices_rfft_3d
    dft = _random_rfft((sidelength,) * 3)
    rotations = _rotations(ndim=3)
    k = _slice_coordinates(sidelength, rotations)
    assert _n_edge_samples(k, sidelength, interpolation) > 100

    # a cutoff past the slice corners, so the Nyquist box is what limits sampling
    slices = extract(
        dft.contiguous(),
        rotations,
        fftfreq_max=1.0,
        zyx_matrices=True,
        interpolation=interpolation,
    )
    expected = _reference_sample(dft.numpy(), k, interpolation)
    _assert_matches(slices, expected, dft)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sidelength", [16, 15])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_backend_lines_match_periodic_reference(backend, interpolation, sidelength):
    extract = backend.extract_central_lines_rfft_2d
    dft = _random_rfft((sidelength,) * 2)
    rotations = _rotations(ndim=2)
    k = _line_coordinates(sidelength, rotations)
    if sidelength % 2 == 0:  # odd lines stop at (n - 1) / 2, inside the stored grid
        assert _n_edge_samples(k, sidelength, interpolation) > 50

    # a line along direction u samples s * u, the second column of the rotation
    directions = rotations[..., :, 1].contiguous()
    lines = extract(
        dft.contiguous(), directions, yx_directions=True, interpolation=interpolation
    )
    _assert_matches(lines, _reference_sample(dft.numpy(), k, interpolation), dft)


def test_backends_share_the_nyquist_tolerance():
    """The Mojo kernels mirror the one edge tolerance that Python defines."""
    common = Path(reference.__file__).parents[1] / "_backend" / "_mojo" / "_common.mojo"
    match = re.search(
        r"comptime NYQUIST_TOLERANCE: Float32 = (\S+)", common.read_text()
    )
    assert match is not None
    assert float(match.group(1)) == NYQUIST_TOLERANCE
