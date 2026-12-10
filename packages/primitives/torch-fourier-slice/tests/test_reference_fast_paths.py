"""The torch reference's sampling against its definition, one tap at a time.

``torch_fourier_slice.reference`` computes the interpolation stencil per axis, on
blocks of samples, a chunk of poses at a time, and skips the pixels outside the
cutoff. These pin that all of that is the sampling it is defined as: for every
tap of every pixel, fold a negative ``x`` by Hermitian symmetry, wrap each
frequency periodically, read (or write) the stored value, conjugated if folded.
``_definition_gather`` / ``_definition_scatter`` below are that definition,
written the direct way (they are the reference's first implementation, kept here
as the oracle), and need neither the Mojo kernels nor the classic backend.
"""

import itertools
import math

import pytest
import torch

from torch_fourier_slice import reference
from torch_fourier_slice._backend._common import hermitian_planes
from torch_fourier_slice._dft_utils import NYQUIST_TOLERANCE
from torch_fourier_slice.reference import _rfft

# skipped with the reason where there is no CUDA device, so that the `-rs`
# summary shows what a run left out
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="no CUDA device"
        ),
    ),
]
INTERPOLATIONS = ["linear", "cubic"]


# --- the definition -----------------------------------------------------------


def _definition_cubic_kernel(s):
    """Catmull-Rom cubic convolution weight (a = -0.5), support ``|s| <= 2``."""
    s = s.abs()
    a = -0.5
    near = (a + 2.0) * s**3 - (a + 3.0) * s**2 + 1.0
    far = a * s**3 - 5.0 * a * s**2 + 8.0 * a * s - 4.0 * a
    return torch.where(s <= 1.0, near, torch.where(s <= 2.0, far, 0.0))


def _definition_stencil(k, interpolation):
    """Integer frequencies around each sample ``k (..., ndim)`` and their weights."""
    k_floor = torch.floor(k)
    base = k_floor.long()
    frac = k - k_floor
    if interpolation == "cubic":
        offsets = (-1, 0, 1, 2)
        weights = [_definition_cubic_kernel(frac - o) for o in offsets]
    else:
        offsets = (0, 1)
        weights = [1.0 - frac, frac]
    taps = list(zip(offsets, weights, strict=True))
    for corner in itertools.product(taps, repeat=k.shape[-1]):
        index = tuple(base[..., axis] + o for axis, (o, _) in enumerate(corner))
        weight = math.prod(w[..., axis] for axis, (_, w) in enumerate(corner))
        yield index, weight


def _definition_wrap(i, n):
    """Periodic image of frequency ``i`` in the stored range ``[hi - n + 1, hi]``."""
    lo = n // 2 - n + 1
    return torch.remainder(i - lo, n) + lo


def _definition_rfft_index(index, n):
    """Where the DFT value at frequency ``index`` is stored, and if conjugated."""
    conj = index[-1] < 0
    index = tuple(torch.where(conj, -i, i) for i in index)
    *rest, x = index
    x = _definition_wrap(x, n)
    refold = x < 0
    rest = [torch.where(refold, -i, i) for i in rest]
    x = torch.where(refold, -x, x)
    conj = conj ^ refold
    rest = [_definition_wrap(i, n) for i in rest]
    rest = [torch.where(i < 0, i + n, i) for i in rest]
    return (*rest, x), conj


def _definition_flat_index(index, n):
    flat = index[0]
    for i in index[1:-1]:
        flat = flat * n + i
    return flat * (n // 2 + 1) + index[-1]


def _definition_in_box(k, n):
    return (k.abs() <= n / 2 + NYQUIST_TOLERANCE).all(dim=-1)


def _definition_gather(array, k, interpolation):
    """Interpolate rfft arrays ``(b, n, ..., n // 2 + 1)`` at ``k (b, ..., ndim)``."""
    batch_size, n = array.shape[0], array.shape[-2]
    flat = array.reshape(batch_size, -1)
    batch = torch.arange(batch_size, device=array.device)
    batch = batch.view(-1, *([1] * (k.dim() - 2)))
    out = torch.zeros(k.shape[:-1], dtype=array.dtype, device=array.device)
    for index, weight in _definition_stencil(k, interpolation):
        index, conj = _definition_rfft_index(index, n)
        value = flat[batch, _definition_flat_index(index, n)]
        value = torch.where(conj, value.conj(), value)
        out = out + value * weight
    return out * _definition_in_box(k, n)


def _definition_scatter(values, weights, k, n, interpolation):
    """The adjoint of the gather, plus the Hermitian double-insert of every tap."""
    batch_size, ndim = values.shape[0], k.shape[-1]
    in_box = _definition_in_box(k, n)
    values = values * in_box
    weights = weights * in_box
    shape = (batch_size, *(n,) * (ndim - 1), n // 2 + 1)
    size = math.prod(shape[1:])
    offset = torch.arange(batch_size, device=values.device) * size
    offset = offset.view(-1, *([1] * (k.dim() - 2)))
    data = torch.zeros(batch_size * size, dtype=values.dtype, device=values.device)
    weight_array = torch.zeros(batch_size * size, device=values.device)

    def add(index, value, weight):
        flat = (offset + _definition_flat_index(index, n)).reshape(-1)
        data.index_add_(0, flat, value.reshape(-1))
        weight_array.index_add_(0, flat, weight.reshape(-1))

    planes = torch.tensor(hermitian_planes(n), device=values.device)
    for index, tap_weight in _definition_stencil(k, interpolation):
        index, conj = _definition_rfft_index(index, n)
        value = torch.where(conj, values.conj(), values) * tap_weight
        weight = weights * tap_weight
        add(index, value, weight)
        # a write to the kx = 0 or kx = n/2 plane also adds its conjugate at the
        # mirrored (-z, -y) point
        *rest, x = index
        mirror = (*((n - i) % n for i in rest), x)
        mirrored = torch.isin(x, planes)
        add(mirror, value.conj() * mirrored, weight * mirrored)
    return data.reshape(shape), weight_array.reshape(shape)


# --- helpers ------------------------------------------------------------------


def _generator(seed):
    return torch.Generator().manual_seed(seed)


def _complex(*shape, seed, device="cpu"):
    """A complex array with no symmetry: the Hermitian planes are not self-mirror."""
    x = torch.randn(*shape, dtype=torch.complex64, generator=_generator(seed))
    return x.to(device)


def _real(*shape, seed, device="cpu"):
    return torch.randn(*shape, generator=_generator(seed)).to(device)


def _rotations(*batch, seed, device="cpu"):
    q, _ = torch.linalg.qr(torch.randn(*batch, 3, 3, generator=_generator(seed)))
    return q.to(device)


def _directions(*batch, ndim, seed, device="cpu"):
    d = torch.randn(*batch, ndim, generator=_generator(seed))
    return (d / d.norm(dim=-1, keepdim=True)).to(device)


def _samples(batch, count, n, ndim, seed, device="cpu"):
    """Sample coordinates ``(batch, count, ndim)`` that exercise every edge.

    Random points of the Nyquist box and a little beyond it (dropped), points on
    the grid, on the box faces and corners, and next to the x = 0 plane, where
    one tap is read as a conjugate and its neighbour is not.
    """
    g = _generator(seed)
    half = n / 2
    k = (torch.rand(batch, count, ndim, generator=g) * 2 - 1) * (half + 0.6)
    k[:, 0::7] = torch.round(k[:, 0::7])  # on grid points
    k[:, 1::7, -1] = torch.rand(k[:, 1::7, -1].shape, generator=g) * 2 - 1  # x ~ 0
    k[:, 2::7, -1] = half  # the Nyquist plane and what wraps past it
    k[:, 3::7, -1] = -half
    k[:, 4::7, 0] = half * torch.sign(k[:, 4::7, 0])
    k[:, 5::7] = half * torch.sign(k[:, 5::7])  # the corners of the box
    return k.to(device)


def _assert_close(actual, expected, rtol=2e-5, floor=1e-12):
    """Agree to ``rtol`` of the largest magnitude (float32, different sum order).

    ``floor`` bounds that magnitude from below, for gradients that vanish
    mathematically (those of a one-voxel array w.r.t. the coordinates) and are
    rounding noise in both.
    """
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    scale = expected.abs().max().clamp(min=floor)
    assert ((actual - expected).abs().max() / scale).item() < rtol


def _loss(outputs, seed=3):
    """A fixed random quadratic functional of the outputs, to backpropagate."""
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    total = 0.0
    for i, output in enumerate(outputs):
        output = torch.view_as_real(output) if output.is_complex() else output
        probe = torch.randn(output.shape, generator=_generator(seed + i))
        probe = probe.to(output.device)
        total = total + (output * probe).sum() + 0.5 * (output**2).sum()
    return total


@pytest.fixture(params=["default", "small"])
def chunking(request, monkeypatch):
    """The default chunks and blocks, and ones so small that every path splits.

    With a budget of one tap every pose is a chunk of its own, and blocks of 5
    samples leave a partly padded last block.
    """
    if request.param == "small":
        monkeypatch.setattr(_rfft, "_TAPS_PER_CHUNK_CPU", 1)
        monkeypatch.setattr(_rfft, "_TAPS_PER_CHUNK_GPU", 1)
        monkeypatch.setattr(_rfft, "_SAMPLES_PER_BLOCK", 5)
    return request.param


# --- the sampling against its definition --------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize("ndim", [2, 3])
def test_gather_is_its_definition(ndim, n, shared, interpolation, device, chunking):
    shape = (*(n,) * (ndim - 1), n // 2 + 1)
    array = _complex(2, *shape, seed=n, device=device).requires_grad_(True)
    k = _samples(1 if shared else 2, 23, n, ndim, seed=10 + n, device=device)
    k.requires_grad_(True)

    actual = _rfft.gather(array, k, interpolation)
    expected = _definition_gather(array, k.expand(2, -1, -1), interpolation)
    _assert_close(actual, expected)

    actual_grads = torch.autograd.grad(_loss(actual), (array, k))
    expected_grads = torch.autograd.grad(_loss(expected), (array, k))
    for a, e in zip(actual_grads, expected_grads, strict=True):
        _assert_close(a, e, rtol=1e-4, floor=1.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize("ndim", [2, 3])
def test_scatter_is_its_definition(ndim, n, shared, interpolation, device, chunking):
    k = _samples(1 if shared else 2, 23, n, ndim, seed=20 + n, device=device)
    k.requires_grad_(True)
    values = _complex(2, 23, seed=30 + n, device=device).requires_grad_(True)
    weights = _real(2, 23, seed=40 + n, device=device).abs().requires_grad_(True)

    actual = _rfft.scatter(values, weights, k, n, interpolation)
    expected = _definition_scatter(
        values, weights, k.expand(2, -1, -1), n, interpolation
    )
    for a, e in zip(actual, expected, strict=True):
        _assert_close(a, e)

    actual_grads = torch.autograd.grad(_loss(actual), (values, weights, k))
    expected_grads = torch.autograd.grad(_loss(expected), (values, weights, k))
    for a, e in zip(actual_grads, expected_grads, strict=True):
        _assert_close(a, e, rtol=1e-4, floor=1.0)


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_gather_second_derivative_is_its_definition(interpolation):
    """Autograd differentiates the sampling twice, w.r.t. the coordinates too."""
    n = 8
    array = _complex(1, n, n, n // 2 + 1, seed=1).requires_grad_(True)
    # off the grid: the second derivative of a linear stencil jumps on it
    k = (_samples(1, 23, n, 3, seed=2) * 0.8 + 0.123).requires_grad_(True)
    second = []
    for gather in (_rfft.gather, _definition_gather):
        loss = _loss(gather(array, k, interpolation))
        first = torch.autograd.grad(loss, (array, k), create_graph=True)
        loss = sum((g.abs() ** 2).sum() for g in first)
        second.append(torch.autograd.grad(loss, (array, k)))
    for a, e in zip(*second, strict=True):
        _assert_close(a, e, rtol=1e-4)


def test_stencil_index_is_the_same_in_64_bits():
    """Arrays of 2**31 elements or more get a 64-bit index, with the same values."""
    n = 9
    k = _samples(2, 23, n, 3, seed=5)
    small, _, _ = _rfft._stencil(k, n * n * (n // 2 + 1), n, "cubic")
    large, _, _ = _rfft._stencil(k, 2**31, n, "cubic")
    assert small.dtype == torch.int32
    assert large.dtype == torch.int64
    assert torch.equal(small.long(), large)


@pytest.mark.parametrize("device", DEVICES)
def test_pose_chunks_cover_every_pose_once(device):
    device = torch.device(device)
    budget = (
        _rfft._TAPS_PER_CHUNK_CPU if device.type == "cpu" else _rfft._TAPS_PER_CHUNK_GPU
    )
    for n_poses, samples in ((1, 10), (7, budget), (50, budget // 64), (9, 1)):
        chunks = list(_rfft.pose_chunks(n_poses, samples, 2, 3, "linear", device))
        covered = [i for chunk in chunks for i in range(n_poses)[chunk]]
        assert covered == list(range(n_poses))
        for chunk in chunks:
            n = chunk.stop - chunk.start
            assert n == 1 or n * samples * 8 * 2 <= budget
    # an array that gets a gradient is read in chunks of at least its own size
    array = torch.zeros(10 * budget, 1, device=device, requires_grad=True)
    few = list(_rfft.pose_chunks(64, budget // 8, 1, 3, "linear", device, array))
    many = list(_rfft.pose_chunks(64, budget // 8, 1, 3, "linear", device))
    assert len(many) == 64
    assert len(few) == 7
    with torch.no_grad():
        assert len(list(_rfft.pose_chunks(64, 1, 1, 3, "linear", device, array))) == 1


# --- the public functions over those paths ------------------------------------

N, N_POSES, N_VOLUMES = 12, 6, 3
RFFT = (N, N // 2 + 1)


def _extraction_inputs(device):
    return {
        "volume_rfft": _complex(N_VOLUMES, N, *RFFT, seed=1, device=device),
        "rotation_matrices": _rotations(N_POSES, seed=2, device=device),
        "shifts_2d": _real(N_POSES, 2, seed=3, device=device),
        "shifts_3d": _real(N_POSES, 3, seed=4, device=device),
    }


def _insertion_inputs(device):
    return {
        "image_rfft": _complex(N_POSES, N_VOLUMES, *RFFT, seed=5, device=device),
        "volume_shape": (N, N, N),
        "rotation_matrices": _rotations(N_POSES, seed=2, device=device),
        "shifts_2d": _real(N_POSES, 2, seed=3, device=device),
        "shifts_3d": _real(N_POSES, 3, seed=4, device=device),
        "weights": _real(N_POSES, N_VOLUMES, *RFFT, seed=6, device=device).abs(),
    }


def _disc(n, fftfreq_max, device="cpu"):
    """The pixels of an ``(n, n // 2 + 1)`` rfft image within ``fftfreq_max``."""
    y = torch.fft.fftfreq(n, d=1 / n)[:, None]
    x = torch.arange(n // 2 + 1)[None, :]
    return (y * y + x * x <= (fftfreq_max * n) ** 2).to(device)


def _small_chunks(monkeypatch):
    monkeypatch.setattr(_rfft, "_TAPS_PER_CHUNK_CPU", 1)
    monkeypatch.setattr(_rfft, "_TAPS_PER_CHUNK_GPU", 1)
    monkeypatch.setattr(_rfft, "_SAMPLES_PER_BLOCK", 5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("fftfreq_max", [None, 0.5, 0.3])
def test_extraction_does_not_depend_on_the_chunks(
    fftfreq_max, interpolation, device, monkeypatch
):
    inputs = _extraction_inputs(device)
    names = ("volume_rfft", "rotation_matrices", "shifts_2d", "shifts_3d")
    results = []
    for small in (False, True):
        if small:
            _small_chunks(monkeypatch)
        leaves = {k: inputs[k].clone().requires_grad_(True) for k in names}
        slices = reference.extract_central_slices_rfft_3d_multichannel(
            **leaves, fftfreq_max=fftfreq_max, interpolation=interpolation
        )
        grads = torch.autograd.grad(_loss(slices), list(leaves.values()))
        results.append((slices.detach(), *grads))
    for whole, chunked in zip(*results, strict=True):
        _assert_close(chunked, whole)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("fftfreq_max", [None, 0.5, 0.3])
def test_insertion_does_not_depend_on_the_chunks(
    fftfreq_max, interpolation, device, monkeypatch
):
    inputs = _insertion_inputs(device)
    names = ("image_rfft", "rotation_matrices", "shifts_2d", "shifts_3d", "weights")
    results = []
    for small in (False, True):
        if small:
            _small_chunks(monkeypatch)
        leaves = {k: inputs[k].clone().requires_grad_(True) for k in names}
        volumes = reference.insert_central_slices_rfft_3d_multichannel(
            volume_shape=inputs["volume_shape"],
            **leaves,
            fftfreq_max=fftfreq_max,
            interpolation=interpolation,
        )
        grads = torch.autograd.grad(_loss(volumes), list(leaves.values()))
        results.append((*(v.detach() for v in volumes), *grads))
    for whole, chunked in zip(*results, strict=True):
        _assert_close(chunked, whole)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_lines_do_not_depend_on_the_chunks(interpolation, ndim, monkeypatch):
    kind = f"{ndim}d"
    shape = (*(N,) * (ndim - 1), N // 2 + 1)
    array = _complex(N_VOLUMES, *shape, seed=1)
    directions = _directions(N_POSES, ndim=ndim, seed=2)
    shifts = {f"shifts_{kind}": _real(N_POSES, ndim, seed=3)}
    lines = _complex(N_POSES, N_VOLUMES, N // 2 + 1, seed=4)
    extract = getattr(reference, f"extract_central_lines_rfft_{kind}_multichannel")
    insert = getattr(reference, f"insert_central_lines_rfft_{kind}_multichannel")
    results = []
    for small in (False, True):
        if small:
            _small_chunks(monkeypatch)
        extracted = extract(
            array, directions, **shifts, fftfreq_max=0.4, interpolation=interpolation
        )
        inserted = insert(
            lines,
            (N,) * ndim,
            directions,
            **shifts,
            fftfreq_max=0.4,
            interpolation=interpolation,
        )
        results.append((extracted, *inserted))
    for whole, chunked in zip(*results, strict=True):
        _assert_close(chunked, whole)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("output_side", [N, 9, 16])
@pytest.mark.parametrize("fftfreq_max", [0.5, 0.3])
def test_extraction_skips_exactly_the_pixels_outside_the_cutoff(
    fftfreq_max, output_side, interpolation, device, chunking
):
    """The cutoff zeroes the pixels outside it and changes none of the others."""
    inputs = _extraction_inputs(device)
    kwargs = {
        "output_shape": (output_side, output_side),
        "interpolation": interpolation,
    }
    cut = reference.extract_central_slices_rfft_3d_multichannel(
        **inputs, **kwargs, fftfreq_max=fftfreq_max
    )
    whole = reference.extract_central_slices_rfft_3d_multichannel(
        **inputs, **kwargs, fftfreq_max=None
    )
    inside = _disc(output_side, fftfreq_max, device)
    assert torch.all(cut[..., ~inside] == 0)
    _assert_close(cut[..., inside], whole[..., inside])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("fftfreq_max", [0.5, 0.3])
def test_insertion_skips_exactly_the_pixels_outside_the_cutoff(
    fftfreq_max, interpolation, device, chunking
):
    """Inserting up to a cutoff is inserting the images and weights masked by it."""
    inputs = _insertion_inputs(device)
    inside = _disc(N, fftfreq_max, device)
    cut = reference.insert_central_slices_rfft_3d_multichannel(
        **inputs, fftfreq_max=fftfreq_max, interpolation=interpolation
    )
    inputs["image_rfft"] = inputs["image_rfft"] * inside
    inputs["weights"] = inputs["weights"] * inside
    masked = reference.insert_central_slices_rfft_3d_multichannel(
        **inputs, fftfreq_max=None, interpolation=interpolation
    )
    for a, e in zip(cut, masked, strict=True):
        _assert_close(a, e)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_shared_poses_are_per_volume_poses(interpolation, device, chunking):
    """Poses shared by the volumes (one stencil) give what repeating them gives."""
    inputs = _extraction_inputs(device)
    per_volume = {
        name: inputs[name].expand(N_VOLUMES, *inputs[name].shape).contiguous()
        for name in ("rotation_matrices", "shifts_2d", "shifts_3d")
    }
    kwargs = {"interpolation": interpolation}
    shared = reference.extract_central_slices_rfft_3d_multichannel(**inputs, **kwargs)
    repeated = reference.extract_central_slices_rfft_3d_multichannel(
        inputs["volume_rfft"], **per_volume, **kwargs
    )
    _assert_close(shared, repeated)
    for channel in range(N_VOLUMES):
        single = reference.extract_central_slices_rfft_3d(
            **{**inputs, "volume_rfft": inputs["volume_rfft"][channel]}, **kwargs
        )
        _assert_close(shared[:, channel], single)

    inputs = _insertion_inputs(device)
    for weights in (inputs["weights"], None):  # None: one shared weight volume
        inputs["weights"] = weights
        shared = reference.insert_central_slices_rfft_3d_multichannel(
            **inputs, **kwargs
        )
        repeated = reference.insert_central_slices_rfft_3d_multichannel(
            **{**inputs, **per_volume}, **kwargs
        )
        for a, e in zip(shared, repeated, strict=True):
            _assert_close(a, e)
        for channel in range(N_VOLUMES):
            single = reference.insert_central_slices_rfft_3d(
                **{
                    **inputs,
                    "image_rfft": inputs["image_rfft"][:, channel],
                    "weights": None if weights is None else weights[:, channel],
                },
                **kwargs,
            )
            for a, e in zip(shared, single, strict=True):
                _assert_close(a[channel], e)


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_shared_weight_volume_is_not_shared_memory(interpolation):
    """Unit weights under shared poses are computed once, then one copy a volume."""
    inputs = _insertion_inputs("cpu")
    inputs["weights"] = None
    _, weights = reference.insert_central_slices_rfft_3d_multichannel(
        **inputs, interpolation=interpolation
    )
    assert weights.shape == (N_VOLUMES, N, *RFFT)
    assert weights.is_contiguous()
    expected = weights[1].clone()
    weights[0].zero_()
    assert torch.equal(weights[1], expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_values_do_not_depend_on_requiring_a_gradient(interpolation, device):
    """The CPU reads the volume another way when it may get a gradient."""
    inputs = _extraction_inputs(device)
    plain = reference.extract_central_slices_rfft_3d_multichannel(
        **inputs, interpolation=interpolation
    )
    inputs["volume_rfft"] = inputs["volume_rfft"].clone().requires_grad_(True)
    tracked = reference.extract_central_slices_rfft_3d_multichannel(
        **inputs, interpolation=interpolation
    )
    with torch.no_grad():
        untracked = reference.extract_central_slices_rfft_3d_multichannel(
            **inputs, interpolation=interpolation
        )
    _assert_close(tracked.detach(), plain, rtol=1e-6)
    _assert_close(untracked, plain, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_lazy_and_strided_inputs(device):
    """Conjugate-view and non-contiguous arrays are read as the arrays they are."""
    volume = _complex(N, N, N // 2 + 1, seed=1, device=device)
    rotations = _rotations(N_POSES, seed=2, device=device)
    expected = reference.extract_central_slices_rfft_3d(volume, rotations)
    lazy = volume.conj().resolve_conj().conj()  # a lazy conjugate of conj(volume)
    assert lazy.is_conj()
    _assert_close(reference.extract_central_slices_rfft_3d(lazy, rotations), expected)
    strided = volume.transpose(0, 1).contiguous().transpose(0, 1)
    assert not strided.is_contiguous()
    _assert_close(
        reference.extract_central_slices_rfft_3d(strided, rotations), expected
    )

    images = _complex(N_POSES, *RFFT, seed=3, device=device)
    expected = reference.insert_central_slices_rfft_3d(images, (N, N, N), rotations)
    lazy = images.conj().resolve_conj().conj()
    strided = images.transpose(0, 1).contiguous().transpose(0, 1)
    for variant in (lazy, strided):
        actual = reference.insert_central_slices_rfft_3d(variant, (N, N, N), rotations)
        for a, e in zip(actual, expected, strict=True):
            _assert_close(a, e)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_no_poses_give_empty_outputs(interpolation, device):
    """Zero poses are zero chunks: the outputs are empty slices, zero volumes."""
    kwargs = {"interpolation": interpolation}
    volume = _complex(N, N, N // 2 + 1, seed=1, device=device)
    rotations = torch.zeros(0, 3, 3, device=device)
    slices = reference.extract_central_slices_rfft_3d(volume, rotations, **kwargs)
    assert slices.shape == (0, *RFFT)
    assert slices.dtype == torch.complex64
    images = torch.zeros(0, *RFFT, dtype=torch.complex64, device=device)
    for array in reference.insert_central_slices_rfft_3d(
        images, (N, N, N), rotations, **kwargs
    ):
        assert array.shape == (N, *RFFT)
        assert not array.any()
    for ndim in (2, 3):
        array = _complex(*(N,) * (ndim - 1), N // 2 + 1, seed=2, device=device)
        directions = torch.zeros(0, ndim, device=device)
        extract = getattr(reference, f"extract_central_lines_rfft_{ndim}d")
        assert extract(array, directions, **kwargs).shape == (0, N // 2 + 1)
        insert = getattr(reference, f"insert_central_lines_rfft_{ndim}d")
        lines = torch.zeros(0, N // 2 + 1, dtype=torch.complex64, device=device)
        for array in insert(lines, (N,) * ndim, directions, **kwargs):
            assert array.shape == (*(N,) * (ndim - 1), N // 2 + 1)
            assert not array.any()


# --- still plain differentiable torch -----------------------------------------


def _extraction_loss(rotations, volume, shifts, interpolation):
    slices = reference.extract_central_slices_rfft_3d(
        volume, rotations, shifts_2d=shifts, interpolation=interpolation
    )
    return (slices.abs() ** 2).sum()


# torch's forward-mode AD scripts its own decompositions on first use, which warns
@pytest.mark.filterwarnings("ignore:.torch.jit.script. is deprecated")
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_extraction_under_torch_func_transforms(interpolation):
    volume = _complex(N, N, N // 2 + 1, seed=1)
    rotations = _rotations(N_POSES, seed=2)
    shifts = _real(N_POSES, 2, seed=3)
    args = (volume, shifts, interpolation)

    leaf = rotations.clone().requires_grad_(True)
    (expected,) = torch.autograd.grad(_extraction_loss(leaf, *args), leaf)
    _assert_close(torch.func.grad(_extraction_loss)(rotations, *args), expected)

    # forward mode: the directional derivative along a tangent
    tangent = _real(N_POSES, 3, 3, seed=4)
    _, directional = torch.func.jvp(
        lambda r: _extraction_loss(r, *args), (rotations,), (tangent,)
    )
    _assert_close(directional, (expected * tangent).sum(), rtol=1e-4)

    # vmap over poses: each pose on its own is the batch
    def one_pose(rotation, shift):
        return reference.extract_central_slices_rfft_3d(
            volume, rotation[None], shifts_2d=shift[None], interpolation=interpolation
        )[0]

    batched = torch.func.vmap(one_pose)(rotations, shifts)
    together = reference.extract_central_slices_rfft_3d(
        volume, rotations, shifts_2d=shifts, interpolation=interpolation
    )
    _assert_close(batched, together)

    # per-pose gradients
    def pose_loss(rotation, shift):
        return (one_pose(rotation, shift).abs() ** 2).sum()

    per_pose = torch.func.vmap(torch.func.grad(pose_loss))(rotations, shifts)
    _assert_close(per_pose, expected, rtol=1e-4)

    # a Hessian (forward over reverse) w.r.t. a shift (x, y), which is a phase
    # ramp exp(-2 pi i k . t / n) on the unshifted slice: known in closed form
    probe = _complex(*RFFT, seed=5)

    def phase_loss(shift):
        return (one_pose(rotations[0], shift) * probe).real.sum()

    hessian = torch.func.hessian(phase_loss)(shifts[0])
    frequency = torch.stack(
        torch.meshgrid(
            torch.arange(N // 2 + 1, dtype=torch.float32),
            torch.fft.fftfreq(N, d=1 / N),
            indexing="xy",
        )
    )  # (x, y) of each pixel
    summand = one_pose(rotations[0], shifts[0]) * probe
    expected_hessian = -((2 * math.pi / N) ** 2) * torch.einsum(
        "ahw,bhw,hw->ab", frequency, frequency, summand.real
    )
    _assert_close(hessian, expected_hessian, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_insertion_second_derivative(interpolation, device):
    """Double backward through the in-place accumulation and the double-insert."""
    images = _complex(N_POSES, *RFFT, seed=1, device=device)
    rotations = _rotations(N_POSES, seed=2, device=device).requires_grad_(True)
    shifts = _real(N_POSES, 2, seed=3, device=device).requires_grad_(True)

    def loss(rotations, shifts):
        volume, weights = reference.insert_central_slices_rfft_3d(
            images, (N, N, N), rotations, shifts_2d=shifts, interpolation=interpolation
        )
        return (volume.abs() ** 2).sum() + (weights**2).sum()

    first = torch.autograd.grad(loss(rotations, shifts), shifts, create_graph=True)[0]
    second = torch.autograd.grad((first**2).sum(), (rotations, shifts))
    assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in second)
    # and through torch.func, which composes the same two reverse passes
    functional = torch.func.grad(
        lambda r, s: (torch.func.grad(loss, argnums=1)(r, s) ** 2).sum(),
        argnums=(0, 1),
    )(rotations.detach(), shifts.detach())
    for a, e in zip(functional, second, strict=True):
        _assert_close(a, e, rtol=1e-4)
