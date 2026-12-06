"""Interpolating into and out of rfft arrays (DC at origin), in plain torch.

The sampling the Mojo kernels share between slices and lines
(``_gather.mojo``, ``_scatter.mojo``, ``_rfft_voxel`` / ``_rfft_pixel`` in
``_common.mojo``), for a 2D image ``(n, n // 2 + 1)`` or a 3D volume
``(n, n, n // 2 + 1)``, written as differentiable tensor ops. A sample coordinate
``k (..., ndim)`` is in voxels, ordered like the array's axes (zyx or yx).

The stencil is separable, and so is the bookkeeping here: everything that
depends on one axis only (the wrapped index of each tap, its weight, whether
the x tap is read as a conjugate) is computed per axis, on arrays the size of
the samples. Only three steps touch every tap of every sample: one integer add
that combines the per-axis indices into a flat index, one row selection (or
accumulation, for an insertion) on the real view of the array, and the first
contraction with the weights.

Two things keep those steps in the cache rather than in memory traffic. Callers
process a chunk of poses at a time (:func:`pose_chunks`), and the samples of a
chunk are cut into blocks (:func:`_blocked`) whose taps are adjacent, with the
tap axes before the sample axis of a block, so that every elementwise step
runs along a long axis.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .._backend._common import hermitian_planes
from .._dft_utils import NYQUIST_TOLERANCE

if TYPE_CHECKING:
    from collections.abc import Iterator

_OFFSETS = {"linear": (0, 1), "cubic": (-1, 0, 1, 2)}

# Stencil taps (samples x taps per sample x arrays) computed at once. The
# intermediates are a few arrays of this many elements, which bounds the peak
# memory: large enough to amortise the per-chunk overhead (a GPU's launches
# above all), small enough on the CPU to stay near the last-level cache.
# Measured on 12 cores of an EPYC 9354 (2**21 to 2**23 within ~15% of each
# other) and an RTX 6000 Ada (linear stencils are fastest near 2**23, cubic
# ones, with one pose of a 512 slice at 2**23 taps, near 2**25).
_TAPS_PER_CHUNK_CPU = 1 << 22
_TAPS_PER_CHUNK_GPU = 1 << 24
# Samples whose taps are adjacent in the index (see `_blocked`): 256 to 4096
# measure alike; without blocks the CPU's gather and accumulation are 2-3x slower.
_SAMPLES_PER_BLOCK = 1024


def pose_chunks(
    n_poses: int,
    samples_per_pose: int,
    batch_size: int,
    ndim: int,
    interpolation: str,
    device: torch.device,
    differentiated: torch.Tensor | None = None,
) -> Iterator[slice]:
    """Slices of the pose axis whose stencil taps fit the per-chunk budget.

    Bounds the peak memory of :func:`gather` / :func:`scatter_add_` and, on the
    CPU, keeps their intermediates in the cache. At least one pose per chunk.

    ``differentiated`` is the array a :func:`gather` reads, if it may get a
    gradient: autograd then builds one gradient the size of the array per chunk,
    so a chunk has at least as many taps as the array has elements, which keeps
    that cost a fraction of the chunk's own.
    """
    taps = len(_OFFSETS[interpolation]) ** ndim
    budget = _TAPS_PER_CHUNK_CPU if device.type == "cpu" else _TAPS_PER_CHUNK_GPU
    if (
        differentiated is not None
        and differentiated.requires_grad
        and torch.is_grad_enabled()
    ):
        budget = max(budget, differentiated.numel())
    per_pose = max(1, samples_per_pose * taps * batch_size)
    step = max(1, budget // per_pose)
    # no poses: one empty chunk, so that callers still build their (empty) output
    for start in range(0, max(n_poses, 1), step):
        yield slice(start, min(start + step, n_poses))


def _cubic_kernel(s: torch.Tensor) -> torch.Tensor:
    """Catmull-Rom cubic convolution weight (a = -0.5), support ``|s| <= 2``."""
    s = s.abs()
    a = -0.5
    near = (a + 2.0) * s**3 - (a + 3.0) * s**2 + 1.0
    far = a * s**3 - 5.0 * a * s**2 + 8.0 * a * s - 4.0 * a
    return torch.where(s <= 1.0, near, torch.where(s <= 2.0, far, 0.0))


def _wrap_frequency(i: torch.Tensor, sidelength: int) -> torch.Tensor:
    """Periodic image of DFT frequency ``i`` in the stored range ``[hi - n + 1, hi]``.

    The DFT of a sampled array repeats every ``n``, so a frequency past the stored
    grid has the value of the stored one ``n`` away (``_wrap_frequency``).
    """
    lo = sidelength // 2 - sidelength + 1
    return torch.remainder(i - lo, sidelength) + lo


def _tap_indices(
    base: torch.Tensor, sidelength: int, offsets: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the DFT value of every stencil tap is stored.

    ``base (..., n, ndim)`` is the integer ``floor(k)``; the taps of a sample are
    the frequencies ``base + o`` for every combination of per-axis ``offsets``.
    As ``_rfft_voxel`` in ``_common.mojo``: a negative ``x`` (the last axis)
    folds onto the stored half by Hermitian symmetry, then each frequency wraps
    periodically into the stored range, folding again if ``x`` wrapped negative.
    Every frequency maps to a stored point.

    Returns the flat index ``(..., [t,] t, t, n)`` into an ``(n, [n,] n // 2 + 1)``
    array (one tap axis per array axis, in the array's order, before the last
    sample axis) and ``conj (..., t, n)``: whether the stored value is the
    conjugate of the requested one, which depends on the x tap alone.
    """
    ndim = base.shape[-1]
    offset = torch.tensor(offsets, dtype=base.dtype, device=base.device)[:, None]

    x = base[..., None, :, -1] + offset  # (..., t, n)
    conj = x < 0
    x = _wrap_frequency(x.abs(), sidelength)
    conj = conj ^ (x < 0)
    index = x.abs()

    # a conjugated tap is stored at the mirrored (-z, -y), so the other axes
    # depend on the x tap through `conj` alone: (..., t, t_x, n) each
    stride = sidelength // 2 + 1
    selected = []
    for axis in range(ndim - 2, -1, -1):
        i = (base[..., None, :, axis] + offset).unsqueeze(-2)  # (..., t, 1, n)
        plain = torch.remainder(i, sidelength) * stride
        mirrored = torch.remainder(-i, sidelength) * stride
        selected.append(torch.where(conj.unsqueeze(-3), mirrored, plain))
        stride *= sidelength
    # outermost axis first; the last add is the only one over every tap
    for position, select in enumerate(reversed(selected)):
        select = select.reshape(select.shape[:-3] + (1,) * position + select.shape[-3:])
        index = index.unsqueeze(-3) + select
    return index, conj


def _in_nyquist_box(k: torch.Tensor, sidelength: int) -> torch.Tensor:
    """Whether each sample ``k (..., ndim)`` lies inside ``|k_i| <= n / 2``.

    Points outside it read as 0 (gather) or are dropped (scatter), as
    ``_in_nyquist_cube`` / ``_in_nyquist_square`` in ``_common.mojo``.
    """
    return (k.abs() <= sidelength / 2 + NYQUIST_TOLERANCE).all(dim=-1)


def _stencil(
    k: torch.Tensor, array_size: int, sidelength: int, interpolation: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tap indices, per-axis tap weights and conjugation signs of ``k``.

    ``k`` is ``(b, ..., n, ndim)`` and ``array_size`` the number of elements the
    indices must reach (every array of the batch together). Returns ``index (b,
    ..., [t,] t, t, n)`` as :func:`_tap_indices` gives it, ``weights (b, ...,
    ndim, t, n)``, differentiable in ``k``, and ``sign (b, ..., t, n)``: ``-1``
    where the x tap is read as a conjugate.

    The tap axes come before the last sample axis, so that every elementwise
    step runs along that (long) axis and the taps of a row of samples, which are
    neighbours in the array, stay close in the index.
    """
    k_floor = torch.floor(k)
    # the indices fit 32 bits unless the arrays are huge, which halves their traffic
    base = k_floor.to(torch.int32 if array_size < 2**31 else torch.int64)
    index, conj = _tap_indices(base, sidelength, _OFFSETS[interpolation])
    sign = torch.where(conj, -1.0, 1.0).to(k.dtype)

    frac = (k - k_floor).transpose(-1, -2).unsqueeze(-2)  # (b, ..., ndim, 1, n)
    if interpolation == "cubic":
        offset = torch.tensor(_OFFSETS["cubic"], dtype=k.dtype, device=k.device)
        weights = _cubic_kernel(frac - offset[:, None])
    else:
        weights = torch.cat([1.0 - frac, frac], dim=-2)
    return index, weights, sign


def _batch_index(index: torch.Tensor, batch_size: int, size: int) -> torch.Tensor:
    """``index (b, ...)`` into each array of ``size``, into the flattened batch.

    ``(batch_size, ...)``; an ``index (1, ...)`` is shared by the arrays.
    """
    if batch_size > 1:
        offset = torch.arange(batch_size, dtype=index.dtype, device=index.device)
        index = index + (offset * size).view(-1, *([1] * (index.dim() - 1)))
    return index


def _select_parts(array: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Real and imaginary parts ``(2, *index.shape)`` of the rows ``array[index]``.

    ``array`` is the real view ``(size, 2)`` of a complex array. ``index_select``
    is the fastest everywhere, but on the CPU its gradient (``index_add_`` of
    rows) is some 20x slower than that of an advanced index (``index_put_``),
    which is used there when the array may get a gradient; the parts are then
    copied apart, so that their gradient comes back as contiguous rows.
    """
    if array.device.type == "cpu" and array.requires_grad and torch.is_grad_enabled():
        rows = torch.view_as_complex(array[index.reshape(-1).long()]).view(index.shape)
        return torch.stack([rows.real, rows.imag])
    rows = array.index_select(0, index.reshape(-1))
    return rows.view(*index.shape, 2).movedim(-1, 0)


def _add_rows_(array: torch.Tensor, index: torch.Tensor, rows: torch.Tensor) -> None:
    """``array[index[i]] += rows[i]`` along dim 0, in place, repeats accumulated.

    The device split of :func:`_select_parts`: the CPU's ``index_put_`` (with a
    64-bit index) accumulates several times faster than its ``index_add_``.
    """
    if array.device.type == "cpu":
        array.index_put_((index.long(),), rows, accumulate=True)
    else:
        array.index_add_(0, index, rows)


def _blocked(x: torch.Tensor, trailing: int = 0) -> torch.Tensor:
    """``x (b, ..., *trailing)`` as blocks of samples ``(b, blocks, m, *trailing)``.

    The samples are flattened and zero-padded to a whole number of blocks of
    ``_SAMPLES_PER_BLOCK``. With the tap axes before the last sample axis, the
    taps of a block are then adjacent, and what they read or write (a patch of
    the array, as neighbouring samples are neighbours there) stays in the cache.
    """
    tail = x.shape[x.dim() - trailing :]
    n_samples = math.prod(x.shape[1 : x.dim() - trailing])
    x = x.reshape(x.shape[0], n_samples, *tail)
    if n_samples <= _SAMPLES_PER_BLOCK:
        return x.unsqueeze(1)
    pad = -n_samples % _SAMPLES_PER_BLOCK
    if pad:
        x = torch.cat([x, x.new_zeros(x.shape[0], pad, *tail)], dim=1)
    blocks = (n_samples + pad) // _SAMPLES_PER_BLOCK
    return x.reshape(x.shape[0], blocks, _SAMPLES_PER_BLOCK, *tail)


def _tap_axis(x: torch.Tensor, axis: int, ndim: int) -> torch.Tensor:
    """``x (..., [t,] n)`` shaped to broadcast along the tap axis of ``axis``.

    Against an array whose tap axes ``axis..ndim - 1`` are still there, before
    the last (sample) axis.
    """
    return x.reshape(*x.shape[:-1], *([1] * (ndim - 1 - axis)), x.shape[-1])


def gather(array: torch.Tensor, k: torch.Tensor, interpolation: str) -> torch.Tensor:
    """Interpolate the rfft arrays ``(b, n, ..., n // 2 + 1)`` at ``k (b, ..., ndim)``.

    ``k`` may also be ``(1, ..., ndim)``: samples shared by the arrays, whose
    stencil is then computed once. The stencil reads the DFT periodically
    (``_tap_indices``); samples outside the Nyquist box read as 0. Returns
    ``(b, ...)`` complex samples.
    """
    batch_size, sidelength = array.shape[0], array.shape[-2]
    ndim = k.shape[-1]
    shape = k.shape[1:-1]
    size = math.prod(array.shape[1:])
    flat = torch.view_as_real(array.resolve_conj()).reshape(batch_size * size, 2)
    k = _blocked(k, trailing=1)

    index, weights, sign = _stencil(k, batch_size * size, sidelength, interpolation)
    # (2, b, ..., [t,] t, t, n): real and imaginary parts of every tap
    values = _select_parts(flat, _batch_index(index, batch_size, size))

    # contract the tap axes with their weights, outermost (largest) first; x
    # last, where the imaginary part takes the conjugation sign
    for axis in range(ndim - 1):
        weight = _tap_axis(weights[..., axis, :, :], axis, ndim)
        taps = values.unbind(axis - ndim - 1)
        tap_weights = weight.unbind(axis - ndim - 1)
        if interpolation == "linear":
            values = torch.lerp(taps[0], taps[1], tap_weights[1])
        else:
            # a sum of products without the product over every tap in memory
            values = taps[0] * tap_weights[0]
            for tap, tap_weight in zip(taps[1:], tap_weights[1:], strict=True):
                values = torch.addcmul(values, tap, tap_weight)
    weight = weights[..., -1, :, :]
    out = (values * torch.stack([weight, weight * sign])).sum(dim=-2)
    out = out * _in_nyquist_box(k, sidelength)
    out = out.flatten(2)[:, :, : math.prod(shape)]  # without the blocks' padding
    return torch.complex(out[0], out[1]).reshape(batch_size, *shape)


def _array_shape(sidelength: int, ndim: int) -> tuple[int, ...]:
    """Shape ``(n, [n,] n // 2 + 1)`` of the rfft of an array of side ``n``."""
    return (*(sidelength,) * (ndim - 1), sidelength // 2 + 1)


def new_arrays(
    batch_size: int,
    weight_batch_size: int,
    sidelength: int,
    ndim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Empty accumulators for :func:`scatter_add_`.

    The real view ``(batch_size * size, 2)`` of the flattened data arrays and the
    flattened ``(weight_batch_size * size,)`` weight arrays: flat, so that the
    accumulation is in place on a tensor that is not a view (whose gradient
    would copy the whole array at every step). ``weight_batch_size`` is 1 for
    weights the arrays share.
    """
    size = math.prod(_array_shape(sidelength, ndim))
    data = torch.zeros(batch_size * size, 2, dtype=torch.float32, device=device)
    weight_array = torch.zeros(
        weight_batch_size * size, dtype=torch.float32, device=device
    )
    return data, weight_array


def scatter_add_(
    data: torch.Tensor,
    weight_array: torch.Tensor,
    values: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    sidelength: int,
    interpolation: str,
) -> None:
    """Add the adjoint of :func:`gather` of ``values`` at ``k`` to ``data``.

    ``data`` and ``weight_array`` are those of :func:`new_arrays`. ``values`` is
    complex ``(b, ...)``, ``k (b, ..., ndim)`` or ``(1, ..., ndim)`` (shared by
    the arrays) and the real ``weights`` broadcast to ``(b_w, ...)`` with ``k``'s
    samples, for the ``b_w`` weight arrays. Samples outside the Nyquist box are
    dropped. Both arrays are updated in place.
    """
    batch_size, ndim = values.shape[0], k.shape[-1]
    size = math.prod(_array_shape(sidelength, ndim))
    in_box = _in_nyquist_box(k, sidelength)
    values = _blocked(torch.view_as_real(values.resolve_conj() * in_box), trailing=1)
    weights = _blocked(weights * in_box)
    k = _blocked(k, trailing=1)
    index, tap_weights, sign = _stencil(k, batch_size * size, sidelength, interpolation)

    # spread over the tap axes: x first (with the conjugation sign on the
    # imaginary part), then the full axes, the outermost (largest) last
    weight = tap_weights[..., -1, :, :]
    values = values.movedim(-1, 0).unsqueeze(-2) * torch.stack([weight, weight * sign])
    weights = weights.unsqueeze(-2) * weight
    for axis in range(ndim - 2, -1, -1):
        if axis == 0:  # the last, largest product gives the rows to add
            values = torch.complex(values[0], values[1])
        weight = _tap_axis(tap_weights[..., axis, :, :], axis, ndim)
        values = values.unsqueeze(axis - ndim - 1) * weight
        weights = weights.unsqueeze(axis - ndim - 1) * weight

    rows = torch.view_as_real(values).reshape(-1, 2)
    _add_rows_(data, _batch_index(index, batch_size, size).reshape(-1), rows)
    index = _batch_index(index, weights.shape[0], size).reshape(-1)
    _add_rows_(weight_array, index, weights.reshape(-1))


def _symmetrise_(
    data: torch.Tensor, weight_array: torch.Tensor, sidelength: int, ndim: int
) -> None:
    """The reconstruction's Hermitian double-insert, in place.

    Every write to the kx = 0 or kx = n/2 plane of an array also adds its
    conjugate at the mirrored ``(-z, -y)`` point, which for a self-mirror point
    is the point itself (``_accumulate_3d`` / ``_accumulate_2d`` with
    ``friedel_double``); the real weights likewise. Applied to the accumulated
    planes of the arrays of :func:`new_arrays`, which is the same sum: one read
    of the mirrored points, one accumulation.
    """
    size = math.prod(_array_shape(sidelength, ndim))
    frequency = torch.arange(sidelength, device=data.device)
    mirrored = (sidelength - frequency) % sidelength
    plane = mirror = torch.zeros((), dtype=torch.long, device=data.device)
    stride = sidelength // 2 + 1
    for axis in range(ndim - 1):  # y, then z
        shape = (sidelength,) + (1,) * axis
        plane = frequency.view(shape) * stride + plane
        mirror = mirrored.view(shape) * stride + mirror
        stride *= sidelength
    x = torch.tensor(hermitian_planes(sidelength), device=data.device)
    plane = (plane.reshape(-1, 1) + x).reshape(-1)
    mirror = (mirror.reshape(-1, 1) + x).reshape(-1)
    conjugate = torch.tensor([1.0, -1.0], dtype=data.dtype, device=data.device)
    for array, factor in ((data, conjugate), (weight_array, None)):
        offset = torch.arange(array.shape[0] // size, device=data.device) * size
        values = array[(offset[:, None] + mirror).reshape(-1)]
        if factor is not None:
            values = values * factor
        _add_rows_(array, (offset[:, None] + plane).reshape(-1), values)


def finish_arrays(
    data: torch.Tensor,
    weight_array: torch.Tensor,
    batch_size: int,
    sidelength: int,
    ndim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The accumulated arrays of :func:`new_arrays` as the insertion returns them.

    Applies the Hermitian double-insert (:func:`_symmetrise_`). Returns the
    complex ``(b, n, ..., n // 2 + 1)`` data and the real weight arrays of that
    shape, shared weights repeated for every array.
    """
    shape = _array_shape(sidelength, ndim)
    _symmetrise_(data, weight_array, sidelength, ndim)
    data = torch.view_as_complex(data).view(batch_size, *shape)
    weight_array = weight_array.view(-1, *shape)
    if weight_array.shape[0] != batch_size:
        weight_array = weight_array.repeat(batch_size, *([1] * ndim))
    return data, weight_array


def scatter(
    values: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    sidelength: int,
    interpolation: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splat ``values (b, ...)`` and real ``weights`` into rfft arrays at ``k``.

    Returns the ``(b, n, ..., n // 2 + 1)`` data and weight arrays. The adjoint
    of :func:`gather` (samples outside the Nyquist box are dropped), plus the
    reconstruction's Hermitian double-insert.
    """
    batch_size, ndim = values.shape[0], k.shape[-1]
    arrays = new_arrays(batch_size, batch_size, sidelength, ndim, values.device)
    scatter_add_(*arrays, values, weights, k, sidelength, interpolation)
    return finish_arrays(*arrays, batch_size, sidelength, ndim)
