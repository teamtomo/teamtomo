"""Central lines in plain torch: 3D volume or 2D image <-> 1D central lines.

The torch counterparts of ``ExtractLines3D`` / ``InsertLines3D`` in
``.._backend._line_3d`` and ``ExtractLines2D`` / ``InsertLines2D`` in
``.._backend._line_2d``: same arguments, same layouts, same results. Every step
mirrors ``_mojo/_line_3d.mojo`` and ``_mojo/_line_2d.mojo`` (the sampling itself
is in ``._rfft``), written as differentiable tensor ops, so autograd supplies the
gradients the Mojo backend computes with dedicated kernels.

A line is posed by a direction ``u`` (zyx in 3D, yx in 2D): line pixel ``x``
samples ``k = x * (n / L) * u`` in an array of side ``n``, for lines of length
``L`` (``sampling_scale``). Only the shift of the array the line is cut
from applies (3D for a volume, 2D for an image), as the phase ramp ``k . t``.
"""

from __future__ import annotations

import math

import torch

from .._backend._common import input_line_scale, radius_cutoff, sampling_scale
from .._backend._validation import (
    interp_code,
    prep_directions_2d,
    prep_directions_3d,
    prep_shifts_2d,
    prep_shifts_3d,
    resolve_line_length,
    validate_image_2d,
    validate_image_shape,
    validate_reconstruction,
    validate_volume_shape,
)
from ._rfft import gather, pose_chunks, scatter_add_, symmetrise_


def _output_length(output_length: int | None, sidelength: int) -> int:
    """Real-space length of the extracted lines (the array's side by default)."""
    if output_length is None:
        return sidelength
    return int(output_length)


def _line_frequencies(
    line_sidelength: int,
    fftfreq_max: float | None,
    scale: float,
    device: torch.device,
) -> torch.Tensor:
    """Array frequency ``(n_kept,)`` of each line pixel inside the radius cutoff.

    The cutoff is ``fftfreq_max`` of the line length (none for ``None``); the
    pixels inside it are the first ``n_kept`` of the half-line, the rest are 0
    (extraction) or dropped (insertion) without being sampled. Line pixel ``x``
    of a line along the direction ``u`` samples ``k = x * scale * u``.
    """
    radius = radius_cutoff(fftfreq_max, line_sidelength)
    coord_x = torch.arange(line_sidelength // 2 + 1, device=device, dtype=torch.float32)
    inside = coord_x * coord_x <= torch.tensor(radius * radius, dtype=torch.float32)
    return coord_x[: int(inside.sum())] * float(scale)


def _phase_factor(
    shifts: torch.Tensor, k: torch.Tensor, sidelength: int, conjugate: bool = False
) -> torch.Tensor:
    """``exp(-2 pi i k . t / n)`` for each sample (conjugated for an insertion)."""
    ramp = torch.matmul(k, shifts.unsqueeze(-1)).squeeze(-1)
    phase = ramp * (-2.0 * math.pi / sidelength)
    sin = -torch.sin(phase) if conjugate else torch.sin(phase)
    return torch.complex(torch.cos(phase), sin)


def _validate_lines(
    lines: torch.Tensor, weights: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Lines and weights as ``(bv, bp, w)``, as ``run_insert_lines_3d`` takes them."""
    if lines.dim() == 2:
        lines = lines.unsqueeze(0)
        if weights is not None and weights.dim() == 2:
            weights = weights.unsqueeze(0)
    if lines.dim() != 3 or not lines.is_complex():
        raise ValueError("lines must be complex (bv, bp, w)")
    if weights is not None and weights.shape != lines.shape:
        raise ValueError("weights must match lines shape")
    return lines, weights


def _extract(
    array: torch.Tensor,
    directions: torch.Tensor,
    shifts: torch.Tensor | None,
    line_sidelength: int,
    fftfreq_max: float | None,
    interpolation: str,
) -> torch.Tensor:
    """Sample ``(bv, bp, w)`` lines along ``directions`` from rfft arrays.

    ``array`` is ``(bv, n, [n,] n // 2 + 1)`` and ``directions (bv_dir, bp,
    ndim)``; directions shared by the arrays are turned into a stencil once.
    Shifts apply the phase ramp ``k . t``.
    """
    bv, sidelength = array.shape[0], array.shape[-2]
    bp, ndim = directions.shape[1], directions.shape[2]
    sx = _line_frequencies(
        line_sidelength,
        fftfreq_max,
        sampling_scale(sidelength, line_sidelength),
        array.device,
    )
    array = array.to(torch.complex64)
    chunks = []
    for poses in pose_chunks(bp, sx.shape[0], bv, ndim, interpolation, array.device):
        k = sx[:, None] * directions[:, poses, None, :]
        lines = gather(array, k, interpolation)
        if shifts is not None:
            lines = lines * _phase_factor(shifts[:, poses], k, sidelength)
        chunks.append(lines)
    lines = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
    cut = line_sidelength // 2 + 1 - sx.shape[0]
    if cut:
        lines = torch.cat([lines, lines.new_zeros(bv, bp, cut)], dim=-1)
    return lines


def _insert(
    lines: torch.Tensor,
    weights: torch.Tensor | None,
    directions: torch.Tensor,
    shifts: torch.Tensor | None,
    line_sidelength: int,
    sidelength: int,
    fftfreq_max: float | None,
    interpolation: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter lines into Hermitian rfft arrays of side ``sidelength``.

    Each sample's value and weight are scaled so that every Hermitian pair of the
    line counts once (``input_line_scale``), and shifts apply the conjugate phase.
    Without ``weights`` every sample weighs one, so the weights give the density.
    """
    device = lines.device
    bv, bp, _ = lines.shape
    bv_dir, ndim = directions.shape[0], directions.shape[2]
    sx = _line_frequencies(
        line_sidelength,
        fftfreq_max,
        sampling_scale(sidelength, line_sidelength),
        device,
    )
    n_kept = sx.shape[0]
    scale = input_line_scale(line_sidelength, device)[:n_kept]

    shape = (*(sidelength,) * (ndim - 1), sidelength // 2 + 1)
    size = math.prod(shape)
    data = torch.zeros(bv, size, 2, dtype=torch.float32, device=device)
    # unit weights under directions the arrays share give one weight array
    bv_weights = bv_dir if weights is None else bv
    weight_array = torch.zeros(bv_weights, size, dtype=torch.float32, device=device)
    for poses in pose_chunks(bp, n_kept, bv, ndim, interpolation, device):
        k = sx[:, None] * directions[:, poses, None, :]
        values = lines[:, poses, :n_kept].to(torch.complex64) * scale
        if shifts is not None:
            phase = _phase_factor(shifts[:, poses], k, sidelength, conjugate=True)
            values = values * phase
        if weights is None:
            chunk_weights = scale
        else:
            chunk_weights = weights[:, poses, :n_kept].to(torch.float32) * scale
        scatter_add_(
            data, weight_array, values, chunk_weights, k, sidelength, interpolation
        )
    data_array = torch.view_as_complex(data).view(bv, *shape)
    weight_array = weight_array.view(bv_weights, *shape)
    symmetrise_(data_array, weight_array)
    if bv_weights != bv:
        weight_array = weight_array.repeat(bv, *([1] * ndim))
    return data_array, weight_array


def extract_lines_3d(
    reconstruction: torch.Tensor,
    directions: torch.Tensor,
    shifts_3d: torch.Tensor | None,
    output_length: int | None,
    fftfreq_max: float | None,
    interpolation: str,
) -> torch.Tensor:
    """Extract complex ``(bv, bp, w)`` central lines from rfft volumes.

    Same arguments as ``ExtractLines3D.apply``: zyx ``directions`` and
    ``shifts_3d`` in the kernels' ``(bv, bp, ...)`` layout.
    """
    device = reconstruction.device
    reconstruction, bv, sidelength, _ = validate_reconstruction(reconstruction)
    interp_code(interpolation)
    directions, _, bp = prep_directions_3d(directions, bv, device)
    shifts_3d_t, has_shifts_3d = prep_shifts_3d(shifts_3d, bv, bp, device)
    line_sidelength = _output_length(output_length, sidelength)

    return _extract(
        reconstruction,
        directions,
        shifts_3d_t if has_shifts_3d else None,
        line_sidelength,
        fftfreq_max,
        interpolation,
    )


def insert_lines_3d(
    lines: torch.Tensor,
    weights: torch.Tensor | None,
    directions: torch.Tensor,
    shifts_3d: torch.Tensor | None,
    volume_shape: tuple[int, int, int],
    fftfreq_max: float | None,
    interpolation: str,
    line_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert complex central lines into Hermitian rfft volumes (+ weights).

    Same arguments as ``InsertLines3D.apply``: ``lines`` is ``(bp, w)`` or
    ``(bv, bp, w)``, ``volume_shape`` the real-space ``(d, d, d)``. Returns the
    ``(bv, d, d, d // 2 + 1)`` data volume and the matching weight volume (of
    unit weights if ``weights`` is ``None``).
    """
    lines, weights = _validate_lines(lines, weights)
    bv, bp, w = lines.shape
    interp_code(interpolation)
    directions, _, bp_dir = prep_directions_3d(directions, bv, lines.device)
    if bp_dir != bp:
        raise ValueError("directions pose count must match lines")
    shifts_3d_t, has_shifts_3d = prep_shifts_3d(shifts_3d, bv, bp, lines.device)
    line_sidelength = resolve_line_length(w, line_length)
    sidelength = validate_volume_shape(volume_shape)[0]

    return _insert(
        lines,
        weights,
        directions,
        shifts_3d_t if has_shifts_3d else None,
        line_sidelength,
        sidelength,
        fftfreq_max,
        interpolation,
    )


def extract_lines_2d(
    image_rfft: torch.Tensor,
    directions: torch.Tensor,
    shifts_2d: torch.Tensor | None,
    output_length: int | None,
    fftfreq_max: float | None,
    interpolation: str,
) -> torch.Tensor:
    """Extract complex ``(bv, bp, w)`` central lines from 2D rfft images.

    Same arguments as ``ExtractLines2D.apply``: yx ``directions`` and
    ``shifts_2d`` in the kernels' ``(bv, bp, ...)`` layout.
    """
    device = image_rfft.device
    image_rfft, bv, sidelength, _ = validate_image_2d(image_rfft)
    interp_code(interpolation)
    directions, _, bp = prep_directions_2d(directions, bv, device)
    shifts_2d_t, has_shifts_2d = prep_shifts_2d(shifts_2d, bv, bp, device)
    line_sidelength = _output_length(output_length, sidelength)

    return _extract(
        image_rfft,
        directions,
        shifts_2d_t if has_shifts_2d else None,
        line_sidelength,
        fftfreq_max,
        interpolation,
    )


def insert_lines_2d(
    lines: torch.Tensor,
    weights: torch.Tensor | None,
    directions: torch.Tensor,
    shifts_2d: torch.Tensor | None,
    image_shape: tuple[int, int],
    fftfreq_max: float | None,
    interpolation: str,
    line_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert complex central lines into Hermitian 2D rfft images (+ weights).

    Same arguments as ``InsertLines2D.apply``: ``lines`` is ``(bp, w)`` or
    ``(bv, bp, w)``, ``image_shape`` the real-space ``(h, h)``. Returns the
    ``(bv, h, h // 2 + 1)`` data image and the matching weight image (of unit
    weights if ``weights`` is ``None``).
    """
    lines, weights = _validate_lines(lines, weights)
    bv, bp, w = lines.shape
    interp_code(interpolation)
    directions, _, bp_dir = prep_directions_2d(directions, bv, lines.device)
    if bp_dir != bp:
        raise ValueError("directions pose count must match lines")
    shifts_2d_t, has_shifts_2d = prep_shifts_2d(shifts_2d, bv, bp, lines.device)
    line_sidelength = resolve_line_length(w, line_length)
    sidelength = validate_image_shape(image_shape)[0]

    return _insert(
        lines,
        weights,
        directions,
        shifts_2d_t if has_shifts_2d else None,
        line_sidelength,
        sidelength,
        fftfreq_max,
        interpolation,
    )
