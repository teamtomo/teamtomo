"""3D central slices in plain torch: 3D volume <-> 2D central slices.

The torch counterparts of ``ExtractSlices3D.apply`` / ``InsertSlices3D.apply`` in
``.._backend._slice_3d``: same arguments, same layouts, same results. Every step
mirrors the Mojo kernels in ``_mojo/_slice_3d.mojo`` (the sampling itself is in
``._rfft``), written as differentiable tensor ops, so autograd supplies the
gradients the Mojo backend computes with dedicated kernels.
"""

from __future__ import annotations

import math

import torch

from .._backend._common import (
    input_pixel_scale,
    radius_cutoff,
    sampling_scale,
)
from .._backend._validation import (
    interp_code,
    prep_rotations,
    prep_shifts_2d,
    prep_shifts_3d,
    validate_reconstruction,
    validate_volume_shape,
)
from ._rfft import gather, pose_chunks, scatter_add_, symmetrise_


def _fourier_coord(n: int, device: torch.device) -> torch.Tensor:
    """Rfft frequency of each row index (DC at 0): positive, then negative.

    As ``torch.fft.fftfreq`` (and ``_fourier_coord`` in ``_common.mojo``): for even
    ``n`` the Nyquist row ``n // 2`` is ``-n/2``.
    """
    i = torch.arange(n, device=device)
    return torch.where(i <= (n - 1) // 2, i, i - n).to(torch.float32)


def _slice_coordinates(
    proj_sidelength: int,
    radius: float,
    scale: float,
    ewald_curvature: float,
    device: torch.device,
    mag_params: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A central slice's own frequencies and its unrotated sample coordinate.

    Returns ``(coord_y, coord_x, s, inside)``: the ``(h, w)`` rfft frequencies,
    the ``(h, w, 3)`` zyx sample coordinate before rotation (times ``scale``, with the
    Ewald z-offset) and the mask of pixels inside the radius cutoff.
    ``mag_params`` is the magnification as ``magnification_params`` gives it
    (None for none); it stays a tensor, so ``s`` is differentiable in it.
    """
    coord_y = _fourier_coord(proj_sidelength, device)[:, None]
    coord_x = torch.arange(
        proj_sidelength // 2 + 1, device=device, dtype=torch.float32
    )[None, :]
    coord_y, coord_x = torch.broadcast_tensors(coord_y, coord_x)
    inside = coord_y * coord_y + coord_x * coord_x <= torch.tensor(
        radius * radius, dtype=torch.float32
    )
    # the magnification's Fourier-space matrix M, then the oversampling
    if mag_params is None:
        sy, sx = coord_y * scale, coord_x * scale
    else:
        m = mag_params.to(device, torch.float32)
        sy = (m[0] * coord_y + m[1] * coord_x) * scale
        sx = (m[2] * coord_y + m[3] * coord_x) * scale
    sz = ewald_curvature * (sx * sx + sy * sy)
    return coord_y, coord_x, torch.stack([sz, sy, sx], dim=-1), inside


def _kept_pixels(mask: torch.Tensor) -> torch.Tensor | None:
    """Flat indices of the pixels of ``mask`` to compute; ``None`` for all of them.

    The mask depends on the shapes and the cutoff alone, never on a tensor being
    differentiated, so the pixels outside it are skipped rather than computed
    and zeroed.
    """
    mask = mask.reshape(-1)
    if bool(mask.all()):
        return None
    return mask.nonzero().squeeze(1)


def _select_pixels(x: torch.Tensor, keep: torch.Tensor | None) -> torch.Tensor:
    """The kept pixels of ``x (..., n_pixels)``, as ``(..., n_kept)``."""
    if keep is None:
        return x
    # `gather` rather than `index_select`, which is slow along a last dim on the CPU
    return torch.gather(x, -1, keep.expand(*x.shape[:-1], -1))


def _restore_pixels(
    x: torch.Tensor, keep: torch.Tensor | None, n_pixels: int
) -> torch.Tensor:
    """``x (..., n_kept)`` back at its pixels in ``(..., n_pixels)``, 0 elsewhere."""
    if keep is None:
        return x
    n_kept = keep.shape[0]
    # each pixel's position among the kept ones; the rest read an appended zero
    source = torch.full((n_pixels,), n_kept, dtype=keep.dtype, device=keep.device)
    source[keep] = torch.arange(n_kept, dtype=keep.dtype, device=keep.device)
    zero = x.new_zeros((*x.shape[:-1], 1))
    return torch.gather(
        torch.cat([x, zero], dim=-1), -1, source.expand(*x.shape[:-1], -1)
    )


def _rotate(rotations: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Sample coordinates ``k (bv_rot, bp, n, 3)``: zyx matrices applied to ``s``."""
    return torch.einsum("vpij,nj->vpni", rotations, s)


def _shift_phase(
    shifts_2d: torch.Tensor | None,
    shifts_3d: torch.Tensor | None,
    coord_y: torch.Tensor,
    coord_x: torch.Tensor,
    k: torch.Tensor,
    proj_sidelength: int,
    sidelength: int,
) -> torch.Tensor | None:
    """Combined phase of the 2D (image-plane) and 3D (volume-frame) shifts.

    The 2D ramp uses the slice's own frequencies ``(n,)``, the 3D ramp the
    rotated sample coordinate ``k (bv, bp, n, 3)``, as in
    ``_slice_3d_shift_phase``. ``(bv, bp, n)``, or ``None`` without shifts.
    """
    phase = None
    if shifts_2d is not None:
        ramp = coord_y * shifts_2d[..., 0, None] + coord_x * shifts_2d[..., 1, None]
        phase = ramp * (-2.0 * math.pi / proj_sidelength)
    if shifts_3d is not None:
        ramp = torch.matmul(k, shifts_3d.unsqueeze(-1)).squeeze(-1)
        ramp = ramp * (-2.0 * math.pi / sidelength)
        phase = ramp if phase is None else phase + ramp
    return phase


def extract_slices_3d(
    reconstruction: torch.Tensor,
    rotations: torch.Tensor,
    shifts_2d: torch.Tensor | None,
    shifts_3d: torch.Tensor | None,
    output_shape: tuple[int, int] | None,
    fftfreq_max: float | None,
    interpolation: str,
    ewald_curvature: float = 0.0,
    mag_params: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract complex ``(bv, bp, h, w)`` central slices from rfft volumes.

    Same arguments as ``ExtractSlices3D.apply``: zyx ``rotations``, yx
    ``shifts_2d`` and zyx ``shifts_3d``, in the kernels' ``(bv, bp, ...)`` layout.
    Autograd differentiates the slices w.r.t. ``mag_params`` as well, through
    each pixel's sample coordinate and the ``1 / |det A|`` scale.

    Only the pixels inside the cutoff are sampled, a chunk of poses at a time,
    and rotations shared by the volumes are turned into a stencil once.
    """
    device = reconstruction.device
    reconstruction, bv, sidelength, _ = validate_reconstruction(reconstruction)
    interp_code(interpolation)
    rotations, _, bp = prep_rotations(rotations, bv, device)
    shifts_2d_t, has_shifts_2d = prep_shifts_2d(shifts_2d, bv, bp, device)
    shifts_3d_t, has_shifts_3d = prep_shifts_3d(shifts_3d, bv, bp, device)

    if output_shape is None:
        proj_sidelength = sidelength
    else:
        if len(output_shape) != 2 or output_shape[0] != output_shape[1]:
            raise ValueError(f"output_shape {output_shape} must be square")
        proj_sidelength = int(output_shape[0])
    radius = radius_cutoff(fftfreq_max, proj_sidelength)

    coord_y, coord_x, s, inside = _slice_coordinates(
        proj_sidelength,
        radius,
        sampling_scale(sidelength, proj_sidelength),
        float(ewald_curvature),
        device,
        mag_params,
    )
    shape = inside.shape
    keep = _kept_pixels(inside)
    coord_y = _select_pixels(coord_y.reshape(-1), keep)
    coord_x = _select_pixels(coord_x.reshape(-1), keep)
    s = s.reshape(-1, 3)
    if keep is not None:
        s = s.index_select(0, keep)

    reconstruction = reconstruction.to(torch.complex64)
    chunks = []
    for poses in pose_chunks(bp, s.shape[0], bv, 3, interpolation, device):
        k = _rotate(rotations[:, poses], s)
        values = gather(reconstruction, k, interpolation)
        phase = _shift_phase(
            shifts_2d_t[:, poses] if has_shifts_2d else None,
            shifts_3d_t[:, poses] if has_shifts_3d else None,
            coord_y,
            coord_x,
            k,
            proj_sidelength,
            sidelength,
        )
        if phase is not None:
            values = values * torch.complex(torch.cos(phase), torch.sin(phase))
        chunks.append(values)
    slices = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
    if mag_params is not None:
        # the DFT of the image at A r carries 1 / |det A|
        slices = slices * mag_params[4].to(device, torch.float32)
    slices = _restore_pixels(slices, keep, shape[0] * shape[1])
    return slices.reshape(bv, bp, *shape)


def insert_slices_3d(
    projections: torch.Tensor,
    weights: torch.Tensor | None,
    rotations: torch.Tensor,
    shifts_2d: torch.Tensor | None,
    shifts_3d: torch.Tensor | None,
    volume_shape: tuple[int, int, int],
    fftfreq_max: float | None,
    interpolation: str,
    ewald_curvature: float = 0.0,
    mag_params: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert complex central slices into Hermitian rfft volumes (+ weights).

    Same arguments as ``InsertSlices3D.apply``: ``projections`` is ``(bp, h, w)``
    or ``(bv, bp, h, w)``, ``volume_shape`` the real-space ``(d, d, d)``.
    Returns the ``(bv, d, d, d // 2 + 1)`` data volume and the matching weight
    volume (of unit weights if ``weights`` is ``None``). Each input pixel's value
    and weight are scaled so that every Hermitian pair of
    the input counts once (``input_pixel_scale``, ``_input_pixel_scale`` in
    ``_common.mojo``).

    Only the pixels that count (inside the cutoff, with a non-zero scale) are
    inserted, a chunk of poses at a time.
    """
    if projections.dim() == 3:
        projections = projections.unsqueeze(0)
        if weights is not None and weights.dim() == 3:
            weights = weights.unsqueeze(0)
    if projections.dim() != 4 or not projections.is_complex():
        raise ValueError("projections must be complex (bv, bp, h, w)")
    bv, bp, h, w = projections.shape
    if w != h // 2 + 1:
        raise ValueError("projections must be square rfft images (w == h // 2 + 1)")
    if weights is not None and weights.shape != projections.shape:
        raise ValueError("weights must match projections shape")
    interp_code(interpolation)

    device = projections.device
    rotations, bv_rot, bp_rot = prep_rotations(rotations, bv, device)
    if bp_rot != bp:
        raise ValueError("rotations pose count must match slices")
    shifts_2d_t, has_shifts_2d = prep_shifts_2d(shifts_2d, bv, bp, device)
    shifts_3d_t, has_shifts_3d = prep_shifts_3d(shifts_3d, bv, bp, device)
    sidelength = validate_volume_shape(volume_shape)[0]
    # the cutoff is in slice pixels, as the extraction's
    radius = radius_cutoff(fftfreq_max, h)

    coord_y, coord_x, s, inside = _slice_coordinates(
        h,
        radius,
        sampling_scale(sidelength, h),
        float(ewald_curvature),
        device,
        mag_params,
    )
    # each input pixel's Hermitian weight and the magnification's 1 / |det A|
    scale = input_pixel_scale(h, device)
    keep = _kept_pixels(inside & (scale != 0))
    scale = _select_pixels(scale.reshape(-1), keep)
    if mag_params is not None:
        scale = scale * mag_params[4].to(device, torch.float32)
    coord_y = _select_pixels(coord_y.reshape(-1), keep)
    coord_x = _select_pixels(coord_x.reshape(-1), keep)
    s = s.reshape(-1, 3)
    if keep is not None:
        s = s.index_select(0, keep)

    projections = projections.reshape(bv, bp, h * w)
    if weights is not None:
        weights = weights.reshape(bv, bp, h * w)
    shape = (sidelength, sidelength, sidelength // 2 + 1)
    size = math.prod(shape)
    data = torch.zeros(bv, size, 2, dtype=torch.float32, device=device)
    # unit weights under rotations the volumes share give one weight volume
    bv_weights = bv_rot if weights is None else bv
    weight_array = torch.zeros(bv_weights, size, dtype=torch.float32, device=device)
    for poses in pose_chunks(bp, s.shape[0], bv, 3, interpolation, device):
        k = _rotate(rotations[:, poses], s)
        values = _select_pixels(projections[:, poses], keep).to(torch.complex64)
        values = values * scale
        phase = _shift_phase(
            shifts_2d_t[:, poses] if has_shifts_2d else None,
            shifts_3d_t[:, poses] if has_shifts_3d else None,
            coord_y,
            coord_x,
            k,
            h,
            sidelength,
        )
        if phase is not None:
            # the conjugate phase: the adjoint of the forward shift
            values = values * torch.complex(torch.cos(phase), -torch.sin(phase))
        if weights is None:
            chunk_weights = scale
        else:
            chunk_weights = _select_pixels(weights[:, poses], keep)
            chunk_weights = chunk_weights.to(torch.float32) * scale
        scatter_add_(
            data, weight_array, values, chunk_weights, k, sidelength, interpolation
        )
    volume = torch.view_as_complex(data).view(bv, *shape)
    weight_volume = weight_array.view(bv_weights, *shape)
    symmetrise_(volume, weight_volume)
    if bv_weights != bv:
        weight_volume = weight_volume.repeat(bv, 1, 1, 1)
    return volume, weight_volume
