"""Real-space backprojection: 2D images -> 3D volume.

The real-space layer over `insertion`, and the adjoint of
`project`: pad, ``rfftn`` over the spatial dims, insert central slices,
normalise by the accumulated density, ``irfftn`` back, correct
for the interpolation kernel, unpad.

The backend is chosen per call (see `backend`). The Mojo kernels follow
the input tensor's device: a CPU tensor runs the multithreaded CPU kernel, an
``mps`` / ``cuda`` tensor the GPU kernel on that device.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._backend._common import magnification_params
from ._gridding import gridding_correction
from .insertion import (
    insert_central_slices_rfft_3d,
    insert_central_slices_rfft_3d_multichannel,
)
from .project import _pad_width


def _backproject(
    images: torch.Tensor,
    rotation_matrices: torch.Tensor,
    shifts_3d: torch.Tensor | None,
    shifts_2d: torch.Tensor | None,
    weights: torch.Tensor | None,
    pad_factor: float,
    fftfreq_max: float | None,
    interpolation: str,
    transform_matrix: torch.Tensor | None,
    apply_ewald_curvature: bool,
    ewald_voltage_kv: float,
    ewald_flip_sign: bool,
    ewald_px_size: float,
    insert_fn,
) -> torch.Tensor:
    """Shared pipeline; ``insert_fn`` picks the single / multichannel rank form."""
    # the kernels compute in float32; the volume comes back in the images' dtype
    dtype = images.dtype
    if images.dim() < 2 or images.shape[-1] != images.shape[-2]:
        raise ValueError(f"images must be square, got shape {tuple(images.shape)}")
    pad = _pad_width(images.shape[-1], pad_factor)
    if pad > 0:
        images = F.pad(images, pad=[pad] * 4)
    box = images.shape[-1]

    if images.shape[0] == 0:  # no images: torch's FFTs reject an empty batch
        image_rfft = images.new_zeros(
            (*images.shape[:-1], box // 2 + 1), dtype=torch.complex64
        )
    else:
        image_rfft = torch.fft.rfftn(
            torch.fft.ifftshift(images, dim=(-2, -1)), dim=(-2, -1)
        ).contiguous()
    mag_params = magnification_params(transform_matrix)
    if mag_params is not None:
        # the insertion scales each sample by 1 / |det A| (the adjoint of the
        # projection's), and the images' DFTs carry that scale already: undo it.
        # Also for an identity matrix, whose gradient has this scale's part too
        image_rfft = image_rfft / mag_params[4].to(torch.float32).to(images.device)

    # the rfft layer takes the inverse (image -> volume) rotation of the active
    # rotation the real-space layer accepts; the weight volume is the sampling
    # density (unit weights), modulated by any caller weights
    volume_rfft, weight_volume = insert_fn(
        image_rfft,
        (box, box, box),
        rotation_matrices.transpose(-1, -2),
        shifts_3d=shifts_3d,
        shifts_2d=shifts_2d,
        weights=weights,
        fftfreq_max=fftfreq_max,
        interpolation=interpolation,
        transform_matrix=transform_matrix,
        apply_ewald_curvature=apply_ewald_curvature,
        ewald_voltage_kv=ewald_voltage_kv,
        ewald_flip_sign=ewald_flip_sign,
        ewald_px_size=ewald_px_size,
    )
    # clamped so sparsely sampled high frequencies are not amplified into noise
    volume_rfft = volume_rfft / torch.clamp(weight_volume, min=1.0)

    volume = torch.fft.fftshift(
        torch.fft.irfftn(volume_rfft, dim=(-3, -2, -1), s=(box, box, box)),
        dim=(-3, -2, -1),
    )
    # undo the apodization the interpolation kernel imposed during insertion
    volume = volume / gridding_correction(box, interpolation, device=volume.device)
    if pad > 0:
        volume = F.pad(volume, pad=[-pad] * 6)
    return volume.to(dtype)


def backproject_2d_to_3d(
    images: torch.Tensor,
    rotation_matrices: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    shifts_2d: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    pad_factor: float = 2.0,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> torch.Tensor:
    """Reconstruct a real cubic volume from real 2D images.

    Density-weighted backprojection: each voxel is the sampling-weighted average
    of the slices that touch it, then corrected for the interpolation kernel.

    Parameters
    ----------
    images : torch.Tensor
        Real ``(bp, d, d)`` square projection images, centred on pixel
        ``d // 2``, of any side. Their device selects the CPU/GPU backend.
    rotation_matrices : torch.Tensor
        Real ``(3, 3)`` or ``(bp, 3, 3)`` zyx rotation matrices,
        the same convention as `project_3d_to_2d`: each image is a
        projection along z of the volume rotated by its matrix (an active
        rotation). These are the transpose of the matrices
        `insert_central_slices_rfft_3d` takes for the same image.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` zyx shifts in the volume frame; the conjugate
        phase ramp is applied (adjoint of the forward shift).
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` yx image-plane shifts; likewise conjugated.
    weights : torch.Tensor | None
        Optional real per-pixel weights (e.g. CTF^2) on the *padded* rfft
        slices, modulating each sample's contribution to the density.
    pad_factor : float
        Real-space padding applied before the transform; ``2.0`` (default)
        doubles the box. Must be ``>= 1.0``.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to include; input
        pixels beyond it are ignored. Defaults to ``0.5``; ``None`` keeps every
        frequency, the image corners included.
    interpolation : str
        ``"linear"`` (trilinear, default) or ``"cubic"`` (tricubic Catmull-Rom).
        The gridding correction follows this choice.
    transform_matrix : torch.Tensor | None
        Optional ``(2, 2)`` anisotropic magnification ``A`` in real space (yx) of
        the images, as `project_3d_to_2d` applies it: each pixel goes back
        where the unmagnified projection has it, and the ``1 / |det A|`` the
        images' DFTs carry is undone. Differentiable, the density weights'
        dependence on it included.
    apply_ewald_curvature : bool
        If True, bend the central slice onto an Ewald sphere. If False (default),
        use a flat central slice.
    ewald_voltage_kv : float
        Acceleration voltage in kV (default 300.0); sets the wavelength.
    ewald_flip_sign : bool
        If True, flip the sign of the Ewald curvature.
    ewald_px_size : float
        Pixel size in Angstroms / pixel.

    Returns
    -------
    volume : torch.Tensor
        Real ``(d, d, d)`` reconstruction, on the input device.

    Notes
    -----
    Implementation: ``backproject.py::_backproject``,
    which calls `insert_central_slices_rfft_3d`.
    """
    if images.dim() != 3:
        raise ValueError(
            "images must be (bp, d, d); use backproject_2d_to_3d_multichannel for "
            "(bp, bv, d, d)"
        )
    return _backproject(
        images,
        rotation_matrices,
        shifts_3d,
        shifts_2d,
        weights,
        pad_factor,
        fftfreq_max,
        interpolation,
        transform_matrix,
        apply_ewald_curvature,
        ewald_voltage_kv,
        ewald_flip_sign,
        ewald_px_size,
        insert_central_slices_rfft_3d,
    )


def backproject_2d_to_3d_multichannel(
    images: torch.Tensor,
    rotation_matrices: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    shifts_2d: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    pad_factor: float = 2.0,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> torch.Tensor:
    """Reconstruct a batch of real cubic volumes from real 2D images.

    As `backproject_2d_to_3d`, for ``bv`` volumes at once, with rotations
    shared across the volumes or given per volume.

    Parameters
    ----------
    images : torch.Tensor
        Real ``(bp, bv, d, d)`` square projection images (pose-major), centred
        on pixel ``d // 2``.
    rotation_matrices : torch.Tensor
        Real ``(bp, 3, 3)`` (shared) or ``(bv, bp, 3, 3)`` (per volume) zyx
        rotation matrices, as for `project_3d_to_2d_multichannel` (active).
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` or ``(bv, bp, 3)`` zyx shifts in the volume frame; the
        conjugate phase ramp is applied (the adjoint of the forward shift).
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` or ``(bv, bp, 2)`` yx shifts in the image plane; likewise
        conjugated.
    weights : torch.Tensor | None
        Optional real per-pixel weights (e.g. CTF^2) on the *padded* rfft
        slices, modulating each sample's contribution to the density.
    pad_factor : float
        Real-space padding applied before the transform; ``2.0`` (default)
        doubles the box. Must be ``>= 1.0``.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to include; input
        pixels beyond it are ignored. Defaults to ``0.5``; ``None`` keeps every
        frequency.
    interpolation : str
        ``"linear"`` (trilinear, default) or ``"cubic"`` (tricubic Catmull-Rom).
        The gridding correction follows this choice.
    transform_matrix : torch.Tensor | None
        Optional ``(2, 2)`` anisotropic magnification ``A`` in real space (yx)
        of the images, undone as in `backproject_2d_to_3d`. Differentiable.
    apply_ewald_curvature : bool
        If True, bend the central slice onto an Ewald sphere. If False (default),
        use a flat central slice.
    ewald_voltage_kv : float
        Acceleration voltage in kV (default 300.0); sets the wavelength.
    ewald_flip_sign : bool
        If True, flip the sign of the Ewald curvature.
    ewald_px_size : float
        Pixel size in Angstroms / pixel.

    Returns
    -------
    volumes : torch.Tensor
        Real ``(bv, d, d, d)`` reconstructions, on the input device.

    Notes
    -----
    Implementation: ``backproject.py::_backproject``,
    which calls `insert_central_slices_rfft_3d_multichannel`.
    """
    if images.dim() != 4:
        raise ValueError("images must be (bp, bv, d, d) for multi-channel")
    return _backproject(
        images,
        rotation_matrices,
        shifts_3d,
        shifts_2d,
        weights,
        pad_factor,
        fftfreq_max,
        interpolation,
        transform_matrix,
        apply_ewald_curvature,
        ewald_voltage_kv,
        ewald_flip_sign,
        ewald_px_size,
        insert_central_slices_rfft_3d_multichannel,
    )
