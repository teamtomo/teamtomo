"""Real-space projection: 3D volume -> 2D images, 2D image -> 1D lines.

The real-space layer over `extraction`: subtract the edge mean, pad,
correct for the interpolation kernel, ``rfftn`` over the spatial dims, extract
central slices (or lines), ``irfftn`` back, unpad, add the
edge mean's projection back. Callers work entirely in real space; the rfft
layout is an implementation detail.

The edge mean is the mean of the voxels within 4 of
the box faces (fewer in a box under 10) is subtracted before the zero padding,
so a volume with a non-zero background doesn't meet the padding at a step, which
would ring. It comes back afterwards as the projection of that constant through
the box, ``mean * d``, exact for projections along an axis (and unchanged by a
magnification).

The backend is chosen per call (see `backend`). The Mojo kernels follow
the input tensor's device: a CPU tensor runs the multithreaded CPU kernel, an
``mps`` / ``cuda`` tensor the GPU kernel on that device.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._gridding import gridding_correction
from .extraction import (
    extract_central_lines_rfft_2d,
    extract_central_lines_rfft_2d_multichannel,
    extract_central_slices_rfft_3d,
    extract_central_slices_rfft_3d_multichannel,
)
from .volume_utils import boundary_shell_average


def _pad_width(sidelength: int, pad_factor: float) -> int:
    """Per-side padding for ``pad_factor``."""
    if pad_factor < 1.0:
        raise ValueError("pad_factor must be >= 1.0")
    if pad_factor == 1.0:
        return 0
    return int((sidelength * (pad_factor - 1.0)) // 2)


def _edge_mean(x: torch.Tensor, ndim: int) -> torch.Tensor:
    """Mean within 4 pixels of the box faces, ``()`` or per channel ``(bv,)``.

    A box too small for that shell (side under 10) takes
    the widest shell that leaves an interior, and one under 4 every pixel.
    """
    shape = tuple(x.shape[-ndim:])
    if len(set(shape)) != 1:
        kind = "volume must be cubic" if ndim == 3 else "image must be square"
        raise ValueError(f"{kind}, got {tuple(x.shape)}")
    n = min(4, shape[0] // 2 - 1)
    if n < 1:
        return x.mean(dim=tuple(range(-ndim, 0)))
    return boundary_shell_average(x, n=n, n_spatial_dims=ndim)


def prepare_volume_for_slicing(
    volume: torch.Tensor, *, pad_factor: float = 2.0, interpolation: str = "linear"
) -> torch.Tensor:
    """Transform a real volume once, to extract central slices from it many times.

    `project_3d_to_2d` prepares its volume at every call. Matching or refining
    against a fixed volume is faster with this once and
    `extract_central_slices_rfft_3d` for every set of poses.

    Parameters
    ----------
    volume : torch.Tensor
        Real cubic volumes ``(..., d, d, d)``, each centred on voxel ``d // 2``.
        They are padded with zeros, so subtract a non-zero background first.
    pad_factor : float
        Real-space padding applied before the transform; ``2.0`` (default)
        doubles the box. Must be ``>= 1.0``.
    interpolation : str
        ``"linear"`` or ``"cubic"``: how the slices will be interpolated, which
        the gridding correction must match.

    Returns
    -------
    volume_rfft : torch.Tensor
        Unnormalised rfft ``(..., p, p, p // 2 + 1)`` of the padded volumes,
        with the centre voxel at the origin.
    """
    if volume.dim() < 3 or len(set(volume.shape[-3:])) != 1:
        raise ValueError(f"volume must be cubic, got {tuple(volume.shape)}")
    sidelength = volume.shape[-1]
    pad = _pad_width(sidelength, pad_factor)
    # de-apodize *before* the transform so the interpolation puts it back
    volume = volume / gridding_correction(
        sidelength + 2 * pad, interpolation, device=volume.device, crop=sidelength
    )
    if pad > 0:
        volume = F.pad(volume, pad=[pad] * 6)
    # the centre voxel (n // 2) to the origin; for odd n only ifftshift does that
    dims = (-3, -2, -1)
    return torch.fft.rfftn(torch.fft.ifftshift(volume, dim=dims), dim=dims)


def _project(
    volume: torch.Tensor,
    rotation_matrices: torch.Tensor,
    shifts_3d: torch.Tensor | None,
    shifts_2d: torch.Tensor | None,
    pad_factor: float,
    fftfreq_max: float | None,
    interpolation: str,
    transform_matrix: torch.Tensor | None,
    apply_ewald_curvature: bool,
    ewald_voltage_kv: float,
    ewald_flip_sign: bool,
    ewald_px_size: float,
    extract_fn,
) -> torch.Tensor:
    """Shared pipeline; ``extract_fn`` picks the single / multichannel rank form."""
    # the kernels compute in float32; the images come back in the volume's dtype
    dtype = volume.dtype
    sidelength = volume.shape[-1]
    pad = _pad_width(sidelength, pad_factor)
    # () or (bv,): the padding continues the volume from its edge mean, not 0
    edge_mean = _edge_mean(volume, ndim=3)
    volume = volume - edge_mean[..., None, None, None]
    volume_rfft = prepare_volume_for_slicing(
        volume, pad_factor=pad_factor, interpolation=interpolation
    )
    box = sidelength + 2 * pad
    # the rfft layer takes the inverse (image -> volume) rotation of the active
    # rotation the real-space layer accepts
    slices = extract_fn(
        volume_rfft.contiguous(),
        rotation_matrices.transpose(-1, -2),
        shifts_3d=shifts_3d,
        shifts_2d=shifts_2d,
        fftfreq_max=fftfreq_max,
        interpolation=interpolation,
        transform_matrix=transform_matrix,
        apply_ewald_curvature=apply_ewald_curvature,
        ewald_voltage_kv=ewald_voltage_kv,
        ewald_flip_sign=ewald_flip_sign,
        ewald_px_size=ewald_px_size,
    )
    if slices.shape[0] == 0:  # no poses: torch's FFTs reject an empty batch
        images = slices.new_zeros((*slices.shape[:-2], box, box), dtype=torch.float32)
    else:
        images = torch.fft.fftshift(
            torch.fft.irfftn(slices, dim=(-2, -1), s=(box, box)), dim=(-2, -1)
        )
    if pad > 0:
        images = F.pad(images, pad=[-pad] * 4)
    # the edge mean's projection through the unpadded box, a constant that a
    # magnification leaves as it is; broadcasts over (bp, d, d) or, per channel,
    # (bp, bv, d, d)
    return (images + (edge_mean * sidelength)[..., None, None]).to(dtype)


def project_3d_to_2d(
    volume: torch.Tensor,
    rotation_matrices: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    shifts_2d: torch.Tensor | None = None,
    pad_factor: float = 2.0,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> torch.Tensor:
    """Project a real cubic volume to real 2D images.

    Parameters
    ----------
    volume : torch.Tensor
        Real cubic volume ``(d, d, d)``, centred on voxel ``d // 2``, of any
        side. Its device selects the CPU/GPU backend.
    rotation_matrices : torch.Tensor
        Real ``(3, 3)`` or ``(bp, 3, 3)`` zyx rotation matrices.
        Each image is a projection along z of the volume rotated by its matrix
        (an active rotation), the same convention as
        `torch_fourier_slice.project_3d_to_2d`. These are the transpose of
        the matrices `extract_central_slices_rfft_3d` takes for the same
        image.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` zyx shifts in the volume frame, applied before
        the rotation.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` yx shifts in the image plane, applied after.
    pad_factor : float
        Real-space padding applied before the transform; ``2.0`` (default)
        doubles the box. Must be ``>= 1.0``.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to include; output
        pixels beyond it are left at zero. Defaults to ``0.5``; ``None`` keeps
        every frequency, the image corners included.
    interpolation : str
        ``"linear"`` (trilinear, default) or ``"cubic"`` (tricubic Catmull-Rom).
        The gridding correction follows this choice.
    transform_matrix : torch.Tensor | None
        Optional ``(2, 2)`` anisotropic magnification ``A`` in real space (yx),
        as in `torch_fourier_slice.project_3d_to_2d`: the image at ``r`` is
        the projection at ``A r``. The kernel applies it to each pixel's sample
        position, so it costs no extra interpolation. Differentiable, as in
        `extract_central_slices_rfft_3d`, so it can be refined.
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
    images : torch.Tensor
        Real ``(bp, d, d)`` projection images, on the input device.

    Notes
    -----
    Implementation: ``project.py::_project``,
    which calls `extract_central_slices_rfft_3d`.
    """
    if volume.dim() != 3:
        raise ValueError(
            "volume must be (d, d, d); use project_3d_to_2d_multichannel for "
            "(bv, d, d, d)"
        )
    return _project(
        volume,
        rotation_matrices,
        shifts_3d,
        shifts_2d,
        pad_factor,
        fftfreq_max,
        interpolation,
        transform_matrix,
        apply_ewald_curvature,
        ewald_voltage_kv,
        ewald_flip_sign,
        ewald_px_size,
        extract_central_slices_rfft_3d,
    )


def project_3d_to_2d_multichannel(
    volume: torch.Tensor,
    rotation_matrices: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    shifts_2d: torch.Tensor | None = None,
    pad_factor: float = 2.0,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> torch.Tensor:
    """Project a batch of real cubic volumes to real 2D images.

    As `project_3d_to_2d`, for ``bv`` volumes at once, with rotations shared
    across the volumes or given per volume.

    Parameters
    ----------
    volume : torch.Tensor
        Real cubic volumes ``(bv, d, d, d)``, each centred on voxel ``d // 2``.
    rotation_matrices : torch.Tensor
        Real ``(bp, 3, 3)`` (shared) or ``(bv, bp, 3, 3)`` (per volume) zyx
        rotation matrices; each image is a projection along z of the volume
        rotated by its matrix (an active rotation).
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` or ``(bv, bp, 3)`` zyx shifts in the volume frame, applied
        before the rotation.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` or ``(bv, bp, 2)`` yx shifts in the image plane, applied
        after the rotation.
    pad_factor : float
        Real-space padding applied before the transform; ``2.0`` (default)
        doubles the box. Must be ``>= 1.0``.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to include. Defaults to
        ``0.5``; ``None`` keeps every frequency, the image corners included.
    interpolation : str
        ``"linear"`` (trilinear, default) or ``"cubic"`` (tricubic Catmull-Rom).
        The gridding correction follows this choice.
    transform_matrix : torch.Tensor | None
        Optional ``(2, 2)`` anisotropic magnification ``A`` in real space (yx):
        the image at ``r`` is the projection at ``A r``. Differentiable.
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
    images : torch.Tensor
        Real ``(bp, bv, d, d)`` projection images (pose-major), on the input
        device.

    Notes
    -----
    Implementation: ``project.py::_project``,
    which calls `extract_central_slices_rfft_3d_multichannel`.
    """
    if volume.dim() != 4:
        raise ValueError("volume must be (bv, d, d, d) for multi-channel")
    return _project(
        volume,
        rotation_matrices,
        shifts_3d,
        shifts_2d,
        pad_factor,
        fftfreq_max,
        interpolation,
        transform_matrix,
        apply_ewald_curvature,
        ewald_voltage_kv,
        ewald_flip_sign,
        ewald_px_size,
        extract_central_slices_rfft_3d_multichannel,
    )


def _project_2d(
    image: torch.Tensor,
    directions: torch.Tensor,
    shifts_2d: torch.Tensor | None,
    pad_factor: float,
    fftfreq_max: float | None,
    interpolation: str,
    extract_fn,
) -> torch.Tensor:
    """Shared 2D -> 1D pipeline; ``extract_fn`` picks the single / multichannel form."""
    # the kernels compute in float32; the lines come back in the image's dtype
    dtype = image.dtype
    sidelength = image.shape[-1]
    pad = _pad_width(sidelength, pad_factor)
    # () or (bv,): the padding continues the image from its edge mean, not 0
    edge_mean = _edge_mean(image, ndim=2)
    image = image - edge_mean[..., None, None]
    if pad > 0:
        image = F.pad(image, pad=[pad] * 4)
    box = image.shape[-1]

    # de-apodize *before* the transform so the interpolation puts it back
    image = image / gridding_correction(box, interpolation, device=image.device, ndim=2)

    # the centre pixel (n // 2) to the origin; for odd n only ifftshift does that
    image_rfft = torch.fft.rfftn(torch.fft.ifftshift(image, dim=(-2, -1)), dim=(-2, -1))
    # a line along a direction is the same in both layers: no transpose
    lines = extract_fn(
        image_rfft.contiguous(),
        directions,
        shifts_2d=shifts_2d,
        fftfreq_max=fftfreq_max,
        interpolation=interpolation,
    )
    if lines.shape[0] == 0:  # no directions: torch's FFTs reject an empty batch
        lines = lines.new_zeros((*lines.shape[:-1], box), dtype=torch.float32)
    else:
        lines = torch.fft.fftshift(torch.fft.irfft(lines, n=box, dim=-1), dim=-1)
    if pad > 0:
        lines = F.pad(lines, pad=[-pad] * 2)
    # add back the edge mean, projected through the unpadded box
    return (lines + (edge_mean * sidelength)[..., None]).to(dtype)


def project_2d_to_1d(
    image: torch.Tensor,
    directions: torch.Tensor,
    *,
    shifts_2d: torch.Tensor | None = None,
    pad_factor: float = 2.0,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Project a real square image onto lines.

    Each line is the image's projection onto a direction ``u``: its pixel ``s``
    (counted from the centre pixel ``d // 2``) sums the image along the line
    through ``s * u`` perpendicular to ``u``, a row of the Radon transform. By the
    projection-slice theorem it is the central line of the image's DFT along
    ``u``, which is how it is computed.

    Parameters
    ----------
    image : torch.Tensor
        Real square image ``(d, d)``, centred on pixel ``d // 2``, of any side.
        Its device selects the CPU/GPU backend.
    directions : torch.Tensor
        Real ``(2,)`` or ``(bp, 2)`` yx unit vectors ``u``. A
        direction poses a line in real and Fourier space
        alike, so these are the directions `extract_central_lines_rfft_2d`
        takes for the same lines. For the 2D rotation matrix ``R`` (xy) that
        ``project_2d_to_1d`` took before 0.7.0, ``u`` is the first row of ``R``,
        reversed to yx.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` yx shifts of the image, applied before projecting.
    pad_factor : float
        Real-space padding applied before the transform; ``2.0`` (default)
        doubles the box. Must be ``>= 1.0``.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to include. Defaults to
        ``0.5``. A line has no corners, so ``None`` gives the same lines.
    interpolation : str
        ``"linear"`` (bilinear, default) or ``"cubic"`` (bicubic Catmull-Rom). The
        gridding correction follows this choice.

    Returns
    -------
    lines : torch.Tensor
        Real ``(bp, d)`` projections, on the input device.

    Notes
    -----
    Implementation: ``project.py::_project_2d``,
    which calls `extract_central_lines_rfft_2d`.
    """
    if image.dim() != 2:
        raise ValueError(
            "image must be (d, d); use project_2d_to_1d_multichannel for (bv, d, d)"
        )
    return _project_2d(
        image,
        directions,
        shifts_2d,
        pad_factor,
        fftfreq_max,
        interpolation,
        extract_central_lines_rfft_2d,
    )


def project_2d_to_1d_multichannel(
    image: torch.Tensor,
    directions: torch.Tensor,
    *,
    shifts_2d: torch.Tensor | None = None,
    pad_factor: float = 2.0,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Project a batch of real square images onto lines.

    As `project_2d_to_1d`, for ``bv`` images at once, with directions shared
    across the images or given per image.

    Parameters
    ----------
    image : torch.Tensor
        Real square images ``(bv, d, d)``, each centred on pixel ``d // 2``.
    directions : torch.Tensor
        Real ``(bp, 2)`` (shared) or ``(bv, bp, 2)`` (per image) yx unit
        vectors ``u`` to project onto.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` or ``(bv, bp, 2)`` yx shifts of the images, applied
        before projecting.
    pad_factor : float
        Real-space padding applied before the transform; ``2.0`` (default)
        doubles the box. Must be ``>= 1.0``.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to include. Defaults to
        ``0.5``.
    interpolation : str
        ``"linear"`` (bilinear, default) or ``"cubic"`` (bicubic Catmull-Rom).
        The gridding correction follows this choice.

    Returns
    -------
    lines : torch.Tensor
        Real ``(bp, bv, d)`` projections (pose-major), on the input device.

    Notes
    -----
    Implementation: ``project.py::_project_2d``,
    which calls `extract_central_lines_rfft_2d_multichannel`.
    """
    if image.dim() != 3:
        raise ValueError("image must be (bv, d, d) for multi-channel")
    return _project_2d(
        image,
        directions,
        shifts_2d,
        pad_factor,
        fftfreq_max,
        interpolation,
        extract_central_lines_rfft_2d_multichannel,
    )
