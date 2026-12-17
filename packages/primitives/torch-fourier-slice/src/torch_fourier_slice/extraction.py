"""Central-slice / central-line extraction (rfft layer).

Central slices: 3D volume -> 2D slices
--------------------------------------

The rfft-level forward operator: sample 2D central slices from a 3D rfft volume
(DC at origin), the Fourier-slice theorem's forward direction. Differentiable
w.r.t. the volume, rotation_matrices, 2D / 3D shifts and transform_matrix.

Two rank forms share one Mojo kernel; the Python layer only squeezes / transposes:

- single volume: ``volume_rfft (d, h, w)`` -> ``slices (bp, h, w)``
- multi-channel:  ``volume_rfft (bv, d, h, w)`` -> ``slices (bp, bv, h, w)``
  (poses shared across volumes, or per-volume via
  ``rotation_matrices (bv, bp, 3, 3)``).

Shared parameters (both forms):

- ``rotation_matrices``: ``(3, 3)`` / ``(bp, 3, 3)`` (single volume) or also
  ``(bv, bp, 3, 3)`` for per-volume poses (multi-channel). They act on zyx
  vectors. Each matrix rotates the slice's
  frequency coordinates (image frame) into the volume frame, a passive
  rotation: the slice extracted with R is that of the volume rotated by R^T.
  The real-space `project_3d_to_2d` takes the active rotation R.
- ``shifts_3d``: optional ``(bp, 3)`` zyx shifts in the volume frame (before
  rotation); ``shifts_2d``: optional ``(bp, 2)`` yx shifts in the projection
  plane (after rotation). The multi-channel form also takes ``(bv, bp, 3)`` /
  ``(bv, bp, 2)``, one set per volume.
- ``output_shape``: ``(H_out, W_out)`` square, of any side, default ``(h, h)``. The
  volume and the slices share a pixel size, so slice frequency index ``k``
  samples the volume at ``k * h / H_out``, so a volume padded to twice the
  output's side is oversampled twofold.
- ``fftfreq_max``: cutoff in cycles/pixel, default ``0.5`` (Nyquist); ``None``
  keeps every frequency, the slice corners included;
  ``interpolation``: ``"linear"`` / ``"cubic"``.
- ``transform_matrix``: optional ``(2, 2)`` anisotropic magnification ``A`` in
  real space (yx): the slice is the DFT of the image
  whose value at ``r`` is the unmagnified projection's at ``A r``. Each pixel at
  frequency ``k`` samples ``(A^-1)^T k`` before the Ewald offset and the
  rotation, inside the kernel, and its value carries that change of variables'
  ``1 / |det A|``. Differentiable: the pose-gradient kernel's spatial gradient,
  taken back through the rotation, gives each pixel's part of the gradient w.r.t.
  ``(A^-1)^T`` (with the Ewald offset's dependence on it), and the scale adds
  its own term.
- ``apply_ewald_curvature`` / ``ewald_voltage_kv`` / ``ewald_flip_sign`` /
  ``ewald_px_size``: bend the slice onto an Ewald sphere (default: flat slice).

Central lines: 3D volume -> 1D lines
------------------------------------

Sample 1D central lines from a 3D rfft volume (DC at origin), each posed by a
**direction** on the sphere. A
central line is the degenerate central slice whose in-plane (y) axis is collapsed
to the single DC row -- the projection-slice theorem applied a second time (a
line through the origin of a slice is a line through the origin of the 3D
transform). A line is a complex rfft half-line sampled along a direction ``u``
(a unit vector, the real-space line direction, unchanged in Fourier space);
``line(-u) = conj(line(u))``. A line needs only its direction, not a rotation
matrix: its values don't change with a rotation about its own axis.

Differentiable w.r.t. the volume (adjoint = 1D->3D line scatter), the
``directions`` (a 3-vector gradient per line) and ``shifts_3d``.

Two rank forms share one Mojo kernel; the Python layer only squeezes / transposes:

- single volume: ``volume_rfft (d, h, w)`` -> ``lines (bp, w)``
- multi-channel:  ``volume_rfft (bv, d, h, w)`` -> ``lines (bp, bv, w)``
  (directions shared across volumes, or per-volume via ``(bv, bp, 3)``).

Central lines: 2D image -> 1D lines
-----------------------------------

Sample 1D central lines from a 2D rfft image (DC at origin), indexed by a
**direction** ``u`` on the circle (a unit vector). ``line[s] =
F(s*u)``; by the projection-slice theorem this is the 1D FT of the image's
projection onto the ``u`` axis (a Radon sinogram row).

Differentiable w.r.t. the image (adjoint = 1D->2D line scatter), the
``directions`` and ``shifts_2d``.

- single image:  ``image_rfft (h, w)`` -> ``lines (bp, w_out)``
- multi-image:   ``image_rfft (bv, h, w)`` -> ``lines (bp, bv, w_out)``
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._backend._common import magnification_params
from ._conventions import ewald_coefficient
from .backend import use_mojo

if TYPE_CHECKING:
    import torch


def _slices_3d_op(*tensors):
    """The 3D slice extraction of the backend in effect (same call signature)."""
    if use_mojo(*tensors):
        from ._backend._slice_3d import ExtractSlices3D

        return ExtractSlices3D.apply
    from .reference._slice import extract_slices_3d

    return extract_slices_3d


def _lines_3d_op(*tensors):
    """The 3D line extraction of the backend in effect (same call signature)."""
    if use_mojo(*tensors):
        from ._backend._line_3d import ExtractLines3D

        return ExtractLines3D.apply
    from .reference._line import extract_lines_3d

    return extract_lines_3d


def _lines_2d_op(*tensors):
    """The 2D line extraction of the backend in effect (same call signature)."""
    if use_mojo(*tensors):
        from ._backend._line_2d import ExtractLines2D

        return ExtractLines2D.apply
    from .reference._line import extract_lines_2d

    return extract_lines_2d


def _extract_slices_3d(
    volume_rfft,
    rotation_matrices,
    shifts_3d,
    shifts_2d,
    output_shape,
    fftfreq_max,
    interpolation,
    transform_matrix,
    apply_ewald_curvature,
    ewald_voltage_kv,
    ewald_flip_sign,
    ewald_px_size,
):
    """Run the operation of the backend in effect in its ``(bv, bp, ...)`` layout."""
    extract = _slices_3d_op(
        volume_rfft, rotation_matrices, shifts_3d, shifts_2d, transform_matrix
    )
    return extract(
        volume_rfft,
        rotation_matrices,
        shifts_2d,
        shifts_3d,
        output_shape,
        fftfreq_max,
        interpolation,
        ewald_coefficient(
            volume_rfft.shape[-2],
            apply_ewald_curvature,
            ewald_voltage_kv,
            ewald_flip_sign,
            ewald_px_size,
        ),
        magnification_params(transform_matrix, differentiable=True),
    )


def extract_central_slices_rfft_3d(
    volume_rfft: torch.Tensor,
    rotation_matrices: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    shifts_2d: torch.Tensor | None = None,
    output_shape: tuple[int, int] | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> torch.Tensor:
    """Extract 2D central slices from one 3D rfft volume.

    The Fourier-slice theorem's forward direction. Differentiable w.r.t. the
    volume, ``rotation_matrices``, both shifts and ``transform_matrix``.

    Parameters
    ----------
    volume_rfft : torch.Tensor
        Complex rfft volume ``(d, h, w)`` with DC at the origin (no fftshift),
        ``w = h // 2 + 1``, cubic, of any side. Its device selects the CPU/GPU
        backend.
    rotation_matrices : torch.Tensor
        Real ``(3, 3)`` or ``(bp, 3, 3)`` zyx rotation matrices. Each rotates the
        slice's frequency coordinates from the image frame into the volume frame (a
        passive rotation): the slice extracted with ``R`` is that of the volume rotated
        by ``R.T``. `project_3d_to_2d` takes the active rotation ``R`` for the same
        image.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` zyx shifts in the volume frame, applied before the
        rotation.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` yx shifts in the image plane, applied after the
        rotation.
    output_shape : tuple[int, int] | None
        Real-space ``(h_out, h_out)`` shape of the slices, square, of any side;
        defaults to ``(h, h)``. The volume and the slices share a pixel size,
        so slice frequency index ``k`` samples the volume at ``k * h / h_out``:
        a volume padded to twice the output's side is oversampled twofold.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to sample; output
        pixels beyond it are zero. Defaults to ``0.5``; ``None`` keeps every
        frequency, the slice corners included.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).
    transform_matrix : torch.Tensor | None
        Optional ``(2, 2)`` anisotropic magnification ``A`` in real space (yx):
        the slice is the DFT of the image whose value at ``r`` is the
        unmagnified projection's at ``A r``. Each pixel at frequency ``k``
        samples ``(A^-1)^T k``, and its value carries the ``1 / |det A|`` of
        that change of variables. Differentiable.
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
    slices : torch.Tensor
        Complex ``(bp, h_out, h_out // 2 + 1)`` central slices (rfft, DC at
        the origin), on the input device.

    Notes
    -----
    Implementation:

    - torch: ``reference/_slice.py::extract_slices_3d``
    - Mojo: ``_backend/_mojo/_slice_3d.mojo::_extract_slice_3d_pixel``
    """
    if volume_rfft.dim() != 3:
        raise ValueError(
            "volume_rfft must be (d, h, w) for a single volume; use "
            "extract_central_slices_rfft_3d_multichannel for (bv, d, h, w)"
        )
    out = _extract_slices_3d(
        volume_rfft,
        rotation_matrices,
        shifts_3d,
        shifts_2d,
        output_shape,
        fftfreq_max,
        interpolation,
        transform_matrix,
        apply_ewald_curvature,
        ewald_voltage_kv,
        ewald_flip_sign,
        ewald_px_size,
    )
    return out.squeeze(0)  # (1, bp, h, w) -> (bp, h, w)


def extract_central_slices_rfft_3d_multichannel(
    volume_rfft: torch.Tensor,
    rotation_matrices: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    shifts_2d: torch.Tensor | None = None,
    output_shape: tuple[int, int] | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> torch.Tensor:
    """Extract 2D central slices from a batch of 3D rfft volumes.

    As `extract_central_slices_rfft_3d`, for ``bv`` volumes at once, with
    poses shared across the volumes or given per volume.

    Parameters
    ----------
    volume_rfft : torch.Tensor
        Complex rfft volumes ``(bv, d, h, w)``, DC at the origin.
    rotation_matrices : torch.Tensor
        Real ``(bp, 3, 3)`` (shared) or ``(bv, bp, 3, 3)`` (per volume) zyx rotation
        matrices. Each rotates the slice's frequency coordinates from the image frame
        into the volume frame (a passive rotation): the slice extracted with ``R`` is
        that of the volume rotated by ``R.T``. `project_3d_to_2d` takes the active
        rotation ``R`` for the same image.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` or ``(bv, bp, 3)`` zyx shifts in the volume frame, applied
        before the rotation.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` or ``(bv, bp, 2)`` yx shifts in the image plane, applied
        after the rotation.
    output_shape : tuple[int, int] | None
        Real-space ``(h_out, h_out)`` shape of the slices, square, of any side;
        defaults to ``(h, h)``. The volume and the slices share a pixel size,
        so slice frequency index ``k`` samples the volume at ``k * h / h_out``:
        a volume padded to twice the output's side is oversampled twofold.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to sample; output
        pixels beyond it are zero. Defaults to ``0.5``; ``None`` keeps every
        frequency, the slice corners included.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).
    transform_matrix : torch.Tensor | None
        Optional ``(2, 2)`` anisotropic magnification ``A`` in real space (yx):
        the slice is the DFT of the image whose value at ``r`` is the
        unmagnified projection's at ``A r``. Each pixel at frequency ``k``
        samples ``(A^-1)^T k``, and its value carries the ``1 / |det A|`` of
        that change of variables. Differentiable.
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
    slices : torch.Tensor
        Complex ``(bp, bv, h_out, h_out // 2 + 1)`` central slices
        (pose-major), on the input device.

    Notes
    -----
    Implementation:

    - torch: ``reference/_slice.py::extract_slices_3d``
    - Mojo: ``_backend/_mojo/_slice_3d.mojo::_extract_slice_3d_pixel``
    """
    if volume_rfft.dim() != 4:
        raise ValueError("volume_rfft must be (bv, d, h, w) for multi-channel")
    out = _extract_slices_3d(
        volume_rfft,
        rotation_matrices,
        shifts_3d,
        shifts_2d,
        output_shape,
        fftfreq_max,
        interpolation,
        transform_matrix,
        apply_ewald_curvature,
        ewald_voltage_kv,
        ewald_flip_sign,
        ewald_px_size,
    )
    return out.transpose(0, 1).contiguous()  # (bv, bp, ...) -> (bp, bv, ...)


def _extract_lines_3d(
    volume_rfft,
    directions,
    shifts_3d,
    output_length,
    fftfreq_max,
    interpolation,
):
    """Run the operation of the backend in effect in its ``(bv, bp, w)`` layout."""
    extract = _lines_3d_op(volume_rfft, directions, shifts_3d)
    return extract(
        volume_rfft,
        directions,
        shifts_3d,
        output_length,
        fftfreq_max,
        interpolation,
    )


def extract_central_lines_rfft_3d(
    volume_rfft: torch.Tensor,
    directions: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    output_length: int | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Extract 1D central lines from one 3D rfft volume.

    A central line is the central slice collapsed to its DC row: a line
    through the origin of the 3D transform. It needs only a direction, not a
    rotation. Differentiable w.r.t. the volume, ``directions`` and
    ``shifts_3d``.

    Parameters
    ----------
    volume_rfft : torch.Tensor
        Complex rfft volume ``(d, h, w)``, DC at the origin, cubic. Its device
        selects the CPU/GPU backend.
    directions : torch.Tensor
        Real ``(3,)`` or ``(bp, 3)`` zyx unit vectors ``u``; each line is sampled along
        ``k = s * u``. A direction poses a line in real and Fourier space
        alike. A non-unit ``u`` rescales the line's frequency sampling.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` zyx shifts in the volume frame, applied as the
        ``s * (u . t)`` phase ramp of each line.
    output_length : int | None
        Real-space length ``L`` of the lines, even or odd; each line is the
        rfft half-line of length ``L // 2 + 1``. Defaults to the volume side
        ``h``. Line frequency index ``k`` samples the volume at ``k * h / L``
        along the direction.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to sample; samples
        beyond it are zero. Defaults to ``0.5``.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).

    Returns
    -------
    lines : torch.Tensor
        Complex ``(bp, L // 2 + 1)`` rfft half-lines, DC at the origin, on the
        input device.

    Notes
    -----
    Implementation:

    - torch: ``reference/_line.py::extract_lines_3d``
    - Mojo: ``_backend/_mojo/_line_3d.mojo::_extract_line_3d_pixel``
    """
    if volume_rfft.dim() != 3:
        raise ValueError(
            "volume_rfft must be (d, h, w) for a single volume; use "
            "extract_central_lines_rfft_3d_multichannel for (bv, d, h, w)"
        )
    out = _extract_lines_3d(
        volume_rfft,
        directions,
        shifts_3d,
        output_length,
        fftfreq_max,
        interpolation,
    )
    return out.squeeze(0)  # (1, bp, w) -> (bp, w)


def extract_central_lines_rfft_3d_multichannel(
    volume_rfft: torch.Tensor,
    directions: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    output_length: int | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Extract 1D central lines from a batch of 3D rfft volumes.

    As `extract_central_lines_rfft_3d`, for ``bv`` volumes at once.

    Parameters
    ----------
    volume_rfft : torch.Tensor
        Complex rfft volumes ``(bv, d, h, w)``, DC at the origin.
    directions : torch.Tensor
        Real ``(bp, 3)`` (shared) or ``(bv, bp, 3)`` (per volume) zyx unit vectors
        ``u``; each line is sampled along ``k = s * u``. A direction poses a line in
        real and Fourier space alike. A non-unit ``u`` rescales the line's frequency
        sampling.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` or ``(bv, bp, 3)`` zyx shifts in the volume frame.
    output_length : int | None
        Real-space length ``L`` of the lines, even or odd; each line is the
        rfft half-line of length ``L // 2 + 1``. Defaults to the volume side
        ``h``. Line frequency index ``k`` samples the volume at ``k * h / L``
        along the direction.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to sample; samples
        beyond it are zero. Defaults to ``0.5``.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).

    Returns
    -------
    lines : torch.Tensor
        Complex ``(bp, bv, L // 2 + 1)`` half-lines (pose-major), on the input
        device.

    Notes
    -----
    Implementation:

    - torch: ``reference/_line.py::extract_lines_3d``
    - Mojo: ``_backend/_mojo/_line_3d.mojo::_extract_line_3d_pixel``
    """
    if volume_rfft.dim() != 4:
        raise ValueError("volume_rfft must be (bv, d, h, w) for multi-channel")
    out = _extract_lines_3d(
        volume_rfft,
        directions,
        shifts_3d,
        output_length,
        fftfreq_max,
        interpolation,
    )
    return out.transpose(0, 1).contiguous()  # (bv, bp, w) -> (bp, bv, w)


def _extract_lines_2d(
    image_rfft,
    directions,
    shifts_2d,
    output_length,
    fftfreq_max,
    interpolation,
):
    """Run the operation of the backend in effect in its ``(bv, bp, w)`` layout."""
    extract = _lines_2d_op(image_rfft, directions, shifts_2d)
    return extract(
        image_rfft,
        directions,
        shifts_2d,
        output_length,
        fftfreq_max,
        interpolation,
    )


def extract_central_lines_rfft_2d(
    image_rfft: torch.Tensor,
    directions: torch.Tensor,
    *,
    shifts_2d: torch.Tensor | None = None,
    output_length: int | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Extract 1D central lines from one 2D rfft image.

    ``line[s] = F(s * u)``: by the projection-slice theorem, the 1D DFT of the
    image's projection onto the ``u`` axis (a row of its Radon transform).
    Differentiable w.r.t. the image, ``directions`` and ``shifts_2d``.

    Parameters
    ----------
    image_rfft : torch.Tensor
        Complex rfft image ``(h, w)``, DC at the origin, ``w = h // 2 + 1``.
        Its device selects the CPU/GPU backend.
    directions : torch.Tensor
        Real ``(2,)`` or ``(bp, 2)`` yx unit vectors ``u``; each line is sampled along
        ``k = s * u``. A direction poses a line in real and Fourier space
        alike.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` yx translations of the image (a phase ramp).
    output_length : int | None
        Real-space length ``L`` of the lines, even or odd; each line is the
        rfft half-line of length ``L // 2 + 1``. Defaults to the image side
        ``h``. Line frequency index ``k`` samples the image at ``k * h / L``
        along the direction.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to sample; samples
        beyond it are zero. Defaults to ``0.5``.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).

    Returns
    -------
    lines : torch.Tensor
        Complex ``(bp, L // 2 + 1)`` half-lines, on the input device.

    Notes
    -----
    Implementation:

    - torch: ``reference/_line.py::extract_lines_2d``
    - Mojo: ``_backend/_mojo/_line_2d.mojo::_extract_line_2d_pixel``
    """
    if image_rfft.dim() != 2:
        raise ValueError(
            "image_rfft must be (h, w); use extract_central_lines_rfft_2d_multichannel"
        )
    out = _extract_lines_2d(
        image_rfft,
        directions,
        shifts_2d,
        output_length,
        fftfreq_max,
        interpolation,
    )
    return out.squeeze(0)  # (1, bp, w) -> (bp, w)


def extract_central_lines_rfft_2d_multichannel(
    image_rfft: torch.Tensor,
    directions: torch.Tensor,
    *,
    shifts_2d: torch.Tensor | None = None,
    output_length: int | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Extract 1D central lines from a batch of 2D rfft images.

    As `extract_central_lines_rfft_2d`, for ``bv`` images at once.

    Parameters
    ----------
    image_rfft : torch.Tensor
        Complex rfft images ``(bv, h, w)``, DC at the origin.
    directions : torch.Tensor
        Real ``(bp, 2)`` (shared) or ``(bv, bp, 2)`` (per image) yx unit vectors ``u``;
        each line is sampled along ``k = s * u``. A direction poses a line in real and
        Fourier space alike.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` or ``(bv, bp, 2)`` yx translations of the images.
    output_length : int | None
        Real-space length ``L`` of the lines, even or odd; each line is the
        rfft half-line of length ``L // 2 + 1``. Defaults to the image side
        ``h``. Line frequency index ``k`` samples the image at ``k * h / L``
        along the direction.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to sample; samples
        beyond it are zero. Defaults to ``0.5``.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).

    Returns
    -------
    lines : torch.Tensor
        Complex ``(bp, bv, L // 2 + 1)`` half-lines (pose-major), on the input
        device.

    Notes
    -----
    Implementation:

    - torch: ``reference/_line.py::extract_lines_2d``
    - Mojo: ``_backend/_mojo/_line_2d.mojo::_extract_line_2d_pixel``
    """
    if image_rfft.dim() != 3:
        raise ValueError("image_rfft must be (bv, h, w) for multi-image")
    out = _extract_lines_2d(
        image_rfft,
        directions,
        shifts_2d,
        output_length,
        fftfreq_max,
        interpolation,
    )
    return out.transpose(0, 1).contiguous()  # (bv, bp, w) -> (bp, bv, w)
