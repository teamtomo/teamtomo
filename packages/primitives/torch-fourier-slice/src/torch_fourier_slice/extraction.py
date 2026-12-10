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
  ``(bv, bp, 3, 3)`` for per-volume poses (multi-channel). They act on xyz
  vectors unless ``zyx_matrices=True``. Each matrix rotates the slice's
  frequency coordinates (image frame) into the volume frame, a passive
  rotation: the slice extracted with R is that of the volume rotated by R^T.
  The real-space :func:`.project_3d_to_2d` takes the active rotation R.
- ``shifts_3d``: optional ``(bp, 3)`` shifts in the volume frame (before
  rotation), xyz unless ``zyx_shifts=True``; ``shifts_2d``: optional
  ``(bp, 2)`` shifts in the projection plane (after rotation), xy unless
  ``yx_shifts=True``. The multi-channel form also takes ``(bv, bp, 3)`` /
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
from ._conventions import ewald_coefficient, to_zyx_matrices, to_zyx_vectors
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
    zyx_matrices,
    zyx_shifts,
    yx_shifts,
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
        to_zyx_matrices(rotation_matrices, zyx_matrices),
        to_zyx_vectors(shifts_2d, yx_shifts),
        to_zyx_vectors(shifts_3d, zyx_shifts),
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
    zyx_matrices: bool = False,
    zyx_shifts: bool = False,
    yx_shifts: bool = False,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> torch.Tensor:
    """Extract 2D central slices from one 3D rfft volume.

    ``volume_rfft`` is a complex rfft volume ``(d, h, w)`` with DC at the origin
    (``w = h//2+1``, cubic, any side); its device selects the CPU/GPU backend. See the
    module docstring for the shared pose / sampling parameters.

    Returns complex ``(bp, h, w)`` central slices (rfft, DC at origin) on the
    input device.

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
        zyx_matrices,
        zyx_shifts,
        yx_shifts,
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
    zyx_matrices: bool = False,
    zyx_shifts: bool = False,
    yx_shifts: bool = False,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> torch.Tensor:
    """Extract 2D central slices from a batch of 3D rfft volumes.

    ``volume_rfft`` is ``(bv, d, h, w)`` (complex rfft, DC at origin). Poses are
    shared across volumes (``rotation_matrices (bp, 3, 3)``) or per-volume
    (``(bv, bp, 3, 3)``). See the module docstring for the shared parameters.

    Returns complex ``(bp, bv, h, w)`` central slices (pose-major) on the input
    device.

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
        zyx_matrices,
        zyx_shifts,
        yx_shifts,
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
    zyx_directions,
    zyx_shifts,
    interpolation,
):
    """Run the operation of the backend in effect in its ``(bv, bp, w)`` layout."""
    extract = _lines_3d_op(volume_rfft, directions, shifts_3d)
    return extract(
        volume_rfft,
        to_zyx_vectors(directions, zyx_directions),
        to_zyx_vectors(shifts_3d, zyx_shifts),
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
    zyx_directions: bool = False,
    zyx_shifts: bool = False,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Extract 1D central lines from one 3D rfft volume.

    Parameters
    ----------
    volume_rfft : torch.Tensor
        Complex rfft volume ``(d, h, w)`` (DC at origin, cubic). Its device
        selects the CPU/GPU backend.
    directions : torch.Tensor
        Real ``(3,)`` / ``(bp, 3)`` **unit** direction vectors on the sphere;
        the line is sampled along ``k = s * u``. ``bp`` is the number of
        lines. A non-unit ``u`` rescales the line's frequency sampling.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` shifts in the volume frame; applied as the
        ``s * (u . t)`` phase ramp of each line.
    output_length : int | None
        Box length ``L`` of the line, even or odd; the line is the rfft half-line of
        length ``L//2+1``. Defaults to the volume side ``h``. Line frequency
        index ``k`` samples the volume at ``k * h / L`` along the direction.
    fftfreq_max, interpolation
        As for the slice extraction (cutoff defaults to ``0.5``;
        interpolation ``"linear"`` / ``"cubic"``).
    zyx_directions, zyx_shifts : bool
        If True, ``directions`` / ``shifts_3d`` are in zyx order. If False
        (default) they are xyz.

    Returns complex ``(bp, w)`` lines (rfft half-line, DC at origin) on the input
    device, where ``w = output_length//2 + 1``.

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
        zyx_directions,
        zyx_shifts,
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
    zyx_directions: bool = False,
    zyx_shifts: bool = False,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Extract 1D central lines from a batch of 3D rfft volumes.

    ``volume_rfft`` is ``(bv, d, h, w)``. Directions are shared across volumes
    (``(bp, 3)``) or per-volume (``(bv, bp, 3)``).

    Returns complex ``(bp, bv, w)`` lines (pose-major) on the input device.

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
        zyx_directions,
        zyx_shifts,
        interpolation,
    )
    return out.transpose(0, 1).contiguous()  # (bv, bp, w) -> (bp, bv, w)


def _extract_lines_2d(
    image_rfft,
    directions,
    shifts_2d,
    output_length,
    fftfreq_max,
    yx_directions,
    yx_shifts,
    interpolation,
):
    """Run the operation of the backend in effect in its ``(bv, bp, w)`` layout."""
    extract = _lines_2d_op(image_rfft, directions, shifts_2d)
    return extract(
        image_rfft,
        to_zyx_vectors(directions, yx_directions),
        to_zyx_vectors(shifts_2d, yx_shifts),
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
    yx_directions: bool = False,
    yx_shifts: bool = False,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Extract 1D central lines from one 2D rfft image.

    ``image_rfft`` is complex ``(h, w)`` (DC at origin, ``w = h//2+1``).
    ``directions`` are ``(2,)`` / ``(bp, 2)`` unit vectors; ``shifts_2d`` are
    optional ``(bp, 2)`` image translations (phase ramp). Both are xy unless
    ``yx_directions`` / ``yx_shifts`` is True. ``output_length`` is the line
    length ``L`` (the image side ``h`` by default); line frequency index ``k``
    samples the image at ``k * h / L`` along the direction. Returns complex
    ``(bp, L // 2 + 1)`` half-lines on the input device.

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
        yx_directions,
        yx_shifts,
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
    yx_directions: bool = False,
    yx_shifts: bool = False,
    interpolation: str = "linear",
) -> torch.Tensor:
    """Extract 1D central lines from a batch of 2D rfft images.

    ``image_rfft`` is ``(bv, h, w)``; directions shared ``(bp, 2)`` or per-image
    ``(bv, bp, 2)``. Returns complex ``(bp, bv, w_out)`` (pose-major).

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
        yx_directions,
        yx_shifts,
        interpolation,
    )
    return out.transpose(0, 1).contiguous()  # (bv, bp, w) -> (bp, bv, w)
