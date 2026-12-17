"""Central-slice / central-line insertion (rfft layer).

Central slices: 2D slices -> 3D volume
--------------------------------------

The rfft-level adjoint operator: scatter 2D central slices into a 3D rfft volume
(Hermitian, DC at origin), optionally accumulating per-pixel weights for a
Wiener-style normalization. Differentiable w.r.t. the slices, weights,
rotation_matrices, and 2D / 3D shifts.

Two rank forms share one Mojo kernel; the Python layer only squeezes / transposes:

- single volume: ``image_rfft (bp, h, w)`` -> ``volume (d, h, w)``
- multi-channel:  ``image_rfft (bp, bv, h, w)`` -> ``volumes (bv, d, h, w)``
  (poses shared across volumes, or per-volume via
  ``rotation_matrices (bv, bp, 3, 3)``).

``rotation_matrices``/``shifts_3d``/``shifts_2d``, ``transform_matrix`` and the
Ewald arguments follow the slice extraction in `extraction`; the insertion
applies the *conjugate* shift phase ramps and the same magnification and
``1 / |det A|`` scale (the forward adjoint). On the weights the scale is the area
each magnified sample covers, so the weight volume stays the unmagnified sampling
density. On the data it cancels in a reconstruction (data / weights), which keeps
the input slices' own ``1 / |det A|``: multiply it by ``|det A|`` to recover the
unmagnified volume, as `backproject.backproject_2d_to_3d` does. Unlike the
extraction, the insertion gets no gradient w.r.t. ``transform_matrix``: one that
requires grad raises.

``volume_shape`` is the real-space ``(d, d, d)`` shape of the volume (cubic,
any side). The volume and the slices share a pixel size, so slice frequency
index ``k`` lands at ``k * d / h`` in the volume: a volume twice the slices'
side oversamples them twofold.

``weights`` is an optional real per-pixel tensor matching ``image_rfft``,
accumulated into a weight volume that is always returned alongside the data
volume. It defaults to ones, which makes the weight volume the sampling density.

Central lines: 1D lines -> 3D volume
------------------------------------

The rfft-level adjoint of `extract_central_lines_rfft_3d`: scatter 1D
central lines into a 3D rfft volume (Hermitian, DC at origin), accumulating
per-sample weights (ones by default) into a weight volume for density
compensation.

Differentiable w.r.t. the input ``lines`` (adjoint line extraction),
``weights`` (weight-splat adjoint), ``directions`` (a per-line 3-vector
gradient) and ``shifts_3d``.

Two rank forms share one Mojo kernel; the Python layer only squeezes / transposes:

- single volume: ``lines (bp, w)`` -> ``volume (d, h, w)``
- multi-channel:  ``lines (bp, bv, w)`` -> ``volumes (bv, d, h, w)``
  (directions shared across volumes, or per-volume via ``(bv, bp, 3)``).

``directions`` are unit vectors (as in the extractor); the insertion applies
the *conjugate* 3D-shift phase ramp (the forward adjoint). ``volume_shape`` is
the real-space ``(d, d, d)`` shape of the volume (cubic, any side): for lines
of length ``L``, line frequency index ``k`` lands at ``k * d / L`` along the
direction. ``weights`` is an optional real per-sample tensor matching ``lines``.

``line_length`` is the lines' real-space length ``L``. A line of length ``2m``
and one of ``2m + 1`` have the same rfft width ``w``, so as for
``torch.fft.irfft`` it defaults to the even ``2 * (w - 1)``; give it for odd
lengths.

Central lines: 1D lines -> 2D image
-----------------------------------

The adjoint of `extract_central_lines_rfft_2d`: scatter 1D central lines into
a 2D rfft image (Hermitian, DC at origin), accumulating per-sample weights (ones
by default) into a weight image for density compensation. Reconstructs an image
from its sinogram lines (2D direct Fourier inversion). Differentiable w.r.t. the
input ``lines``, ``weights``, ``directions`` and ``shifts_2d``.

``image_shape`` is the real-space ``(h, h)`` shape of the image (square, any
side): for lines of length ``L``, line frequency index ``k`` lands at
``k * h / L`` along the direction.

- single image:  ``lines (bp, w)`` -> ``image (h, w_rfft)``
- multi-image:   ``lines (bp, bv, w)`` -> ``images (bv, h, w_rfft)``

``line_length`` is the lines' real-space length ``L``: the even ``2 * (w - 1)``
by default, as for the 3D lines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._backend._common import magnification_params
from ._backend._validation import validate_volume_shape
from ._conventions import ewald_coefficient
from .backend import use_mojo

if TYPE_CHECKING:
    import torch


def _slices_3d_op(*tensors):
    """The 3D slice insertion of the backend in effect (same call signature)."""
    if use_mojo(*tensors):
        from ._backend._slice_3d import InsertSlices3D

        return InsertSlices3D.apply
    from .reference._slice import insert_slices_3d

    return insert_slices_3d


def _lines_3d_op(*tensors):
    """The 3D line insertion of the backend in effect (same call signature)."""
    if use_mojo(*tensors):
        from ._backend._line_3d import InsertLines3D

        return InsertLines3D.apply
    from .reference._line import insert_lines_3d

    return insert_lines_3d


def _lines_2d_op(*tensors):
    """The 2D line insertion of the backend in effect (same call signature)."""
    if use_mojo(*tensors):
        from ._backend._line_2d import InsertLines2D

        return InsertLines2D.apply
    from .reference._line import insert_lines_2d

    return insert_lines_2d


def _insert_slices_3d(
    image_rfft,
    weights,
    rotation_matrices,
    shifts_3d,
    shifts_2d,
    volume_shape,
    fftfreq_max,
    interpolation,
    transform_matrix,
    apply_ewald_curvature,
    ewald_voltage_kv,
    ewald_flip_sign,
    ewald_px_size,
):
    """Run the operation of the backend in effect in its ``(bv, bp, ...)`` layout."""
    volume_sidelength = validate_volume_shape(volume_shape)[0]
    insert = _slices_3d_op(
        image_rfft, weights, rotation_matrices, shifts_3d, shifts_2d, transform_matrix
    )
    return insert(
        image_rfft,
        weights,
        rotation_matrices,
        shifts_2d,
        shifts_3d,
        volume_shape,
        fftfreq_max,
        interpolation,
        ewald_coefficient(
            volume_sidelength,
            apply_ewald_curvature,
            ewald_voltage_kv,
            ewald_flip_sign,
            ewald_px_size,
        ),
        magnification_params(transform_matrix, differentiable=False),
    )


def insert_central_slices_rfft_3d(
    image_rfft: torch.Tensor,
    volume_shape: tuple[int, int, int],
    rotation_matrices: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    shifts_2d: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert 2D central slices into one 3D rfft volume.

    The adjoint of `extract_central_slices_rfft_3d`: scatters the slices into
    a Hermitian rfft volume and accumulates their weights alongside, for a
    reconstruction as data / weights. Differentiable w.r.t. the slices,
    ``weights``, ``rotation_matrices`` and both shifts.

    Parameters
    ----------
    image_rfft : torch.Tensor
        Complex ``(bp, h, w)`` rfft slices, DC at the origin. Their device
        selects the CPU/GPU backend.
    volume_shape : tuple[int, int, int]
        Real-space ``(d, d, d)`` shape of the volume, cubic, of any side. The
        volume and the slices share a pixel size, so slice frequency
        index ``k`` lands at ``k * d / h`` in the volume.
    rotation_matrices : torch.Tensor
        Real ``(3, 3)`` or ``(bp, 3, 3)`` zyx rotation matrices, as for
        `extract_central_slices_rfft_3d` (passive): the transpose of the
        matrices `backproject_2d_to_3d` takes for the same image.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` zyx shifts in the volume frame; the conjugate phase
        ramp is applied (the adjoint of the forward shift).
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` yx shifts in the image plane; likewise conjugated.
    weights : torch.Tensor | None
        Optional real per-pixel weights matching ``image_rfft`` (e.g. CTF^2),
        accumulated into the weight volume. Defaults to ones, which makes the
        weight volume the sampling density.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to insert; input
        samples beyond it are ignored. Defaults to ``0.5``; ``None`` keeps
        every frequency.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).
    transform_matrix : torch.Tensor | None
        Optional ``(2, 2)`` anisotropic magnification ``A`` in real space (yx),
        applied as in `extract_central_slices_rfft_3d`, with the same
        ``1 / |det A|`` scale (the adjoint). On the weights the scale is the
        area each magnified sample covers, so the weight volume stays the
        unmagnified sampling density; on the data it cancels in data / weights,
        which keeps the slices' own ``1 / |det A|``. Not differentiable: one
        that requires grad raises.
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
        Complex accumulated data ``(d, d, d // 2 + 1)``, on the input device.
    weight_volume : torch.Tensor
        Real accumulated weights, the same shape.

    Notes
    -----
    Implementation:

    - torch: ``reference/_slice.py::insert_slices_3d``
    - Mojo: ``_backend/_mojo/_slice_3d.mojo::_insert_slice_3d_pixel``
    """
    if image_rfft.dim() != 3:
        raise ValueError(
            "image_rfft must be (bp, h, w) for a single volume; use "
            "insert_central_slices_rfft_3d_multichannel for (bp, bv, h, w)"
        )
    data, weight_vol = _insert_slices_3d(
        image_rfft,
        weights,
        rotation_matrices,
        shifts_3d,
        shifts_2d,
        volume_shape,
        fftfreq_max,
        interpolation,
        transform_matrix,
        apply_ewald_curvature,
        ewald_voltage_kv,
        ewald_flip_sign,
        ewald_px_size,
    )
    return data.squeeze(0), weight_vol.squeeze(0)


def insert_central_slices_rfft_3d_multichannel(
    image_rfft: torch.Tensor,
    volume_shape: tuple[int, int, int],
    rotation_matrices: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    shifts_2d: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    transform_matrix: torch.Tensor | None = None,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,
    ewald_flip_sign: bool = False,
    ewald_px_size: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert 2D central slices into a batch of 3D rfft volumes.

    As `insert_central_slices_rfft_3d`, for ``bv`` volumes at once, with poses
    shared across the volumes or given per volume.

    Parameters
    ----------
    image_rfft : torch.Tensor
        Complex ``(bp, bv, h, w)`` rfft slices (pose-major), DC at the origin.
    volume_shape : tuple[int, int, int]
        Real-space ``(d, d, d)`` shape of the volume, cubic, of any side. The
        volume and the slices share a pixel size, so slice frequency
        index ``k`` lands at ``k * d / h`` in the volume.
    rotation_matrices : torch.Tensor
        Real ``(bp, 3, 3)`` (shared) or ``(bv, bp, 3, 3)`` (per volume) zyx rotation
        matrices, as for `extract_central_slices_rfft_3d` (passive): the transpose of
        the matrices `backproject_2d_to_3d` takes for the same image.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` or ``(bv, bp, 3)`` zyx shifts in the volume frame; the
        conjugate phase ramp is applied (the adjoint of the forward shift).
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` or ``(bv, bp, 2)`` yx shifts in the image plane; likewise
        conjugated.
    weights : torch.Tensor | None
        Optional real per-pixel weights matching ``image_rfft`` (e.g. CTF^2),
        accumulated into the weight volume. Defaults to ones, which makes the
        weight volume the sampling density.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to insert; input
        samples beyond it are ignored. Defaults to ``0.5``; ``None`` keeps
        every frequency.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).
    transform_matrix : torch.Tensor | None
        Optional ``(2, 2)`` anisotropic magnification ``A`` in real space (yx),
        applied as in `extract_central_slices_rfft_3d`, with the same
        ``1 / |det A|`` scale (the adjoint). On the weights the scale is the
        area each magnified sample covers, so the weight volume stays the
        unmagnified sampling density; on the data it cancels in data / weights,
        which keeps the slices' own ``1 / |det A|``. Not differentiable: one
        that requires grad raises.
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
        Complex accumulated data ``(bv, d, d, d // 2 + 1)``, on the input
        device.
    weight_volumes : torch.Tensor
        Real accumulated weights, the same shape.

    Notes
    -----
    Implementation:

    - torch: ``reference/_slice.py::insert_slices_3d``
    - Mojo: ``_backend/_mojo/_slice_3d.mojo::_insert_slice_3d_pixel``
    """
    if image_rfft.dim() != 4:
        raise ValueError("image_rfft must be (bp, bv, h, w) for multi-channel")
    if weights is not None and weights.dim() != image_rfft.dim():
        raise ValueError(
            "weights must have the shape of image_rfft, "
            f"{tuple(image_rfft.shape)}; got {tuple(weights.shape)}"
        )
    imgs = image_rfft.transpose(0, 1).contiguous()  # (bp, bv, ...) -> (bv, bp, ...)
    w = weights.transpose(0, 1).contiguous() if weights is not None else None
    data, weight_vol = _insert_slices_3d(
        imgs,
        w,
        rotation_matrices,
        shifts_3d,
        shifts_2d,
        volume_shape,
        fftfreq_max,
        interpolation,
        transform_matrix,
        apply_ewald_curvature,
        ewald_voltage_kv,
        ewald_flip_sign,
        ewald_px_size,
    )
    return data, weight_vol


def _insert_lines_3d(
    lines,
    weights,
    directions,
    shifts_3d,
    volume_shape,
    fftfreq_max,
    interpolation,
    line_length,
):
    """Run the operation of the backend in effect in its ``(bv, bp, w)`` layout."""
    insert = _lines_3d_op(lines, weights, directions, shifts_3d)
    return insert(
        lines,
        weights,
        directions,
        shifts_3d,
        volume_shape,
        fftfreq_max,
        interpolation,
        line_length,
    )


def insert_central_lines_rfft_3d(
    lines: torch.Tensor,
    volume_shape: tuple[int, int, int],
    directions: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    fftfreq_max: float | None = 0.5,
    line_length: int | None = None,
    interpolation: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert 1D central lines into one 3D rfft volume.

    The adjoint of `extract_central_lines_rfft_3d`: scatters the lines into a
    Hermitian rfft volume and accumulates their weights alongside, for density
    compensation. Differentiable w.r.t. ``lines``, ``weights``, ``directions``
    and ``shifts_3d``.

    Parameters
    ----------
    lines : torch.Tensor
        Complex ``(bp, w)`` rfft half-lines, DC at the origin. Their device
        selects the CPU/GPU backend.
    volume_shape : tuple[int, int, int]
        Real-space ``(d, d, d)`` shape of the volume, cubic, of any side. The
        volume and the lines share a pixel size, so line frequency
        index ``k`` lands at ``k * d / L`` in the volume.
    directions : torch.Tensor
        Real ``(3,)`` or ``(bp, 3)`` zyx unit vectors ``u``; each line is sampled along
        ``k = s * u``. A direction poses a line in real and Fourier space
        alike. A non-unit ``u`` rescales the line's frequency sampling.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` zyx shifts in the volume frame; the conjugate phase
        ramp is applied (the adjoint of the forward shift).
    weights : torch.Tensor | None
        Optional real per-sample weights matching ``lines``, accumulated into
        the weight volume. Defaults to ones, which makes it the sampling
        density.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to insert; input
        samples beyond it are ignored. Defaults to ``0.5``; ``None`` keeps
        every frequency.
    line_length : int | None
        Real-space length ``L`` of the lines. Lengths ``2m`` and ``2m + 1``
        give the same rfft width ``w``, so as for ``torch.fft.irfft`` it
        defaults to the even ``2 * (w - 1)``; give it for odd lengths.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).

    Returns
    -------
    volume : torch.Tensor
        Complex accumulated data ``(d, d, d // 2 + 1)``, on the input device.
    weight_volume : torch.Tensor
        Real accumulated weights, the same shape.

    Notes
    -----
    Implementation:

    - torch: ``reference/_line.py::insert_lines_3d``
    - Mojo: ``_backend/_mojo/_line_3d.mojo::_insert_line_3d_pixel``
    """
    if lines.dim() != 2:
        raise ValueError(
            "lines must be (bp, w) for a single volume; use "
            "insert_central_lines_rfft_3d_multichannel for (bp, bv, w)"
        )
    data, weight_vol = _insert_lines_3d(
        lines,
        weights,
        directions,
        shifts_3d,
        volume_shape,
        fftfreq_max,
        interpolation,
        line_length,
    )
    return data.squeeze(0), weight_vol.squeeze(0)


def insert_central_lines_rfft_3d_multichannel(
    lines: torch.Tensor,
    volume_shape: tuple[int, int, int],
    directions: torch.Tensor,
    *,
    shifts_3d: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    fftfreq_max: float | None = 0.5,
    line_length: int | None = None,
    interpolation: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert 1D central lines into a batch of 3D rfft volumes.

    As `insert_central_lines_rfft_3d`, for ``bv`` volumes at once.

    Parameters
    ----------
    lines : torch.Tensor
        Complex ``(bp, bv, w)`` rfft half-lines (pose-major), DC at the origin.
    volume_shape : tuple[int, int, int]
        Real-space ``(d, d, d)`` shape of the volume, cubic, of any side. The
        volume and the lines share a pixel size, so line frequency
        index ``k`` lands at ``k * d / L`` in the volume.
    directions : torch.Tensor
        Real ``(bp, 3)`` (shared) or ``(bv, bp, 3)`` (per volume) zyx unit vectors
        ``u``; each line is sampled along ``k = s * u``. A direction poses a line in
        real and Fourier space alike. A non-unit ``u`` rescales the line's frequency
        sampling.
    shifts_3d : torch.Tensor | None
        Optional ``(bp, 3)`` or ``(bv, bp, 3)`` zyx shifts in the volume frame; the
        conjugate phase ramp is applied (the adjoint of the forward shift).
    weights : torch.Tensor | None
        Optional real per-sample weights matching ``lines``, accumulated into
        the weight volumes. Defaults to ones, which makes it the sampling
        density.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to insert; input
        samples beyond it are ignored. Defaults to ``0.5``; ``None`` keeps
        every frequency.
    line_length : int | None
        Real-space length ``L`` of the lines. Lengths ``2m`` and ``2m + 1``
        give the same rfft width ``w``, so as for ``torch.fft.irfft`` it
        defaults to the even ``2 * (w - 1)``; give it for odd lengths.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).

    Returns
    -------
    volumes : torch.Tensor
        Complex accumulated data ``(bv, d, d, d // 2 + 1)``, on the input
        device.
    weight_volumes : torch.Tensor
        Real accumulated weights, the same shape.

    Notes
    -----
    Implementation:

    - torch: ``reference/_line.py::insert_lines_3d``
    - Mojo: ``_backend/_mojo/_line_3d.mojo::_insert_line_3d_pixel``
    """
    if lines.dim() != 3:
        raise ValueError("lines must be (bp, bv, w) for multi-channel")
    if weights is not None and weights.dim() != lines.dim():
        raise ValueError(
            "weights must have the shape of lines, "
            f"{tuple(lines.shape)}; got {tuple(weights.shape)}"
        )
    lines_bv = lines.transpose(0, 1).contiguous()  # (bp, bv, w) -> (bv, bp, w)
    w = weights.transpose(0, 1).contiguous() if weights is not None else None
    data, weight_vol = _insert_lines_3d(
        lines_bv,
        w,
        directions,
        shifts_3d,
        volume_shape,
        fftfreq_max,
        interpolation,
        line_length,
    )
    return data, weight_vol


def _insert_lines_2d(
    lines,
    weights,
    directions,
    shifts_2d,
    image_shape,
    fftfreq_max,
    interpolation,
    line_length,
):
    """Run the operation of the backend in effect in its ``(bv, bp, w)`` layout."""
    insert = _lines_2d_op(lines, weights, directions, shifts_2d)
    return insert(
        lines,
        weights,
        directions,
        shifts_2d,
        image_shape,
        fftfreq_max,
        interpolation,
        line_length,
    )


def insert_central_lines_rfft_2d(
    lines: torch.Tensor,
    image_shape: tuple[int, int],
    directions: torch.Tensor,
    *,
    shifts_2d: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    fftfreq_max: float | None = 0.5,
    line_length: int | None = None,
    interpolation: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert 1D central lines into one 2D rfft image.

    The adjoint of `extract_central_lines_rfft_2d`: reconstructs an image from
    its sinogram lines (2D direct Fourier inversion), accumulating the weights
    alongside for density compensation. Differentiable w.r.t. ``lines``,
    ``weights``, ``directions`` and ``shifts_2d``.

    Parameters
    ----------
    lines : torch.Tensor
        Complex ``(bp, w)`` rfft half-lines, DC at the origin. Their device
        selects the CPU/GPU backend.
    image_shape : tuple[int, int]
        Real-space ``(h, h)`` shape of the image, square, of any side: line
        frequency index ``k`` lands at ``k * h / L`` along the direction.
    directions : torch.Tensor
        Real ``(2,)`` or ``(bp, 2)`` yx unit vectors ``u``; each line is sampled along
        ``k = s * u``. A direction poses a line in real and Fourier space
        alike.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` yx shifts in the image plane; likewise conjugated.
    weights : torch.Tensor | None
        Optional real per-sample weights matching ``lines``, accumulated into
        the weight image. Defaults to ones, which makes it the sampling
        density.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to insert; input
        samples beyond it are ignored. Defaults to ``0.5``; ``None`` keeps
        every frequency.
    line_length : int | None
        Real-space length ``L`` of the lines. Lengths ``2m`` and ``2m + 1``
        give the same rfft width ``w``, so as for ``torch.fft.irfft`` it
        defaults to the even ``2 * (w - 1)``; give it for odd lengths.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).

    Returns
    -------
    image : torch.Tensor
        Complex accumulated data ``(h, h // 2 + 1)``, on the input device.
    weight_image : torch.Tensor
        Real accumulated weights, the same shape.

    Notes
    -----
    Implementation:

    - torch: ``reference/_line.py::insert_lines_2d``
    - Mojo: ``_backend/_mojo/_line_2d.mojo::_insert_line_2d_pixel``
    """
    if lines.dim() != 2:
        raise ValueError(
            "lines must be (bp, w); use insert_central_lines_rfft_2d_multichannel"
        )
    data, wimg = _insert_lines_2d(
        lines,
        weights,
        directions,
        shifts_2d,
        image_shape,
        fftfreq_max,
        interpolation,
        line_length,
    )
    return data.squeeze(0), wimg.squeeze(0)


def insert_central_lines_rfft_2d_multichannel(
    lines: torch.Tensor,
    image_shape: tuple[int, int],
    directions: torch.Tensor,
    *,
    shifts_2d: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    fftfreq_max: float | None = 0.5,
    line_length: int | None = None,
    interpolation: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert 1D central lines into a batch of 2D rfft images.

    As `insert_central_lines_rfft_2d`, for ``bv`` images at once.

    Parameters
    ----------
    lines : torch.Tensor
        Complex ``(bp, bv, w)`` rfft half-lines (pose-major), DC at the origin.
    image_shape : tuple[int, int]
        Real-space ``(h, h)`` shape of the images, square, of any side.
    directions : torch.Tensor
        Real ``(bp, 2)`` (shared) or ``(bv, bp, 2)`` (per image) yx unit vectors ``u``;
        each line is sampled along ``k = s * u``. A direction poses a line in real and
        Fourier space alike.
    shifts_2d : torch.Tensor | None
        Optional ``(bp, 2)`` or ``(bv, bp, 2)`` yx shifts in the image plane; likewise
        conjugated.
    weights : torch.Tensor | None
        Optional real per-sample weights matching ``lines``, accumulated into
        the weight images. Defaults to ones, which makes it the sampling
        density.
    fftfreq_max : float | None
        Maximum frequency (cycles/pixel, Nyquist = 0.5) to insert; input
        samples beyond it are ignored. Defaults to ``0.5``; ``None`` keeps
        every frequency.
    line_length : int | None
        Real-space length ``L`` of the lines. Lengths ``2m`` and ``2m + 1``
        give the same rfft width ``w``, so as for ``torch.fft.irfft`` it
        defaults to the even ``2 * (w - 1)``; give it for odd lengths.
    interpolation : str
        ``"linear"`` (default) or ``"cubic"`` (Catmull-Rom).

    Returns
    -------
    images : torch.Tensor
        Complex accumulated data ``(bv, h, h // 2 + 1)``, on the input device.
    weight_images : torch.Tensor
        Real accumulated weights, the same shape.

    Notes
    -----
    Implementation:

    - torch: ``reference/_line.py::insert_lines_2d``
    - Mojo: ``_backend/_mojo/_line_2d.mojo::_insert_line_2d_pixel``
    """
    if lines.dim() != 3:
        raise ValueError("lines must be (bp, bv, w) for multi-image")
    if weights is not None and weights.dim() != lines.dim():
        raise ValueError(
            "weights must have the shape of lines, "
            f"{tuple(lines.shape)}; got {tuple(weights.shape)}"
        )
    lines_bv = lines.transpose(0, 1).contiguous()  # (bp, bv, w) -> (bv, bp, w)
    w = weights.transpose(0, 1).contiguous() if weights is not None else None
    data, wimg = _insert_lines_2d(
        lines_bv,
        w,
        directions,
        shifts_2d,
        image_shape,
        fftfreq_max,
        interpolation,
        line_length,
    )
    return data, wimg
