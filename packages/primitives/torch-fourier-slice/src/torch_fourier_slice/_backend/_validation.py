"""Input validation and host-buffer preparation shared by the Fourier-slice operators.

Naming follows the kernels: ``bv`` is the batch of volumes, ``bp`` the batch of
projections; a volume's spatial axes are ``(d, h, w)`` with ``sidelength`` the
cube edge (``= h``) and ``sidelength_half = w`` the rfft width.

The error messages are read by callers of the public functions, so they use the
public argument names (``volume_rfft``, ``image_rfft``, ``rotation_matrices``
...), say what was expected and quote what was passed.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

_INTERP_CODES = {"linear": 0, "cubic": 1}


def interp_code(interpolation: str) -> int:
    """Map an interpolation name to the Mojo kernel's integer code."""
    if interpolation not in _INTERP_CODES:
        raise ValueError(
            f"interpolation must be one of {sorted(_INTERP_CODES)}, got "
            f"{interpolation!r}"
        )
    return _INTERP_CODES[interpolation]


def complex_buffer(x: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """``x`` as the buffer a kernel reads: complex64 on ``device``, viewed as real.

    Contiguous float32 ``(..., 2)``. The kernels read the tensor's memory through
    its raw address, so a lazy conjugation (``x.conj()``, and every cotangent of
    a loss such as ``(out.conj() * target).real.sum()``) is resolved first:
    ``.contiguous()`` alone leaves the conjugate bit set unless it happens to
    copy, and ``torch.view_as_real`` rejects it.
    """
    x = x.to(device=device, dtype=torch.complex64)
    return torch.view_as_real(x.resolve_conj().resolve_neg().contiguous())


def real_buffer(x: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """``x`` as the buffer a kernel reads: contiguous float32 on ``device``.

    A lazy negation (``z.conj().imag`` is one) is resolved, as the kernels read
    the tensor's memory through its raw address (see :func:`complex_buffer`).
    """
    return x.to(device=device, dtype=torch.float32).resolve_neg().contiguous()


def placeholder_buffer(device: torch.device | str) -> torch.Tensor:
    """A one-element float32 buffer for a kernel argument the call does not use.

    A kernel takes its full list of buffers whatever the call needs. One it
    will neither read nor write (the weights and the weight volume of an
    unweighted insertion: ``has_weights == 0``) still needs a valid device
    address, but not an allocation of its nominal size. Uninitialised.
    """
    return torch.empty(1, dtype=torch.float32, device=device)


class KernelParams(NamedTuple):
    """Scalar parameters passed to every kernel.

    Read by NAME on the Mojo side (``params_obj.interp`` etc.) so there are no
    positional/index conventions to keep in sync. One layout serves all kernels;
    fields a given kernel doesn't use are 0 (e.g. ``has_weights`` /
    ``friedel_double`` / ``skip_redundant`` are scatter-only). Shape-derived
    params (bp, sidelength, batch sizes) are read from the tensors, not here.
    """

    oversampling: float  # array index per projection index, see sampling_scale
    radius_cutoff_sq: float
    has_shifts_2d: int
    has_weights: int
    friedel_double: int
    skip_redundant: int
    interp: int
    ewald_curvature: float
    has_shifts_3d: int
    # most threads a CPU kernel may use: torch.get_num_threads() at the call
    num_threads: int
    line_length: int = 0  # real-space length of the lines (line kernels only)
    # anisotropic magnification of the slices (see `Magnification`)
    mag_yy: float = 1.0
    mag_yx: float = 0.0
    mag_xy: float = 0.0
    mag_xx: float = 1.0
    mag_scale: float = 1.0
    # slice-extraction pose gradient: also accumulate the magnification gradient
    compute_mag_grad: int = 0
    # GPU insertion optimisation level (private, for benchmarks): see gpu_opt()
    gpu_opt: int = -1


# number of optimisation levels of the GPU insertion kernels (`GPU_OPT_LEVELS`
# in `_mojo/_device.mojo`); the default is the highest
GPU_OPT_LEVELS = 4


def gpu_opt() -> int:
    """The GPU insertions' optimisation level, from ``TORCH_FOURIER_SLICE_GPU_OPT``.

    Private, for benchmarks: 0 is the original kernel, each level adds one
    optimisation; unset is the highest.
    """
    level = int(os.environ.get("TORCH_FOURIER_SLICE_GPU_OPT", GPU_OPT_LEVELS - 1))
    if not 0 <= level < GPU_OPT_LEVELS:
        raise ValueError(
            f"TORCH_FOURIER_SLICE_GPU_OPT={level}: expected 0 to {GPU_OPT_LEVELS - 1}"
        )
    return level


def resolve_line_length(line_rfft_width: int, line_length: int | None = None) -> int:
    """Real-space length of central lines with ``line_rfft_width`` rfft samples.

    A line of length ``n`` has ``n // 2 + 1`` rfft samples, the same for
    ``n = 2m`` and ``2m + 1``, so the width alone can't tell them apart. As for
    ``torch.fft.irfft``, the length is the even ``2 * (width - 1)`` unless
    ``line_length`` says otherwise.
    """
    if line_length is None:
        return 2 * (int(line_rfft_width) - 1)
    length = int(line_length)
    if length <= 0 or length // 2 + 1 != line_rfft_width:
        raise ValueError(
            f"line_length {length} needs {length // 2 + 1} rfft samples per line, "
            f"but the lines have {line_rfft_width}"
        )
    return length


def _square_side(shape: Sequence[int], ndim: int, name: str) -> int:
    """The side of a real-space ``shape`` with ``ndim`` equal sides."""
    try:
        sides = tuple(int(s) for s in shape)
    except TypeError:
        raise ValueError(
            f"{name} must be a sequence of {ndim} equal ints, got {shape!r}"
        ) from None
    if len(sides) != ndim or len(set(sides)) != 1:
        cube = "cubic" if ndim == 3 else "square"
        raise ValueError(f"{name} {tuple(shape)} must be {cube} ({ndim} equal sides)")
    side = sides[0]
    if side <= 0:
        raise ValueError(f"{name} side length ({side}) must be positive")
    return side


def validate_volume_shape(volume_shape: Sequence[int]) -> tuple[int, int, int]:
    """Check a real-space volume shape is cubic; return it as ints.

    Its rfft shape is ``torch_grid_utils.rfft_shape(volume_shape)``.
    """
    side = _square_side(volume_shape, 3, "volume_shape")
    return (side, side, side)


def validate_image_shape(image_shape: Sequence[int]) -> tuple[int, int]:
    """Check a real-space image shape is square; return it as ints.

    Its rfft shape is ``torch_grid_utils.rfft_shape(image_shape)``.
    """
    side = _square_side(image_shape, 2, "image_shape")
    return (side, side)


def output_sidelength(output_shape: Sequence[int] | None, default: int) -> int:
    """The side of the slices to extract: of ``output_shape``, or ``default``.

    ``output_shape`` is the real-space ``(h, h)`` of the slices (``None`` for
    the volume's own side): square, of a positive side.
    """
    if output_shape is None:
        return default
    return _square_side(output_shape, 2, "output_shape")


def output_line_length(output_length: int | None, default: int) -> int:
    """The real-space length of the lines to extract: ``output_length`` or ``default``.

    ``None`` gives ``default`` (the side of the array the lines are cut from).
    """
    if output_length is None:
        return default
    try:
        length = int(output_length)
    except (TypeError, ValueError):
        length = 0
    if length <= 0:
        raise ValueError(
            f"output_length must be a positive int or None, got {output_length!r}"
        )
    return length


def validate_reconstruction(
    reconstruction: torch.Tensor,
) -> tuple[torch.Tensor, int, int, int]:
    """Check/normalise rfft volume; return (4d, bv, sidelength, sidelength_half).

    Expects an rfft volume with DC at the origin (unshifted), shape
    ``(d, h, w)`` or ``(bv, d, h, w)``, cubic (``w = h // 2 + 1``), of any side.
    The public functions' ``volume_rfft``.
    """
    shape = tuple(reconstruction.shape)
    if not reconstruction.is_complex():
        raise ValueError(
            "volume_rfft must be a complex tensor (the rfft of a volume), got dtype "
            f"{reconstruction.dtype}"
        )
    if reconstruction.dim() == 3:
        reconstruction = reconstruction.unsqueeze(0)
    if reconstruction.dim() != 4:
        raise ValueError(
            f"volume_rfft must be (d, h, w) or (bv, d, h, w), got shape {shape}"
        )
    bv, depth, sidelength, sidelength_half = reconstruction.shape
    if depth != sidelength:
        raise ValueError(
            f"volume_rfft must be the rfft of a cubic volume: depth d={depth} must "
            f"equal height h={sidelength} (shape {shape})"
        )
    if sidelength_half != sidelength // 2 + 1:
        raise ValueError(
            f"volume_rfft must be the rfft of a cubic volume: rfft width "
            f"w={sidelength_half} must equal h // 2 + 1 = {sidelength // 2 + 1} "
            f"(shape {shape})"
        )
    return reconstruction, bv, sidelength, sidelength_half


def _public_shape(tensor: torch.Tensor, multichannel: bool) -> tuple[int, ...]:
    """``tensor``'s shape as the caller passed it, for an error message.

    The multichannel insertions take pose-major ``(bp, bv, ...)`` tensors and
    hand the backend their ``(bv, bp, ...)`` transpose.
    """
    shape = tuple(tensor.shape)
    if multichannel and len(shape) >= 2:
        return (shape[1], shape[0], *shape[2:])
    return shape


def validate_slices(
    image_rfft: torch.Tensor, weights: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Check the rfft slices to insert and their weights; both as ``(bv, bp, h, w)``.

    The public insertions' ``image_rfft`` and ``weights``, as the Functions get
    them: ``(bp, h, w)`` for one volume, ``(bv, bp, h, w)`` for several.
    """
    multichannel = image_rfft.dim() == 4
    if not image_rfft.is_complex():
        raise ValueError(
            "image_rfft must be a complex tensor (the rfft of the images), got "
            f"dtype {image_rfft.dtype}"
        )
    if image_rfft.dim() not in (3, 4):
        raise ValueError(
            "image_rfft must be (bp, h, w) or (bp, bv, h, w), got shape "
            f"{tuple(image_rfft.shape)}"
        )
    h, w = image_rfft.shape[-2:]
    if w != h // 2 + 1:
        raise ValueError(
            "image_rfft must hold the rfft of square images, (..., h, w) with "
            f"w = h // 2 + 1: got h={h}, w={w} where h // 2 + 1 = {h // 2 + 1}. "
            "(For backproject_2d_to_3d: the images must be square.)"
        )
    if weights is not None and weights.shape != image_rfft.shape:
        raise ValueError(
            "weights must have the shape of image_rfft, "
            f"{_public_shape(image_rfft, multichannel)}; got "
            f"{_public_shape(weights, multichannel)}"
        )
    if not multichannel:
        image_rfft = image_rfft.unsqueeze(0)
        weights = None if weights is None else weights.unsqueeze(0)
    return image_rfft, weights


def validate_lines(
    lines: torch.Tensor, weights: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Check the rfft lines to insert and their weights; both as ``(bv, bp, w)``.

    The public insertions' ``lines`` and ``weights``, as the Functions get them:
    ``(bp, w)`` for one volume / image, ``(bv, bp, w)`` for several.
    """
    multichannel = lines.dim() == 3
    if not lines.is_complex():
        raise ValueError(
            f"lines must be complex (rfft half-lines), got dtype {lines.dtype}"
        )
    if lines.dim() not in (2, 3):
        raise ValueError(
            f"lines must be (bp, w) or (bp, bv, w), got shape {tuple(lines.shape)}"
        )
    if weights is not None and weights.shape != lines.shape:
        raise ValueError(
            f"weights must have the shape of lines, "
            f"{_public_shape(lines, multichannel)}; got "
            f"{_public_shape(weights, multichannel)}"
        )
    if not multichannel:
        lines = lines.unsqueeze(0)
        weights = None if weights is None else weights.unsqueeze(0)
    return lines, weights


def _check_batch(name: str, tensor: torch.Tensor, batch: int, bv: int) -> None:
    """A pose tensor's leading batch: shared by every channel, or one per channel."""
    if batch not in (1, bv):
        raise ValueError(
            f"{name} of shape {tuple(tensor.shape)} has a leading batch of {batch}, "
            f"which must be 1 or the number of channels bv = {bv} (one set of poses "
            "for every volume / image, or one set each)"
        )


def _check_pose_count(name: str, tensor: torch.Tensor, count: int, bp: int) -> None:
    """A per-pose tensor's entries against the number of poses."""
    if count != bp:
        raise ValueError(
            f"{name} of shape {tuple(tensor.shape)} holds {count} entries for {bp} "
            "poses: it must hold one per pose"
        )


def prep_rotations(
    rotations: torch.Tensor, bv: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, int, int]:
    """Normalise rotations to a contiguous float32 ``(bv_rot, bp, 3, 3)`` on ``device``.

    ``device`` is the CPU for the CPU kernel and the compute GPU for the
    zero-copy GPU kernel (which reads this buffer's device memory directly).
    """
    given = rotations
    if rotations.dim() == 2:
        rotations = rotations.unsqueeze(0)
    if rotations.dim() == 3:
        rotations = rotations.unsqueeze(0)
    if rotations.dim() != 4 or rotations.shape[-2:] != (3, 3):
        raise ValueError(
            "rotation_matrices must be (3, 3), (bp, 3, 3) or (bv, bp, 3, 3), got "
            f"shape {tuple(given.shape)}"
        )
    bv_rot = rotations.shape[0]
    bp = rotations.shape[1]
    _check_batch("rotation_matrices", given, bv_rot, bv)
    rot = real_buffer(rotations, device)
    return rot, bv_rot, bp


def prep_directions_3d(
    directions: torch.Tensor, bv: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, int, int]:
    """Normalise line directions to float32 ``(bv_dir, bp, 3)`` on ``device``.

    A central *line* is posed by a direction on the sphere (a zyx vector), not a
    rotation matrix. Accepts ``(3,)`` (one node), ``(bp, 3)`` or ``(bv_dir, bp,
    3)``. Directions should be unit-norm; a non-unit vector rescales the line's
    frequency sampling (not normalised here so the direction gradient stays exact).
    """
    d = directions
    if d.dim() == 1:
        d = d.reshape(1, 1, 3)
    elif d.dim() == 2:
        d = d.unsqueeze(0)
    if d.dim() != 3 or d.shape[-1] != 3:
        raise ValueError(
            "directions must be (3,), (bp, 3) or (bv, bp, 3), got shape "
            f"{tuple(directions.shape)}"
        )
    bv_dir = d.shape[0]
    bp = d.shape[1]
    _check_batch("directions", directions, bv_dir, bv)
    return real_buffer(d, device), bv_dir, bp


def prep_directions_2d(
    directions: torch.Tensor, bv: int, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, int, int]:
    """Normalise 2D line directions to float32 ``(bv_dir, bp, 2)`` on ``device``.

    A central line of a 2D image is posed by a direction on the circle (a yx unit
    vector). Accepts ``(2,)``, ``(bp, 2)`` or ``(bv_dir, bp, 2)``. Should be
    unit-norm (a non-unit vector rescales the line's frequency sampling).
    """
    d = directions
    if d.dim() == 1:
        d = d.reshape(1, 1, 2)
    elif d.dim() == 2:
        d = d.unsqueeze(0)
    if d.dim() != 3 or d.shape[-1] != 2:
        raise ValueError(
            "directions must be (2,), (bp, 2) or (bv, bp, 2), got shape "
            f"{tuple(directions.shape)}"
        )
    bv_dir = d.shape[0]
    bp = d.shape[1]
    _check_batch("directions", directions, bv_dir, bv)
    return real_buffer(d, device), bv_dir, bp


def validate_image_2d(image_rfft: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    """Check/normalise a 2D rfft image; return (3d, bv, sidelength, sidelength_half).

    Expects rfft with DC at origin, shape ``(h, w)`` or ``(bv, h, w)``, square
    (``w = h // 2 + 1``), of any side.
    """
    shape = tuple(image_rfft.shape)
    if not image_rfft.is_complex():
        raise ValueError(
            "image_rfft must be a complex tensor (the rfft of an image), got dtype "
            f"{image_rfft.dtype}"
        )
    if image_rfft.dim() == 2:
        image_rfft = image_rfft.unsqueeze(0)
    if image_rfft.dim() != 3:
        raise ValueError(f"image_rfft must be (h, w) or (bv, h, w), got shape {shape}")
    bv, h, w = image_rfft.shape
    if w != h // 2 + 1:
        raise ValueError(
            f"image_rfft must be the rfft of a square image: rfft width w={w} must "
            f"equal h // 2 + 1 = {h // 2 + 1} (shape {shape})"
        )
    return image_rfft, bv, h, w


def prep_shifts_2d(
    shifts_2d: torch.Tensor | None,
    bv: int,
    bp: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, int]:
    """Normalise 2D shifts to float32 ``(bv_shift_2d, bp, 2)`` on ``device``; + flag."""
    if shifts_2d is None:
        return torch.zeros(1, bp, 2, dtype=torch.float32, device=device), 0
    shifts_2d_t = shifts_2d
    if shifts_2d_t.dim() == 2:
        shifts_2d_t = shifts_2d_t.unsqueeze(0)
    if shifts_2d_t.dim() != 3 or shifts_2d_t.shape[-1] != 2:
        raise ValueError(
            "shifts_2d must be (bp, 2) or (bv, bp, 2), got shape "
            f"{tuple(shifts_2d.shape)}"
        )
    _check_batch("shifts_2d", shifts_2d, shifts_2d_t.shape[0], bv)
    _check_pose_count("shifts_2d", shifts_2d, shifts_2d_t.shape[1], bp)
    return real_buffer(shifts_2d_t, device), 1


def prep_shifts_3d(
    shifts_3d: torch.Tensor | None,
    bv: int,
    bp: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, int]:
    """Normalise 3D shifts to zyx float32 ``(bv_shift_3d, bp, 3)``; + a set flag."""
    if shifts_3d is None:
        return torch.zeros(1, bp, 3, dtype=torch.float32, device=device), 0
    s = shifts_3d
    if s.dim() == 2:
        s = s.unsqueeze(0)
    if s.dim() != 3 or s.shape[-1] != 3:
        raise ValueError(
            "shifts_3d must be (bp, 3) or (bv, bp, 3), got shape "
            f"{tuple(shifts_3d.shape)}"
        )
    _check_batch("shifts_3d", shifts_3d, s.shape[0], bv)
    _check_pose_count("shifts_3d", shifts_3d, s.shape[1], bp)
    return real_buffer(s, device), 1
