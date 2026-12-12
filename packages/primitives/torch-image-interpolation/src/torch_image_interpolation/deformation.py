"""Resample 2D frames through smooth, spline-parameterised deformation fields."""

from __future__ import annotations

from typing import Literal, overload

import torch

from torch_image_interpolation._mojo_backend import _api, _kernels, _ops
from torch_image_interpolation._mojo_backend._api import _Unsupported
from torch_image_interpolation._mojo_backend._autograd import DeformFunction
from torch_image_interpolation.backend import get_backend

from .image_interpolation_2d import sample_image_2d

Spline = Literal["catmull_rom", "bspline"]
Output = Literal["frames", "sum", "both"]

_SPLINE_CODES = {"bspline": 0, "catmull_rom": 1}
_INTERP_CODES = {"bilinear": 1, "bicubic": 2}

# Rows of the basis matrix M of each spline: the weights of the 4 control
# points around a position t in a knot interval are [1, t, t^2, t^3] @ M.
_BASIS = {
    "bspline": [
        [1 / 6, 4 / 6, 1 / 6, 0.0],
        [-0.5, 0.0, 0.5, 0.0],
        [0.5, -1.0, 0.5, 0.0],
        [-1 / 6, 0.5, -0.5, 1 / 6],
    ],
    "catmull_rom": [
        [0.0, 1.0, 0.0, 0.0],
        [-0.5, 0.0, 0.5, 0.0],
        [1.0, -2.5, 2.0, -0.5],
        [-0.5, 1.5, -1.5, 0.5],
    ],
}

# Most x knot intervals (nw - 1) the GPU kernel takes: its per-row table of
# cubics lives in threadgroup memory (see _mojo/_deform.mojo).
_MAX_GPU_INTERVALS = 128


@overload
def apply_deformation_field(
    image: torch.Tensor,
    shifts: torch.Tensor,
    *,
    spline: Spline = ...,
    interpolation: Literal["bilinear", "bicubic"] = ...,
    output: Literal["frames", "sum"] = ...,
) -> torch.Tensor: ...


@overload
def apply_deformation_field(
    image: torch.Tensor,
    shifts: torch.Tensor,
    *,
    spline: Spline = ...,
    interpolation: Literal["bilinear", "bicubic"] = ...,
    output: Literal["both"],
) -> tuple[torch.Tensor, torch.Tensor]: ...


def apply_deformation_field(
    image: torch.Tensor,
    shifts: torch.Tensor,
    *,
    spline: Spline = "catmull_rom",
    interpolation: Literal["bilinear", "bicubic"] = "bicubic",
    output: Output = "frames",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Resample frames at their pixel positions plus a smooth shift field.

    Pixel ``(y, x)`` of output frame ``i`` is ``image[i]`` sampled at
    ``(y + sy, x + sx)``, where ``(sy, sx)`` is the cubic spline of the shift
    control points ``shifts[i]`` evaluated exactly at that pixel. Sampling is
    :func:`sample_image_2d`'s, zero outside the frame. The spline follows
    torch-cubic-spline-grids: the control points span the frame, ``(0, 0)`` on
    pixel ``(0, 0)`` and ``(nh - 1, nw - 1)`` on pixel ``(h - 1, w - 1)``, they
    are not prefiltered (a B-spline smooths them, a Catmull-Rom spline passes
    through them), and each axis is extended past its ends linearly.

    Parameters
    ----------
    image: torch.Tensor
        ``(t, h, w)`` frames, or one ``(h, w)`` frame.
    shifts: torch.Tensor
        ``(t, 2, nh, nw)`` control points of each frame's ``(y, x)`` shift in
        pixels (``(2, nh, nw)`` for one frame), on the frames' device.
    spline: Literal["catmull_rom", "bspline"]
        The cubic spline through the control points.
    interpolation: Literal["bilinear", "bicubic"]
        How the frames are sampled.
    output: Literal["frames", "sum", "both"]
        Return the resampled frames, their sum over frames, or both
        (``(frames, sum)``). The sum is accumulated as the frames are made,
        without storing them.

    Returns
    -------
    torch.Tensor | tuple[torch.Tensor, torch.Tensor]
        ``(t, h, w)`` frames (``(h, w)`` for one frame), and/or their ``(h, w)``
        sum.

    Notes
    -----
    Implementation:

    - torch: :func:`dense_shift_field` per frame, then :func:`sample_image_2d`
    - Mojo: ``_mojo/_deform.mojo``, one pass over the frames with the field
      evaluated in-kernel, and ``_mojo/_deform_grad.mojo`` for the gradients

    Both are differentiable with respect to the image and the shifts, the Mojo
    kernels once. They save the image and the shifts for the backward pass, where
    torch saves every frame's sampling positions.
    """
    if spline not in _SPLINE_CODES:
        raise ValueError(
            f"spline must be one of {tuple(_SPLINE_CODES)}, got {spline!r}"
        )
    if interpolation not in _INTERP_CODES:
        raise ValueError(
            f"interpolation must be one of {tuple(_INTERP_CODES)}, "
            f"got {interpolation!r}"
        )
    if output not in ("frames", "sum", "both"):
        raise ValueError(f"output must be 'frames', 'sum' or 'both', got {output!r}")
    single = image.ndim == 2
    frames = image[None] if single else image
    field = shifts[None] if single else shifts
    if frames.ndim != 3:
        raise ValueError(
            f"image should have shape (t, h, w) or (h, w), got {image.shape}"
        )
    if field.ndim != 4 or field.shape[1] != 2 or field.shape[0] != frames.shape[0]:
        expected = "(2, nh, nw)" if single else f"({frames.shape[0]}, 2, nh, nw)"
        raise ValueError(
            f"shifts should have shape {expected}, got {tuple(shifts.shape)}"
        )
    if field.device != frames.device:
        raise ValueError(
            f"shifts ({field.device}) and image ({frames.device}) must be on the "
            "same device"
        )
    write = output != "sum"
    total = output != "frames"

    if _use_mojo(frames, field):
        contiguous = _ops.materialized(frames)
        control = _ops.materialized(field.to(torch.float32))
        codes = _SPLINE_CODES[spline], _INTERP_CODES[interpolation]
        if _needs_grad(frames, field):
            with torch.no_grad():
                weights_y = _spline_weights(
                    frames.shape[1], control.shape[2], spline, control
                )
            out, acc = DeformFunction.apply(
                contiguous, control, weights_y, *codes, write, total
            )
        else:
            out, acc = _ops.apply_deformation_field(
                contiguous, control, *codes, write=write, sum=total
            )
    else:
        out, acc = _apply_torch(frames, field, spline, interpolation, write, total)

    if out is not None and single:
        out = out[0]
    if output == "frames":
        return out
    if output == "sum":
        return acc
    return out, acc


def dense_shift_field(
    shifts: torch.Tensor,
    image_shape: tuple[int, int],
    spline: Spline = "catmull_rom",
) -> torch.Tensor:
    """The spline of shift control points at every pixel of a frame.

    Parameters
    ----------
    shifts: torch.Tensor
        ``(..., c, nh, nw)`` control points (e.g. ``c = 2`` for ``(y, x)``).
    image_shape: tuple[int, int]
        ``(h, w)`` of the frame they span.
    spline: Literal["catmull_rom", "bspline"]
        The cubic spline through the control points.

    Returns
    -------
    torch.Tensor
        ``(..., c, h, w)`` values at the pixels, as
        :func:`apply_deformation_field` evaluates them. Differentiable.
    """
    h, w = image_shape
    nh, nw = shifts.shape[-2:]
    wy = _spline_weights(h, nh, spline, shifts)
    wx = _spline_weights(w, nw, spline, shifts)
    return torch.einsum("hj,...jk,wk->...hw", wy, shifts, wx)


def _spline_weights(
    n_pixels: int, n_control: int, spline: Spline, like: torch.Tensor
) -> torch.Tensor:
    """``(n_pixels, n_control)`` weights of 1D control points at each pixel.

    The control points span the pixels (``i / (n_control - 1)`` sits on pixel
    ``i / (n_control - 1) * (n_pixels - 1)``) and are extended past each end
    linearly, as in torch-cubic-spline-grids. Created like ``like`` (dtype and
    device).
    """
    dtype = like.dtype if like.is_floating_point() else torch.float32
    device = like.device
    if n_control == 1:
        return torch.ones((n_pixels, 1), dtype=dtype, device=device)
    u = torch.arange(n_pixels, dtype=dtype, device=device) / max(n_pixels - 1, 1)
    x = u * (n_control - 1)
    i = torch.clamp(torch.floor(x), max=n_control - 2)
    t = x - i
    i = i.long()
    powers = torch.stack([torch.ones_like(t), t, t * t, t * t * t], dim=-1)
    m = torch.tensor(_BASIS[spline], dtype=dtype, device=device)
    b = powers @ m  # (n_pixels, 4): taps p[i - 1], p[i], p[i + 1], p[i + 2]
    # fold the linear extrapolation p[-1] = 2 p[0] - p[1] (and at the far end
    # p[n] = 2 p[n - 1] - p[n - 2]) into the taps on p[0] and p[1]
    first = (i == 0)[:, None]
    last = (i == n_control - 2)[:, None]
    b0, b1, b2, b3 = b.unbind(-1)
    folded = torch.stack(
        [
            torch.where(first[:, 0], 2 * b0, b0),
            torch.where(last[:, 0], b1 - b3, b1),
            torch.where(first[:, 0], b2 - b0, b2),
            torch.where(last[:, 0], 2 * b3, b3),
        ],
        dim=-1,
    )
    taps = torch.clamp(
        i[:, None] + torch.arange(-1, 3, device=device), 0, n_control - 1
    )
    weights = torch.zeros((n_pixels, n_control), dtype=dtype, device=device)
    return weights.scatter_add_(1, taps, folded)


def _apply_torch(
    frames: torch.Tensor,
    shifts: torch.Tensor,
    spline: Spline,
    interpolation: Literal["bilinear", "bicubic"],
    write: bool,
    total: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The reference: a dense shift field and a sample per frame."""
    t, h, w = frames.shape
    if t == 0:  # empty frames and a sum of zeros, attached to the inputs' graph
        zero = shifts.sum()
        return (
            frames + zero if write else None,
            frames.sum(0) + zero if total else None,
        )
    y = torch.arange(h, dtype=torch.float32, device=frames.device)
    x = torch.arange(w, dtype=torch.float32, device=frames.device)
    pixels = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1)  # (h, w, 2)
    corrected = []
    acc = None
    for i in range(t):
        field = dense_shift_field(shifts[i], (h, w), spline)  # (2, h, w)
        frame = sample_image_2d(
            frames[i], pixels + field.movedim(0, -1), interpolation=interpolation
        )
        if write:
            corrected.append(frame)
        if total:
            acc = frame if acc is None else acc + frame
    return (torch.stack(corrected) if write else None, acc)


def _needs_grad(frames: torch.Tensor, shifts: torch.Tensor) -> bool:
    return torch.is_grad_enabled() and (frames.requires_grad or shifts.requires_grad)


def _unsupported_reason(
    frames: torch.Tensor, shifts: torch.Tensor
) -> _Unsupported | None:
    """Why the Mojo kernels can't serve this call, or None if they can."""
    if frames.dtype != torch.float32:
        return _Unsupported(
            f"the image dtype {frames.dtype} is not supported by the Mojo "
            "deformation kernels (float32 only)",
            key=f"deform-dtype:{frames.dtype}",
            fix="Convert the image with image.float() to use them.",
        )
    if not shifts.is_floating_point():
        return _Unsupported(f"shifts dtype {shifts.dtype} is not a floating point type")
    if _api._functorch_transforms_active():
        return _Unsupported(
            "a torch.func transform (grad, vmap, jvp, ...) is active, which the "
            "Mojo kernels don't support",
            key="torch.func",
            fix="Use torch.autograd (loss.backward(), torch.autograd.grad) "
            "instead of torch.func to keep the kernels.",
        )
    if _api._has_tangent(frames, shifts):
        return _Unsupported(
            "an input carries a forward-mode AD tangent, which the Mojo kernels "
            "don't support",
            key="forward-ad",
            fix="Use reverse-mode autodiff (torch.autograd) to keep the kernels.",
        )
    device_type = frames.device.type
    if device_type not in ("cpu", "cuda", "mps"):
        return _Unsupported(f"device {device_type!r} is not supported")
    _, h, w = frames.shape
    if h * w >= 2**31:
        return _Unsupported("frames of 2**31 pixels or more are not supported")
    if device_type != "cpu":
        if shifts.shape[-1] - 1 > _MAX_GPU_INTERVALS:
            return _Unsupported(
                "the Mojo GPU deformation kernels take at most "
                f"{_MAX_GPU_INTERVALS + 1} control points along x, got "
                f"{shifts.shape[-1]}",
                key="deform-control-points",
                fix="Use a coarser field, or keep the tensors on the CPU, where "
                "the kernels have no limit.",
            )
        # atomic adds, in whatever order the threads get there
        if _needs_grad(frames, shifts) and torch.are_deterministic_algorithms_enabled():
            return _Unsupported(
                "torch.use_deterministic_algorithms(True) is set and the Mojo GPU "
                "gradient of apply_deformation_field is not deterministic",
                key="deterministic-deform",
                fix="Turn torch.use_deterministic_algorithms off around these "
                "calls to use the kernels, or keep the tensors on the CPU, where "
                "the Mojo kernels are deterministic.",
            )
    kind: _kernels.Kind = "cpu" if device_type == "cpu" else "gpu"
    error = _kernels.load_error(kind)
    if error is not None:
        return _Unsupported(
            f"the Mojo {kind} kernels are not available ({error!r})", kind=kind
        )
    return None


def _use_mojo(frames: torch.Tensor, shifts: torch.Tensor) -> bool:
    """Whether the Mojo kernels run this call; see ``_api.should_use_mojo``."""
    if get_backend() == "torch":
        return False
    return _api.accept_or_report(_unsupported_reason(frames, shifts))
