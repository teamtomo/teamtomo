"""Helpers shared by the per-family backend modules."""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable


def first_order_backward(backward):
    """Decorate a ``Function.backward`` whose gradients are not differentiable.

    The kernels compute first derivatives only. Under ``create_graph=True`` a
    plain ``backward`` hands back gradients without a graph, and a loss with,
    say, a gradient-penalty term silently loses its second-order part.
    :func:`torch.autograd.function.once_differentiable` makes differentiating
    them again raise instead, but only if a cotangent requires grad: for a loss
    linear in the output none does, and the gradient (which still depends on
    the poses) would again come back graph-less. ``create_graph=True`` is grad
    mode being on inside the backward, so the cotangents are then made to
    require grad first, and every second differentiation raises.
    """
    guarded = once_differentiable(backward)

    @functools.wraps(backward)
    def wrapper(ctx, *grads):
        if torch.is_grad_enabled():
            grads = tuple(
                grad if grad is None else grad.detach().requires_grad_()
                for grad in grads
            )
        return guarded(ctx, *grads)

    return wrapper


def magnification_params(
    transform_matrix: torch.Tensor | None, *, differentiable: bool
) -> torch.Tensor | None:
    """The kernels' magnification as a ``(5,)`` float64 tensor (None for none).

    ``[M_yy, M_yx, M_xy, M_xx, 1 / |det A|]`` for a real-space ``(2, 2)``
    matrix ``A`` (yx), ``M = (A^-1)^T``: the fields of :class:`Magnification`,
    computed with torch ops, so a gradient w.r.t. them reaches ``A`` through
    autograd. The extraction takes its gradient this way (``differentiable``);
    elsewhere a matrix that requires grad raises, since its gradient would be
    silently dropped.
    """
    if transform_matrix is None:
        return None
    a = torch.as_tensor(transform_matrix)
    if a.shape != (2, 2):
        raise ValueError(f"transform_matrix must be (2, 2), got {tuple(a.shape)}")
    if not differentiable and a.requires_grad and torch.is_grad_enabled():
        raise NotImplementedError(
            "transform_matrix gets no gradient in the insertion and backprojection "
            "(the extraction and project_3d_to_2d differentiate it): detach it"
        )
    # to the CPU first, then float64 (which MPS lacks); the copies are differentiable
    a = a.to("cpu").to(torch.float64)
    det = torch.linalg.det(a)
    if float(det.detach()) == 0.0:
        raise ValueError("transform_matrix must be invertible")
    m = torch.linalg.inv(a).mT
    return torch.cat([m.reshape(4), (1.0 / det.abs()).reshape(1)])


class Magnification(NamedTuple):
    """An anisotropic magnification of the slices, as the kernels take it.

    For a real-space magnification ``A`` (2 x 2, yx) the image at ``r`` is the
    projection at ``A r``, so a slice pixel at frequency ``k`` samples the
    unmagnified slice at ``M k``, ``M = (A^-1)^T``, its value scaled by
    ``1 / |det A|``. ``mag_*`` are ``M`` (row-major, yx) and ``mag_scale`` that
    scale, the ``KernelParams`` fields of the same names. The default is none.
    """

    mag_yy: float = 1.0
    mag_yx: float = 0.0
    mag_xy: float = 0.0
    mag_xx: float = 1.0
    mag_scale: float = 1.0

    @classmethod
    def from_params(cls, params: torch.Tensor | None) -> Magnification:
        """The magnification of :func:`magnification_params`' tensor (None for none)."""
        if params is None:
            return cls()
        return cls(*(float(v) for v in params.detach().cpu().tolist()))

    @classmethod
    def from_matrix(cls, transform_matrix: torch.Tensor | None) -> Magnification:
        """The magnification for a real-space ``(2, 2)`` matrix (None for none).

        Not differentiable: a matrix that requires grad raises.
        """
        return cls.from_params(
            magnification_params(transform_matrix, differentiable=False)
        )

    @property
    def is_identity(self) -> bool:
        return self == Magnification()


IDENTITY_MAGNIFICATION = Magnification()


def radius_cutoff(fftfreq_max: float | None, proj_sidelength: int) -> float:
    """The frequency cutoff, in pixels of a projection (slice or line).

    ``fftfreq_max`` is in cycles/pixel of the projection, so the cutoff is
    ``fftfreq_max * proj_sidelength``. ``None`` keeps every frequency: an
    infinite radius, which keeps a slice's corners (up to ``sqrt(2) / 2``
    cycles/pixel) as the canonical layer does. A negative (or NaN) cutoff is an
    error: the kernels compare squared radii, which would read it as its
    absolute value (as no cutoff at all, for NaN).
    """
    if fftfreq_max is None:
        return math.inf
    cutoff = float(fftfreq_max)
    if not cutoff >= 0.0:
        raise ValueError(
            "fftfreq_max must be a non-negative frequency in cycles/pixel (0.5 is "
            f"Nyquist), or None for no cutoff; got {fftfreq_max!r}"
        )
    return cutoff * proj_sidelength


def sampling_scale(sidelength: int, proj_sidelength: int) -> float:
    """Array frequency index per projection frequency index.

    A projection (slice or line) of side ``proj_sidelength`` and the volume or
    image of side ``sidelength`` it is cut from or inserted into share a pixel
    size, so the projection's frequency index ``k`` sits at
    ``k * sidelength / proj_sidelength`` in the array: an array padded to twice
    the projection's side is sampled at twice its index. The kernels take this
    as ``KernelParams.oversampling``.
    """
    return sidelength / proj_sidelength


def reduce_to(grad: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sum a per-(bv_rot/bv_shift_2d, bp, ...) grad down to ``target``'s shape.

    The pose tensors broadcast over the volume batch (leading size-1 dims and/or
    ``bv_rot/bv_shift_2d == 1``); the corresponding gradient sums those axes.
    """
    while grad.dim() > target.dim():
        grad = grad.sum(0)
    for dim in range(grad.dim()):
        if target.shape[dim] == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim, keepdim=True)
    return grad.reshape(target.shape).to(device=target.device, dtype=target.dtype)


def zero_unused_grads(
    grads: tuple[torch.Tensor | None, ...],
    inputs: tuple[object, ...],
    needs: tuple[bool, ...],
) -> tuple[torch.Tensor | None, ...]:
    """``grads``, with zeros for each input that needs a gradient but got none.

    The insertions turn off ``ctx.set_materialize_grads``, so an unused output
    (often the weight volume) arrives as ``None`` and its part of the backward
    is skipped. An input that only reaches the loss through that output still
    gets a zero gradient, as it would with materialised gradients.
    """
    return tuple(
        torch.zeros_like(x) if need and grad is None and torch.is_tensor(x) else grad
        for grad, x, need in zip(grads, inputs, needs, strict=True)
    )


def hermitian_planes(n: int) -> tuple[int, ...]:
    """Rfft x indices whose plane stores its own Hermitian mirror, for edge ``n``.

    See "Hermitian bookkeeping" in ``torch_fourier_slice/README.md``.
    """
    return (0, n // 2) if n % 2 == 0 else (0,)


def symmetrise_hermitian_planes(grad_volume: torch.Tensor) -> torch.Tensor:
    """Adjoint of the Hermitian double-insert on a volume's kx = 0 and n/2 planes."""
    out = grad_volume.contiguous().clone()
    for x in hermitian_planes(grad_volume.shape[-3]):
        plane = grad_volume[..., x]
        mirror = plane.flip(dims=(-2, -1)).roll(shifts=(1, 1), dims=(-2, -1))
        out[..., x] = plane + torch.conj(mirror)
    return out


def symmetrise_hermitian_columns(grad_image: torch.Tensor) -> torch.Tensor:
    """Adjoint of the Hermitian double-insert on an image's kx = 0 and n/2 columns."""
    out = grad_image.contiguous().clone()
    for x in hermitian_planes(grad_image.shape[-2]):
        column = grad_image[..., x]
        out[..., x] = column + torch.conj(column.flip(-1).roll(1, -1))
    return out


def input_pixel_scale(n: int, device: torch.device) -> torch.Tensor:
    """``(n, n // 2 + 1)`` weight of each input rfft pixel in an insertion.

    Mirrors ``_input_pixel_scale`` in ``_mojo/_common.mojo``.
    """
    scale = torch.ones((n, n // 2 + 1), device=device)
    scale[n // 2 + 1 :, 0] = 0
    scale[0, 0] = 0.5
    if n % 2 == 0:
        scale[n // 2, 0] = 0.5
        scale[:, n // 2] = 0.5
    return scale


def input_line_scale(n: int, device: torch.device) -> torch.Tensor:
    """``(n // 2 + 1,)`` weight of each input line sample in an insertion.

    Mirrors ``_input_line_scale`` in ``_mojo/_common.mojo``.
    """
    scale = torch.ones(n // 2 + 1, device=device)
    for x in hermitian_planes(n):
        scale[x] = 0.5
    return scale
