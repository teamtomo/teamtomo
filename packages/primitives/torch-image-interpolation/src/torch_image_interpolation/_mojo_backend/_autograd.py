"""``torch.autograd.Function`` wrappers around the Mojo kernels.

Sampling and insertion are adjoints of one another, so each one's data
gradient is the other's kernel: d/d(image) of a sample is a scatter of the
output gradient, d/d(values) of an insertion is a gather of the image gradient.
Both also differentiate w.r.t. the coordinates via the analytical spatial
derivative of the interpolant (zero for ``nearest``).

Only the coordinates (and, where the coordinate gradient needs it, the image /
values) are saved for backward -- no per-tap intermediates -- so peak memory is
independent of the interpolation stencil size.

The Functions are differentiable ONCE: the backward kernels are not themselves
differentiable, and asking for a higher-order gradient through them raises
(see `_first_order_only`) instead of silently dropping the term.

Insertion accumulates into its image and weights IN PLACE, like the pure-torch
``index_put_`` implementation. `InsertFunction` updates both in one fused
launch and returns both; autograd only permits that when neither input is a
view of another tensor, so for views `_api` falls back to
`InsertImageFunction` + `InsertWeightsFunction`, each returning the
single (view) tensor it modified. When the weights are not part of the graph at
all (``nearest``, or coordinates that need no gradient) `InsertImageFunction`
updates them on the side, in the same launch.
"""

from __future__ import annotations

from typing import Any

import torch

from . import _layouts, _ops

_ONCE_DIFFERENTIABLE = (
    b"torch-image-interpolation: the Mojo kernels are differentiable only once. "
    b"For higher-order gradients run the forward pass on the reference backend "
    b"(`with torch_image_interpolation.use_backend('reference'): ...`)."
)


def _first_order_only(
    depends_on: tuple[torch.Tensor | None, ...],
    gradients: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Make differentiating kernel-computed ``gradients`` again an error.

    A backward kernel returns plain numbers: under ``create_graph=True`` they
    would enter the higher-order graph as constants, and every second-order
    term through them would silently be missing. Instead, whenever something
    they ``depends_on`` (the incoming gradients, the saved inputs) is part of
    a graph, they are attached to a node that raises as soon as it is
    backpropagated through. First-order use, with or without ``create_graph``,
    is unaffected.

    This is ``torch.autograd.function.once_differentiable`` with two
    differences: it also looks at the saved inputs (the decorator only checks
    the incoming gradients, and so lets ``grad(out.sum(), coords,
    create_graph=True)`` through as a constant), and it is applied to the
    kernel outputs only, so that an insertion's identity gradient to its image
    and weights stays differentiable.
    """
    if not torch.is_grad_enabled():  # an ordinary backward pass
        return gradients
    if not any(t is not None and t.requires_grad for t in depends_on):
        return gradients
    present = [g for g in gradients if g is not None]
    if not present:
        return gradients
    raise_on_backward = torch._C._functions.DelayedError(
        _ONCE_DIFFERENTIABLE, len(present)
    )
    guarded = raise_on_backward(*[g.detach().requires_grad_() for g in present])
    if isinstance(guarded, torch.Tensor):
        guarded = (guarded,)
    remaining = iter(guarded)
    return tuple(None if g is None else next(remaining) for g in gradients)


class SampleFunction(torch.autograd.Function):
    """image (``(c, *spatial)`` / ``(*spatial)``) interpolated at coords (n, ndim).

    Returns an ``out_shape`` tensor in the image dtype (``n * c`` elements).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        image: torch.Tensor,
        coords: torch.Tensor,
        ndim: int,
        interp: int,
        out_shape: tuple[int, ...],
    ) -> torch.Tensor:
        out, read = _ops.sample_forward(image, coords, ndim, interp, out_shape)
        # The backward pass reads the image the forward did, copy or not --
        # unless it scatters an image gradient into the image's own layout, which
        # the forward may have copied out of (see `_layouts.copies`).
        in_place = ctx.needs_input_grad[0] and not _layouts.copies(
            image,
            coords.shape[0],
            ndim,
            interp,
            grad_image=True,
            grad_coords=ctx.needs_input_grad[1],
        )
        ctx.save_for_backward(image if in_place else read, coords)
        ctx.ndim = ndim
        ctx.interp = interp
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_samples: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        image, coords = ctx.saved_tensors
        need_image, need_coords = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_image or need_coords):
            return None, None, None, None, None
        grad_image, grad_coords = _ops.sample_backward(
            image,
            coords,
            grad_samples,
            ctx.ndim,
            ctx.interp,
            need_grad_image=need_image,
            need_grad_coords=need_coords,
        )
        grad_image, grad_coords = _first_order_only(
            (image, coords, grad_samples), (grad_image, grad_coords)
        )
        return grad_image, grad_coords, None, None, None


class InsertFunction(torch.autograd.Function):
    """image += splat(values), weights += splat(1) at coords -- IN PLACE, one launch.

    ``image`` is the caller's ``(*spatial)`` / ``(c, *spatial)`` tensor (real or
    complex) and must not be a view; ``values`` is ``(n, c)`` in the image dtype.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        image: torch.Tensor,
        weights: torch.Tensor,
        values: torch.Tensor,
        coords: torch.Tensor,
        ndim: int,
        interp: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ops.insert_forward(values, coords, image, weights, ndim, interp)
        ctx.mark_dirty(image, weights)
        ctx.save_for_backward(values, coords)
        ctx.ndim = ndim
        ctx.interp = interp
        return image, weights

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_image: torch.Tensor, grad_weights: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
    ]:
        values, coords = ctx.saved_tensors
        need_values, need_coords = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        grad_values = grad_coords = None
        if need_values or need_coords:
            grad_values, grad_coords = _ops.insert_backward(
                values,
                coords,
                grad_image,
                grad_weights if need_coords else None,
                ctx.ndim,
                ctx.interp,
                need_grad_values=need_values,
                need_grad_coords=need_coords,
            )
            grad_values, grad_coords = _first_order_only(
                (values, coords, grad_image, grad_weights), (grad_values, grad_coords)
            )
        # outputs = inputs + splat(...): identity gradient to image and weights
        return grad_image, grad_weights, grad_values, grad_coords, None, None


class InsertImageFunction(torch.autograd.Function):
    """image (``(c, *spatial)`` / ``(*spatial)``) += splat(values) -- IN PLACE.

    View-safe: the single modified tensor is the only output. ``weights``, if
    given, also receives ``+= splat(1)`` in the same launch, but as a side
    effect outside the graph: it must not require grad, nor may the
    coordinates (their gradient through the weights would be lost).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        image: torch.Tensor,
        values: torch.Tensor,
        coords: torch.Tensor,
        weights: torch.Tensor | None,
        ndim: int,
        interp: int,
    ) -> torch.Tensor:
        _ops.insert_forward(values, coords, image, weights, ndim, interp)
        ctx.mark_dirty(image)
        if weights is not None:
            # not an output, so autograd does not bump its version itself
            torch.autograd.graph.increment_version(weights)
        ctx.save_for_backward(values, coords)
        ctx.ndim = ndim
        ctx.interp = interp
        return image

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_image: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor | None, torch.Tensor | None, None, None, None
    ]:
        values, coords = ctx.saved_tensors
        need_values, need_coords = ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        grad_values = grad_coords = None
        if need_values or need_coords:
            grad_values, grad_coords = _ops.insert_backward(
                values,
                coords,
                grad_image,
                None,
                ctx.ndim,
                ctx.interp,
                need_grad_values=need_values,
                need_grad_coords=need_coords,
            )
            grad_values, grad_coords = _first_order_only(
                (values, coords, grad_image), (grad_values, grad_coords)
            )
        # image_out = image_in + splat(...): identity gradient to the input image
        return grad_image, grad_values, grad_coords, None, None, None


class InsertWeightsFunction(torch.autograd.Function):
    """weights (*spatial,) += splat(1) at coords -- IN PLACE (view-safe)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, weights: torch.Tensor, coords: torch.Tensor, ndim: int, interp: int
    ) -> torch.Tensor:
        _ops.insert_weights_forward(coords, weights, ndim, interp)
        ctx.mark_dirty(weights)
        ctx.save_for_backward(coords)
        ctx.ndim = ndim
        ctx.interp = interp
        return weights

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, None, None]:
        (coords,) = ctx.saved_tensors
        grad_coords = None
        if ctx.needs_input_grad[1]:
            grad_coords = _ops.insert_weights_backward(
                coords, grad_weights, ctx.ndim, ctx.interp
            )
            (grad_coords,) = _first_order_only((coords, grad_weights), (grad_coords,))
        return grad_weights, grad_coords, None, None


class DeformFunction(torch.autograd.Function):
    """``(t, h, w)`` frames resampled through ``(t, 2, nh, nw)`` shift splines.

    Returns the frames, or their sum with ``total``. ``weights_y`` are the
    spline's ``(h, nh)`` y weights, which the backward pass needs. Saves
    the shifts and, for their gradient, the frames: nothing per pixel.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        frames: torch.Tensor,
        shifts: torch.Tensor,
        weights_y: torch.Tensor,
        spline: int,
        interp: int,
        total: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(
            frames if ctx.needs_input_grad[1] else None, shifts, weights_y
        )
        ctx.shape = tuple(frames.shape)
        ctx.spline = spline
        ctx.interp = interp
        ctx.total = total
        return _ops.apply_deformation_field(frames, shifts, spline, interp, sum=total)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        frames, shifts, weights_y = ctx.saved_tensors
        need_frames, need_shifts = ctx.needs_input_grad[:2]
        with torch.no_grad():
            grads = _ops.apply_deformation_field_backward(
                frames,
                shifts,
                grad,
                ctx.shape,
                weights_y,
                ctx.spline,
                ctx.interp,
                sum=ctx.total,
                need_grad_frames=need_frames,
                need_grad_shifts=need_shifts,
            )
        grad_frames, grad_shifts = _first_order_only((frames, shifts, grad), grads)
        return grad_frames, grad_shifts, None, None, None, None
