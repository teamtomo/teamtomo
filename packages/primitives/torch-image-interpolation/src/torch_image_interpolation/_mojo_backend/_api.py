"""Rank-generic sampling / insertion on top of the Mojo autograd Functions.

The public ``sample_image_{1,2,3}d`` / ``insert_into_image_{1,2,3}d`` validate
their inputs and, when `should_use_mojo` agrees, hand off here. These
wrappers do the shape plumbing shared by all ranks -- flattening the ``(...)``
batch of coordinates, sizing the output -- and call one kernel. Complex tensors
go to the kernels as they are (interleaved float pairs), and the autograd
``Function`` layer is skipped when no input requires a gradient: the host path
of a launch is a string of ~1us dispatcher calls and every one of them shows.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from teamtomo_mojo_utils import report_slow_call
from torch.autograd import forward_ad

from torch_image_interpolation.backend import get_backend

from . import _ops
from ._autograd import (
    InsertFunction,
    InsertImageFunction,
    InsertWeightsFunction,
    SampleFunction,
)
from ._kernels import PACKAGE, Kind, load_error, report_fallback
from ._strided import resolved

_SUPPORTED_DTYPES = (torch.float32, torch.complex64)

# Coordinate dtypes a *sample* takes on the Mojo path. The kernels work in
# float32 and would cast anything, but the torch path only samples with these:
# it raises for float64 / float16 coordinates ("expected scalar type Float but
# found Double") and scales narrow integer or bool ones wrongly. Insertion casts
# its coordinates with `.float()` on the torch path too, so any dtype is fine.
_SAMPLE_COORDINATE_DTYPES = (torch.float32, torch.int64, torch.int32)

# True while any torch.func / functorch transform (grad, vmap, jvp, ...) is
# running -- the check `torch.autograd.Function.apply` itself uses to switch to
# its functorch code path.
_functorch_transforms_active = getattr(
    torch._C, "_are_functorch_transforms_active", lambda: False
)


def _has_tangent(*tensors: torch.Tensor | None) -> bool:
    """Whether any tensor is a forward-mode AD dual tensor (carries a tangent)."""
    # `_current_level` is -1 outside `forward_ad.dual_level()`: one attribute
    # read on the common path; without the attribute, unpack every time
    if getattr(forward_ad, "_current_level", 0) < 0:
        return False
    return any(
        t is not None and forward_ad.unpack_dual(t).tangent is not None for t in tensors
    )


@dataclass(frozen=True)
class _Unsupported:
    """Why the Mojo kernels can't serve a call.

    ``kind`` names kernels that are unavailable. ``key`` marks a performance
    cliff (an input the caller could change, or a mode the kernels lack) that
    the ``auto`` backend warns about once per key; ``fix`` says what to do. The
    rest (wrong shapes, mismatched devices, ...) the torch path raises for.
    """

    reason: str
    kind: Kind | None = None
    key: str | None = None
    fix: str = ""


_NEAREST, _LINEAR, _CUBIC = 0, 1, 2
_INTERP_CODES: dict[tuple[str, int], dict[str, int]] = {
    ("sample", 1): {"nearest": _NEAREST, "linear": _LINEAR, "cubic": _CUBIC},
    ("sample", 2): {"nearest": _NEAREST, "bilinear": _LINEAR, "bicubic": _CUBIC},
    ("sample", 3): {"nearest": _NEAREST, "trilinear": _LINEAR},
    ("insert", 1): {"nearest": _NEAREST, "linear": _LINEAR},
    ("insert", 2): {"nearest": _NEAREST, "bilinear": _LINEAR},
    ("insert", 3): {"nearest": _NEAREST, "trilinear": _LINEAR},
}


def _unsupported_reason(
    op: str,
    ndim: int,
    image: torch.Tensor,
    coordinates: torch.Tensor,
    interpolation: str,
    values: torch.Tensor | None,
    weights: torch.Tensor | None,
) -> _Unsupported | None:
    """Why the Mojo kernels cannot serve this call, or None if they can."""
    reason = _unsupported_input(
        op, ndim, image, coordinates, interpolation, values, weights
    )
    if reason is not None:
        return reason if isinstance(reason, _Unsupported) else _Unsupported(reason)
    kind: Kind = "cpu" if image.device.type == "cpu" else "gpu"
    error = load_error(kind)
    if error is not None:
        return _Unsupported(
            f"the Mojo {kind} kernels are not available ({error!r})", kind=kind
        )
    return None


def _unsupported_input(
    op: str,
    ndim: int,
    image: torch.Tensor,
    coordinates: torch.Tensor,
    interpolation: str,
    values: torch.Tensor | None,
    weights: torch.Tensor | None,
) -> _Unsupported | str | None:
    """Why the kernels can't take these inputs (a cliff, or a plain reason)."""
    if interpolation not in _INTERP_CODES[op, ndim]:
        return (
            f"interpolation {interpolation!r} is not supported for a {ndim}D {op} "
            f"(one of {tuple(_INTERP_CODES[op, ndim])})"
        )
    if image.dtype not in _SUPPORTED_DTYPES:
        return _Unsupported(
            f"the image dtype {image.dtype} is not supported by the Mojo kernels "
            "(float32 / complex64 only)",
            key=f"dtype:{image.dtype}",
            fix="Convert the image with image.float() (or "
            "image.to(torch.complex64)) to use them.",
        )
    # Autograd modes the kernels' `autograd.Function`s do not implement. Inside
    # a torch.func transform the tensors are wrappers without a data pointer
    # and `Function.apply` requires a functorch-aware Function; a forward-mode
    # tangent would be dropped without a word. torch handles (or rejects) both.
    if _functorch_transforms_active():
        return _Unsupported(
            "a torch.func transform (grad, vmap, jvp, ...) is active, which the "
            "Mojo kernels don't support",
            key="torch.func",
            fix="Use torch.autograd (loss.backward(), torch.autograd.grad) "
            "instead of torch.func to keep the kernels.",
        )
    if _has_tangent(image, coordinates, values, weights):
        return _Unsupported(
            "an input carries a forward-mode AD tangent, which the Mojo kernels "
            "don't support",
            key="forward-ad",
            fix="Use reverse-mode autodiff (torch.autograd) to keep the kernels.",
        )
    # A lazy conjugate / negative view shares its base's memory and only carries
    # a flag: the kernels would read (and, inserting, write) the base's values.
    # Inputs that are only read are resolved before the launch (see
    # `teamtomo_mojo_utils.strided.resolved`); a lazy image is left to torch,
    # which raises for a conjugated image it samples and inserts through the
    # view otherwise.
    if image.is_conj() or image.is_neg():
        return _Unsupported(
            "the image is a lazy conjugate / negative view",
            key="lazy-view",
            fix="Materialise it with image.resolve_conj().resolve_neg() to use "
            "the Mojo kernels.",
        )
    device = image.device
    if coordinates.device != device:
        return "coordinates and image must be on the same device"
    device_type = device.type  # read once: each access builds a new str
    if device_type not in ("cpu", "cuda", "mps"):
        return f"device {device_type!r} is not supported"

    # Shapes. The kernels index raw memory with extents derived from the image
    # and the coordinate count, and re-check nothing: every buffer they are
    # handed must have exactly the shape those imply. Anything else goes to the
    # torch path, which raises (or broadcasts) as it always did.
    image_shape = image.shape
    if len(image_shape) != ndim and len(image_shape) != ndim + 1:
        return (
            f"image must have {ndim} or {ndim + 1} dimensions, "
            f"got shape {tuple(image_shape)}"
        )
    coordinates_shape = coordinates.shape
    if ndim != 1 and (len(coordinates_shape) == 0 or coordinates_shape[-1] != ndim):
        return (
            f"coordinates must have shape (..., {ndim}), got {tuple(coordinates_shape)}"
        )

    if op == "sample":
        if coordinates.dtype not in _SAMPLE_COORDINATE_DTYPES:
            return (
                f"coordinates dtype {coordinates.dtype} is not supported for "
                "sampling (float32, or int32 / int64)"
            )
    else:
        if values is None:
            return "insertion requires values"
        if values.device != device:
            return "values and image must be on the same device"
        if values.dtype != image.dtype:
            return "values dtype must match the image dtype"
        batch_shape = coordinates_shape if ndim == 1 else coordinates_shape[:-1]
        if len(image_shape) == ndim:
            values_shape, spatial_shape = batch_shape, image_shape
        else:
            values_shape = (*batch_shape, image_shape[0])
            spatial_shape = image_shape[1:]
        if values.shape != values_shape:
            return (
                f"values must have shape {tuple(values_shape)} for these "
                f"coordinates and image, got {tuple(values.shape)}"
            )
        if not image.is_contiguous():
            return _Unsupported(
                "the Mojo insertion needs a contiguous image (values are added "
                "in place)",
                key="noncontiguous-image",
                fix="Insert into a contiguous image (e.g. allocate it with "
                "torch.zeros) to use the kernels.",
            )
        if weights is not None:
            if weights.device != device:
                return "weights and image must be on the same device"
            if weights.shape != spatial_shape:
                return (
                    f"weights must have the image's spatial shape "
                    f"{tuple(spatial_shape)}, got {tuple(weights.shape)}"
                )
            if weights.dtype != torch.float32 or not weights.is_contiguous():
                return _Unsupported(
                    "the Mojo insertion needs contiguous float32 weights",
                    key="weights",
                    fix="Pass weights allocated as a contiguous float32 tensor "
                    "to use the kernels.",
                )
            if weights.is_neg():
                return "the weights are a lazy negative view"
        # An in-place update of a leaf that requires grad is an error. Autograd
        # would only notice after the kernel has run (and modified the leaf);
        # torch's index_put_ refuses before touching it.
        if (image.requires_grad and image.is_leaf) or (
            weights is not None and weights.requires_grad and weights.is_leaf
        ):
            if torch.is_grad_enabled():
                return "the image or the weights is a leaf that requires grad"
    # GPU scatters accumulate with atomic adds, in whatever order the threads
    # get there: the low bits differ from run to run. (The CPU scatter is
    # deterministic: samples are bucketed into slabs that are processed in a
    # fixed order.) torch's index_put_ switches to a deterministic algorithm
    # under this flag, and its grid_sample backward raises.
    if device_type != "cpu" and torch.are_deterministic_algorithms_enabled():
        fix = (
            "Turn torch.use_deterministic_algorithms off around these calls to "
            "use the kernels, or keep the tensors on the CPU, where the Mojo "
            "kernels are deterministic."
        )
        if op == "insert":
            return _Unsupported(
                "torch.use_deterministic_algorithms(True) is set and the Mojo "
                "GPU insertion is not deterministic",
                key="deterministic-insert",
                fix=fix,
            )
        if image.requires_grad and torch.is_grad_enabled():
            return _Unsupported(
                "torch.use_deterministic_algorithms(True) is set and the Mojo "
                "GPU image gradient of a sample is not deterministic",
                key="deterministic-sample",
                fix=fix,
            )
    return None


def should_use_mojo(
    op: str,
    image: torch.Tensor,
    coordinates: torch.Tensor,
    interpolation: str,
    values: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    *,
    ndim: int,
) -> bool:
    """Decide whether this ``ndim``-D ``op`` (``"sample"`` / ``"insert"``) runs on Mojo.

    Honours `torch_image_interpolation.backend.get_backend`: ``"reference"``
    never, ``"auto"`` when supported and available, ``"mojo"`` always -- raising
    `RuntimeError` with the reason if that is impossible. When ``"auto"``
    falls back for want of the kernels, or at a performance cliff, a
    ``MojoFallbackWarning`` says why, once per process and reason.
    """
    if get_backend() == "reference":
        return False
    return accept_or_report(
        _unsupported_reason(
            op, ndim, image, coordinates, interpolation, values, weights
        )
    )


def accept_or_report(unsupported: _Unsupported | None) -> bool:
    """True if a call is supported (None); else raise or warn, by backend.

    ``"mojo"`` raises with the reason. ``"auto"`` reports what it loses, if that
    is worth a warning, and returns False: torch runs the call.
    """
    if unsupported is None:
        return True
    if get_backend() == "mojo":
        raise RuntimeError(f"backend 'mojo' requested but {unsupported.reason}")
    if unsupported.kind is not None:
        report_fallback(unsupported.kind)
    elif unsupported.key is not None:
        report_slow_call(PACKAGE, unsupported.key, unsupported.reason, unsupported.fix)
    return False


def _flatten_coordinates(
    coordinates: torch.Tensor, ndim: int
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """(..., ndim) [or (...) for 1D] -> float32 (n, ndim), batch shape.

    Any strides: the kernels read the coordinates in place. ``reshape`` is a
    view whenever the layout allows (e.g. the ``(h, w, 2)`` permute of a
    stacked ``(2, h, w)`` grid), and a copy otherwise. Plain ``reshape`` rather
    than ``einops.pack``: pack concatenates and so always copies, which on MPS
    costs a full command-buffer round trip per call.
    No-op conversions are skipped outright: the host path of a launch is a
    string of ~1us dispatcher calls, and every one of them shows.
    """
    if ndim == 1:
        batch_shape = tuple(coordinates.shape)
        coords = coordinates.reshape(-1, 1)
    else:
        batch_shape = tuple(coordinates.shape[:-1])
        coords = coordinates if coordinates.ndim == 2 else coordinates.reshape(-1, ndim)
    if coords.dtype is not torch.float32:
        coords = coords.to(torch.float32)
    return resolved(coords), batch_shape


def sample_image(
    image: torch.Tensor,
    coordinates: torch.Tensor,
    ndim: int,
    interpolation: str,
) -> torch.Tensor:
    """Sample ``image`` (``(*spatial)`` or ``(c, *spatial)``) at ``coordinates``.

    Returns ``(...)`` for a single-channel image, ``(..., c)`` otherwise, in the
    image's dtype -- the same contract as the public ``sample_image_*d``.

    The kernel writes its ``(n, c)`` block straight into a tensor of that final
    shape, and the image and coordinates are read as they lie -- any strides,
    complex as interleaved float pairs -- so nothing is copied on the way in
    and no views are created on the way out. Only an image whose voxels are
    all apart in memory is copied (``_ops.pack_sparse``), and on CUDA a
    channels-last one that is sampled bicubically (``_ops.pack_for_bicubic``).
    """
    coords, batch_shape = _flatten_coordinates(coordinates, ndim)
    code = _INTERP_CODES["sample", ndim][interpolation]
    if not image.is_contiguous():
        image = _ops.pack_sparse(image)
        if not image.requires_grad:
            # the backward pass, if any, gathers too: one copy serves both. With an
            # image gradient only `sample_forward` copies, and the backward pass
            # reads and writes in the image's own layout.
            image = _ops.pack_for_bicubic(image, coords.shape[0], ndim, code)
    out_shape = (
        (*batch_shape, image.shape[0]) if image.ndim == ndim + 1 else batch_shape
    )
    if torch.is_grad_enabled() and (image.requires_grad or coords.requires_grad):
        return SampleFunction.apply(image, coords, ndim, code, out_shape)
    return _ops.sample_forward(image, coords, ndim, code, out_shape)


def insert_into_image(
    values: torch.Tensor,
    coordinates: torch.Tensor,
    image: torch.Tensor,
    weights: torch.Tensor | None,
    ndim: int,
    interpolation: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add ``values`` into ``image`` at ``coordinates`` (in place); track ``weights``.

    Same contract as the public ``insert_into_image_*d``: returns the updated
    image (single- or multi-channel, as given) and the float32 weights image.
    """
    is_multichannel = image.ndim == ndim + 1
    if weights is None:
        weights = torch.zeros(
            image.shape[-ndim:], dtype=torch.float32, device=image.device
        )

    c = image.shape[0] if is_multichannel else 1
    values_r = resolved(values.reshape(-1, c))  # (n, c), image dtype, any strides
    coords, _ = _flatten_coordinates(coordinates, ndim)
    code = _INTERP_CODES["insert", ndim][interpolation]

    # What autograd has to track, as on the torch path: the image depends on
    # itself and the values, the weights on themselves, and both on the
    # coordinates -- except for `nearest`, which rounds them (no gradient: they
    # are detached so that `coordinates.grad` stays None rather than zeros).
    grad_enabled = torch.is_grad_enabled()
    if code == _NEAREST:
        coords_tracked = False
        if coords.requires_grad:
            coords = coords.detach()
    else:
        coords_tracked = grad_enabled and coords.requires_grad
    image_tracked = coords_tracked or (
        grad_enabled and (image.requires_grad or values_r.requires_grad)
    )
    weights_tracked = coords_tracked or (grad_enabled and weights.requires_grad)

    if not (image_tracked or weights_tracked):
        _ops.insert_forward(values_r, coords, image, weights, ndim, code)
        # The kernel wrote through raw pointers, which autograd cannot see: tell
        # it, as the torch path's index_put_ does. Otherwise a graph that saved
        # `image` (or `weights`) before this call would backpropagate through
        # the modified values without the usual "modified by an inplace
        # operation" error.
        torch.autograd.graph.increment_version((image, weights))
        return image, weights
    if not weights_tracked:
        # one launch; the weights are updated on the side and stay out of the
        # graph (returned as they came in: `requires_grad` False)
        image = InsertImageFunction.apply(image, values_r, coords, weights, ndim, code)
        return image, weights
    if not image_tracked:
        _ops.insert_forward(values_r, coords, image, None, ndim, code)
        torch.autograd.graph.increment_version(image)
        weights = InsertWeightsFunction.apply(weights, coords, ndim, code)
        return image, weights
    if not (image._is_view() or weights._is_view()):
        image, weights = InsertFunction.apply(
            image, weights, values_r, coords, ndim, code
        )
        return image, weights
    # an in-place Function on a view may return that one tensor only: update the
    # image and the weights with separate Functions (two kernel launches)
    image = InsertImageFunction.apply(image, values_r, coords, None, ndim, code)
    weights = InsertWeightsFunction.apply(weights, coords, ndim, code)
    return image, weights
