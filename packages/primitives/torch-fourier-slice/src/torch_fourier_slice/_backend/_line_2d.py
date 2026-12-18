"""2D central-line backend: 2D image <-> 1D central lines.

The graph reads nodes from crop FTs, not volumes.

The ``run_*`` ops validate inputs, build device buffers and dispatch to the CPU
or GPU Mojo kernel; ``ExtractLines2D`` / ``InsertLines2D`` wire them into
autograd.
"""

from __future__ import annotations

import torch
from torch_grid_utils import rfft_shape

from ._common import (
    first_order_backward,
    input_line_scale,
    radius_cutoff,
    reduce_to,
    sampling_scale,
    symmetrise_hermitian_columns,
    zero_unused_grads,
)
from ._device import prepare_launch
from ._loader import cpu_kernels, device_session, gpu_kernels
from ._validation import (
    KernelParams,
    complex_buffer,
    gpu_opt,
    interp_code,
    output_line_length,
    placeholder_buffer,
    prep_directions_2d,
    prep_shifts_2d,
    real_buffer,
    resolve_line_length,
    validate_image_2d,
    validate_image_shape,
    validate_lines,
)


def run_extract_lines_2d(
    image_rfft: torch.Tensor,
    directions: torch.Tensor,
    output_length: int | None,
    fftfreq_max: float | None,
    interpolation: str,
    shifts_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract 1D central lines from 2D rfft images (CPU or GPU per device).

    ``image_rfft`` is ``(bv, h, w)`` (DC at origin, square). ``directions``
    are yx unit vectors ``(bv_dir, bp, 2)``; ``shifts_2d`` optional yx image
    translations ``(bv_shift, bp, 2)``. Returns complex ``(bv, bp, w_out)``.
    """
    device = image_rfft.device
    use_gpu = device.type != "cpu"
    tgt = device if use_gpu else torch.device("cpu")
    image_rfft, bv, h, _w = validate_image_2d(image_rfft)
    dir_t, _bv_dir, bp = prep_directions_2d(directions, bv, tgt)
    shifts_2d_t, has_shifts_2d = prep_shifts_2d(shifts_2d, bv, bp, tgt)

    line_sidelength = output_line_length(output_length, h)
    line_half = line_sidelength // 2 + 1

    radius = radius_cutoff(fftfreq_max, line_sidelength)
    params = KernelParams(
        oversampling=sampling_scale(h, line_sidelength),
        radius_cutoff_sq=float(radius * radius),
        has_shifts_2d=int(has_shifts_2d),
        has_weights=0,
        friedel_double=0,
        skip_redundant=0,
        interp=interp_code(interpolation),
        ewald_curvature=0.0,
        has_shifts_3d=0,
        num_threads=torch.get_num_threads(),
        line_length=line_sidelength,
    )
    line_r = torch.zeros(bv, bp, line_half, 2, dtype=torch.float32, device=tgt)
    img_r = complex_buffer(image_rfft, tgt)
    bufs = (img_r, dir_t, shifts_2d_t, line_r)
    if use_gpu:
        addrs = prepare_launch(device, bufs)
        gpu_kernels().extract_central_lines_rfft_2d_gpu(
            device_session(device), bufs, params, addrs
        )
    else:
        cpu_kernels().extract_central_lines_rfft_2d(bufs, params)
    return torch.view_as_complex(line_r)


def run_insert_lines_2d(
    lines: torch.Tensor,
    directions: torch.Tensor,
    image_shape: tuple[int, int],
    *,
    weights: torch.Tensor | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    friedel_double: bool = False,
    shifts_2d: torch.Tensor | None = None,
    line_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Insert complex ``lines`` ``(bv, bp, w)`` into a 2D rfft image.

    ``image_shape`` is ``(h, w_rfft)`` (no batch). ``shifts_2d`` applies the
    conjugate phase ramp (adjoint of the forward shift). Returns ``(image,
    weight_image)``.
    """
    device = lines.device
    use_gpu = device.type != "cpu"
    tgt = device if use_gpu else torch.device("cpu")
    # the kernel reads the weights in the lines' layout
    lines, weights = validate_lines(lines, weights)
    bv, bp, lw = lines.shape
    h, w_rfft = image_shape

    dir_t, _bv_dir, bp_dir = prep_directions_2d(directions, bv, tgt)
    if bp_dir != bp:
        raise ValueError(
            f"directions gives {bp_dir} poses for {bp} lines: lines and directions "
            "must hold one entry per pose"
        )
    shifts_2d_t, has_shifts_2d = prep_shifts_2d(shifts_2d, bv, bp, tgt)

    lines_r = complex_buffer(lines, tgt)
    vol_r = torch.zeros(bv, h, w_rfft, 2, dtype=torch.float32, device=tgt)
    if weights is not None:
        w_in = real_buffer(weights, tgt)
        wvol = torch.zeros(bv, h, w_rfft, dtype=torch.float32, device=tgt)
    else:
        # unweighted (every image-gradient backward): the kernel touches neither
        # the weights nor the weight image and reads no shape from them
        w_in = wvol = placeholder_buffer(tgt)

    line_sidelength = resolve_line_length(lw, line_length)
    radius = radius_cutoff(fftfreq_max, line_sidelength)
    params = KernelParams(
        oversampling=sampling_scale(h, line_sidelength),
        radius_cutoff_sq=float(radius * radius),
        has_shifts_2d=int(has_shifts_2d),
        has_weights=int(weights is not None),
        friedel_double=int(bool(friedel_double)),
        skip_redundant=0,
        interp=interp_code(interpolation),
        ewald_curvature=0.0,
        has_shifts_3d=0,
        num_threads=torch.get_num_threads(),
        gpu_opt=gpu_opt(),
        line_length=line_sidelength,
    )
    bufs = (lines_r, w_in, dir_t, shifts_2d_t, vol_r, wvol)
    if use_gpu:
        addrs = prepare_launch(device, bufs)
        gpu_kernels().insert_central_lines_rfft_2d_gpu(
            device_session(device), bufs, params, addrs
        )
    else:
        cpu_kernels().insert_central_lines_rfft_2d(bufs, params)

    out_vol = torch.view_as_complex(vol_r)
    out_weights = wvol if weights is not None else None
    return out_vol, out_weights


def run_line_2d_pose_grad(
    image: torch.Tensor,
    directions: torch.Tensor,
    line_pixels: torch.Tensor,
    *,
    fftfreq_max: float | None,
    interpolation: str,
    insert: bool,
    shifts_2d: torch.Tensor | None = None,
    line_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gradient w.r.t. 2D line directions and shifts (pose backward kernel).

    ``image`` is the field whose spatial gradient is sampled (the ``img`` for the
    extraction, or the image-gradient for the insertion); ``line_pixels``
    is the per-node cotangent. Returns ``(grad_dir (bv_dir, bp, 2), grad_shift
    (bv_shift, bp, 2) or None)``.
    """
    device = line_pixels.device
    use_gpu = device.type != "cpu"
    tgt = device if use_gpu else torch.device("cpu")
    if image.dim() == 2:
        image = image.unsqueeze(0)
    bv = image.shape[0]
    dir_t, bv_dir, bp = prep_directions_2d(directions, bv, tgt)
    shifts_2d_t, has_shifts_2d = prep_shifts_2d(shifts_2d, bv, bp, tgt)
    bv_shift_2d = shifts_2d_t.shape[0]
    if line_pixels.dim() == 2:
        line_pixels = line_pixels.unsqueeze(0)
    line_sidelength = resolve_line_length(line_pixels.shape[2], line_length)

    img_r = complex_buffer(image, tgt)
    pix_r = complex_buffer(line_pixels, tgt)
    grad_dir = torch.zeros(bv_dir, bp, 2, dtype=torch.float32, device=tgt)
    grad_shift = torch.zeros(bv_shift_2d, bp, 2, dtype=torch.float32, device=tgt)

    radius = radius_cutoff(fftfreq_max, line_sidelength)
    params = KernelParams(
        oversampling=sampling_scale(image.shape[-2], line_sidelength),
        radius_cutoff_sq=float(radius * radius),
        has_shifts_2d=int(has_shifts_2d),
        has_weights=0,
        friedel_double=0,
        skip_redundant=0,
        interp=interp_code(interpolation),
        ewald_curvature=0.0,
        has_shifts_3d=0,
        num_threads=torch.get_num_threads(),
        line_length=line_sidelength,
    )
    bufs = (img_r, dir_t, shifts_2d_t, pix_r, grad_dir, grad_shift)
    if insert:
        fn = (
            gpu_kernels().insert_central_lines_rfft_2d_pose_grad_gpu
            if use_gpu
            else cpu_kernels().insert_central_lines_rfft_2d_pose_grad
        )
    else:
        fn = (
            gpu_kernels().extract_central_lines_rfft_2d_pose_grad_gpu
            if use_gpu
            else cpu_kernels().extract_central_lines_rfft_2d_pose_grad
        )
    if use_gpu:
        addrs = prepare_launch(device, bufs)
        fn(device_session(device), bufs, params, addrs)
    else:
        fn(bufs, params)
    return grad_dir, (grad_shift if has_shifts_2d else None)


def run_line_2d_weight_grad(
    grad_weight_img: torch.Tensor,
    directions: torch.Tensor,
    line_sidelength: int,
    *,
    fftfreq_max: float | None,
    interpolation: str,
) -> torch.Tensor:
    """Gradient w.r.t. 2D line insertion weights: gather ``grad_weight_img``.

    Adjoint of the (Hermitian-doubled) line weight splat. Returns real
    ``(bv, bp, w)``.
    """
    device = grad_weight_img.device
    use_gpu = device.type != "cpu"
    tgt = device if use_gpu else torch.device("cpu")
    if grad_weight_img.dim() == 2:
        grad_weight_img = grad_weight_img.unsqueeze(0)
    bv = grad_weight_img.shape[0]
    dir_t, _bv_dir, bp = prep_directions_2d(directions, bv, tgt)
    line_half = line_sidelength // 2 + 1

    gwimg = real_buffer(grad_weight_img, tgt)
    grad_weight = torch.zeros(bv, bp, line_half, dtype=torch.float32, device=tgt)
    radius = radius_cutoff(fftfreq_max, line_sidelength)
    params = KernelParams(
        oversampling=sampling_scale(grad_weight_img.shape[-2], line_sidelength),
        radius_cutoff_sq=float(radius * radius),
        has_shifts_2d=0,
        has_weights=0,
        friedel_double=1,
        skip_redundant=0,
        interp=interp_code(interpolation),
        ewald_curvature=0.0,
        has_shifts_3d=0,
        num_threads=torch.get_num_threads(),
        line_length=line_sidelength,
    )
    bufs = (gwimg, dir_t, grad_weight)
    fn = (
        gpu_kernels().insert_central_lines_rfft_2d_weight_grad_gpu
        if use_gpu
        else cpu_kernels().insert_central_lines_rfft_2d_weight_grad
    )
    if use_gpu:
        addrs = prepare_launch(device, bufs)
        fn(device_session(device), bufs, params, addrs)
    else:
        fn(bufs, params)
    return grad_weight


class ExtractLines2D(torch.autograd.Function):
    """Differentiable 2D->1D central-line extraction.

    Differentiable w.r.t. the ``image_rfft`` (adjoint = 1D->2D line scatter), the
    ``directions`` (a per-node 2-vector gradient) and ``shifts_2d`` (phase ramp).
    """

    @staticmethod
    def forward(
        ctx,
        image_rfft: torch.Tensor,
        directions: torch.Tensor,
        shifts_2d: torch.Tensor | None,
        output_length: int | None,
        fftfreq_max: float | None,
        interpolation: str,
    ) -> torch.Tensor:
        line = run_extract_lines_2d(
            image_rfft,
            directions,
            output_length,
            fftfreq_max,
            interpolation,
            shifts_2d,
        )
        img3 = image_rfft.unsqueeze(0) if image_rfft.dim() == 2 else image_rfft
        ctx.image_shape = (int(img3.shape[-2]), int(img3.shape[-1]))
        ctx.line_length = (
            img3.shape[-2] if output_length is None else int(output_length)
        )
        # the backward reads these: saved through autograd, so that modifying one
        # in place before the backward raises rather than giving a wrong gradient
        ctx.save_for_backward(image_rfft, directions, shifts_2d)
        ctx.fftfreq_max = fftfreq_max
        ctx.interpolation = interpolation
        ctx.input_dim = image_rfft.dim()
        return line

    @staticmethod
    @first_order_backward
    def backward(ctx, grad_line: torch.Tensor):
        needs = ctx.needs_input_grad
        image_rfft, directions, shifts_2d = ctx.saved_tensors
        grad_line = grad_line.contiguous()
        grad_img = None
        if needs[0]:
            grad_img, _ = run_insert_lines_2d(
                grad_line,
                directions,
                ctx.image_shape,
                fftfreq_max=ctx.fftfreq_max,
                interpolation=ctx.interpolation,
                friedel_double=False,
                shifts_2d=shifts_2d,
                line_length=ctx.line_length,
            )
            if ctx.input_dim == 2:
                grad_img = grad_img[0]

        grad_dir = None
        grad_shift = None
        if needs[1] or needs[2]:
            gd, gs = run_line_2d_pose_grad(
                image_rfft,
                directions,
                grad_line,
                fftfreq_max=ctx.fftfreq_max,
                interpolation=ctx.interpolation,
                insert=False,
                shifts_2d=shifts_2d,
                line_length=ctx.line_length,
            )
            if needs[1]:
                grad_dir = reduce_to(gd, directions)
            if needs[2] and shifts_2d is not None and gs is not None:
                grad_shift = reduce_to(gs, shifts_2d)
        return (grad_img, grad_dir, grad_shift, None, None, None)


class InsertLines2D(torch.autograd.Function):
    """Differentiable 1D->2D central-line insertion (Hermitian double-insert).

    Differentiable w.r.t. the input ``lines`` (adjoint 2D line extraction of the
    symmetrised image gradient, scaled by each sample's weight), ``weights``
    (weight-splat adjoint), ``directions`` and ``shifts_2d`` (2D pose-grad kernel).

    ``weights=None`` splats unit weights, so the weight image is the sampling
    density. An unused output's gradient arrives as ``None`` and its part of the
    backward is skipped (``zero_unused_grads``).

    The weight image depends on the directions too (the weights are splatted at
    the sample positions), so the direction gradient also gets the pose kernel
    run on the symmetrised weight-image gradient, with the weights as real line
    values and no shift (the weight splat has no phase ramp).
    """

    @staticmethod
    def forward(
        ctx,
        lines: torch.Tensor,
        weights: torch.Tensor | None,
        directions: torch.Tensor,
        shifts_2d: torch.Tensor | None,
        image_shape: tuple[int, int],
        fftfreq_max: float | None,
        interpolation: str,
        line_length: int | None = None,
    ):
        lines3 = lines.unsqueeze(0) if lines.dim() == 2 else lines
        line_sidelength = resolve_line_length(lines3.shape[2], line_length)
        if weights is None:  # unit weights: the weight image is the density
            weights = torch.ones(lines.shape, dtype=torch.float32, device=lines.device)
        img, wimg = run_insert_lines_2d(
            lines,
            directions,
            rfft_shape(validate_image_shape(image_shape)),
            weights=weights,
            fftfreq_max=fftfreq_max,
            interpolation=interpolation,
            friedel_double=True,
            line_length=line_sidelength,
            shifts_2d=shifts_2d,
        )
        ctx.line_sidelength = line_sidelength
        # saved through autograd (see `ExtractLines2D`); `weights` may be the
        # unit weights made above
        ctx.save_for_backward(lines, weights, directions, shifts_2d)
        ctx.fftfreq_max = fftfreq_max
        ctx.interpolation = interpolation
        ctx.input_dim = lines.dim()
        ctx.set_materialize_grads(False)  # unused outputs give None
        return img, wimg

    @staticmethod
    @first_order_backward
    def backward(ctx, grad_img: torch.Tensor | None, grad_weight: torch.Tensor | None):
        needs = ctx.needs_input_grad
        lines, weights, directions, shifts_2d = ctx.saved_tensors

        g = None
        if grad_img is not None and (needs[0] or needs[2] or needs[3]):
            g = symmetrise_hermitian_columns(grad_img)

        grad_lines = None
        if needs[0] and g is not None:
            grad_lines = run_extract_lines_2d(
                g,
                directions,
                ctx.line_sidelength,
                ctx.fftfreq_max,
                ctx.interpolation,
                shifts_2d,
            ).clone()
            # adjoint of the insertion's per-sample scale
            grad_lines = grad_lines * input_line_scale(
                ctx.line_sidelength, grad_lines.device
            )
            if ctx.input_dim == 2:
                grad_lines = grad_lines[0]

        grad_weights = None
        if needs[1] and grad_weight is not None:
            gw = run_line_2d_weight_grad(
                grad_weight,
                directions,
                ctx.line_sidelength,
                fftfreq_max=ctx.fftfreq_max,
                interpolation=ctx.interpolation,
            )
            if ctx.input_dim == 2:
                gw = gw[0]
            grad_weights = gw.to(device=weights.device, dtype=weights.dtype)

        grad_dir = None
        grad_shift = None
        pose_kwargs = {
            "fftfreq_max": ctx.fftfreq_max,
            "interpolation": ctx.interpolation,
            "insert": True,
            "line_length": ctx.line_sidelength,
        }
        gd = None
        if g is not None and (needs[2] or needs[3]):
            gd, gs = run_line_2d_pose_grad(
                g, directions, lines, shifts_2d=shifts_2d, **pose_kwargs
            )
            if needs[3] and shifts_2d is not None and gs is not None:
                grad_shift = reduce_to(gs, shifts_2d)
        if needs[2] and grad_weight is not None:
            # the weight image's direction dependence: a real field (zero
            # imaginary part) and real line values make the kernel's
            # Re[a conj(b)] pairing the plain product weight * spatial gradient
            gd_weight, _ = run_line_2d_pose_grad(
                symmetrise_hermitian_columns(grad_weight),
                directions,
                weights,
                **pose_kwargs,
            )
            gd = gd_weight if gd is None else gd + gd_weight
        if needs[2] and gd is not None:
            grad_dir = reduce_to(gd, directions)
        grads = (grad_lines, grad_weights, grad_dir, grad_shift)
        inputs = (lines, weights, directions, shifts_2d)
        return (*zero_unused_grads(grads, inputs, needs[:4]), None, None, None, None)
