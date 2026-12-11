"""3D central-line backend: 3D volume <-> 1D central lines.

A central line is the degenerate central slice with its in-plane (y) axis
collapsed to the single DC row: a 1D rfft node sampled along a direction on the
sphere. The 2D image-plane shift and Ewald curvature do not apply; only the 3D
(volume-frame) shift is honoured (the design's per-node ``u . t`` phase ramp).

The ``run_*`` ops validate inputs, build device buffers and dispatch to the CPU
or GPU Mojo kernel; ``ExtractLines3D`` / ``InsertLines3D`` wire them into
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
    symmetrise_hermitian_planes,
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
    prep_directions_3d,
    prep_shifts_3d,
    real_buffer,
    resolve_line_length,
    validate_lines,
    validate_reconstruction,
    validate_volume_shape,
)


def run_extract_lines_3d(
    reconstruction: torch.Tensor,
    directions: torch.Tensor,
    output_length: int | None,
    fftfreq_max: float | None,
    interpolation: str,
    shifts_3d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract 1D central lines from an rfft volume (CPU or GPU per device).

    ``directions`` are zyx unit vectors ``(bv_dir, bp, 3)`` (broadcastable).
    Returns complex ``(bv, bp, w)`` lines (rfft half-line, DC at origin), where
    ``w = output_length // 2 + 1`` (defaults to the volume's rfft half-width).
    """
    device = reconstruction.device
    use_gpu = device.type != "cpu"
    tgt = device if use_gpu else torch.device("cpu")
    reconstruction, bv, sidelength, _sh = validate_reconstruction(reconstruction)
    dir_t, _bv_dir, bp = prep_directions_3d(directions, bv, tgt)
    shifts_3d_t, has_shifts_3d = prep_shifts_3d(shifts_3d, bv, bp, tgt)

    line_sidelength = output_line_length(output_length, sidelength)
    line_half = line_sidelength // 2 + 1

    radius = radius_cutoff(fftfreq_max, line_sidelength)
    params = KernelParams(
        oversampling=sampling_scale(sidelength, line_sidelength),
        radius_cutoff_sq=float(radius * radius),
        has_shifts_2d=0,
        has_weights=0,
        friedel_double=0,
        skip_redundant=0,
        interp=interp_code(interpolation),
        ewald_curvature=0.0,
        has_shifts_3d=int(has_shifts_3d),
        num_threads=torch.get_num_threads(),
        line_length=line_sidelength,
    )
    line_r = torch.zeros(bv, bp, line_half, 2, dtype=torch.float32, device=tgt)
    rec_r = complex_buffer(reconstruction, tgt)
    bufs = (rec_r, dir_t, shifts_3d_t, line_r)
    if use_gpu:
        addrs = prepare_launch(device, bufs)
        gpu_kernels().extract_central_lines_rfft_3d_gpu(
            device_session(device), bufs, params, addrs
        )
    else:
        cpu_kernels().extract_central_lines_rfft_3d(bufs, params)
    return torch.view_as_complex(line_r)


def run_insert_lines_3d(
    lines: torch.Tensor,
    directions: torch.Tensor,
    volume_shape: tuple[int, int, int],
    *,
    weights: torch.Tensor | None = None,
    fftfreq_max: float | None = 0.5,
    interpolation: str = "linear",
    friedel_double: bool = False,
    shifts_3d: torch.Tensor | None = None,
    line_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Insert complex ``lines`` ``(bv, bp, w)`` into a 3D rfft volume.

    ``directions`` are zyx unit vectors; ``volume_shape`` is ``(d, sidelength,
    sidelength_half)`` (no batch). ``friedel_double`` also inserts the Hermitian
    counterpart on the kx = 0 and n/2 planes and scales each input sample by
    ``_input_line_scale`` (for reconstruction). Returns ``(volume, weight_volume)``.
    """
    device = lines.device
    use_gpu = device.type != "cpu"
    tgt = device if use_gpu else torch.device("cpu")
    # the kernel reads the weights in the lines' layout
    lines, weights = validate_lines(lines, weights)
    bv, bp, w = lines.shape
    d, sidelength, sidelength_half = volume_shape

    dir_t, _bv_dir, bp_dir = prep_directions_3d(directions, bv, tgt)
    if bp_dir != bp:
        raise ValueError(
            f"directions gives {bp_dir} poses for {bp} lines: lines and directions "
            "must hold one entry per pose"
        )
    shifts_3d_t, has_shifts_3d = prep_shifts_3d(shifts_3d, bv, bp, tgt)

    lines_r = complex_buffer(lines, tgt)
    vol_r = torch.zeros(
        bv, d, sidelength, sidelength_half, 2, dtype=torch.float32, device=tgt
    )
    if weights is not None:
        w_in = real_buffer(weights, tgt)
        wvol = torch.zeros(
            bv, d, sidelength, sidelength_half, dtype=torch.float32, device=tgt
        )
    else:
        # unweighted (every volume-gradient backward): the kernel touches neither
        # the weights nor the weight volume and reads no shape from them
        w_in = wvol = placeholder_buffer(tgt)

    line_sidelength = resolve_line_length(w, line_length)
    radius = radius_cutoff(fftfreq_max, line_sidelength)
    params = KernelParams(
        oversampling=sampling_scale(sidelength, line_sidelength),
        radius_cutoff_sq=float(radius * radius),
        has_shifts_2d=0,
        has_weights=int(weights is not None),
        friedel_double=int(bool(friedel_double)),
        skip_redundant=0,
        interp=interp_code(interpolation),
        ewald_curvature=0.0,
        has_shifts_3d=int(has_shifts_3d),
        num_threads=torch.get_num_threads(),
        gpu_opt=gpu_opt(),
        line_length=line_sidelength,
    )
    bufs = (lines_r, w_in, dir_t, shifts_3d_t, vol_r, wvol)
    if use_gpu:
        addrs = prepare_launch(device, bufs)
        gpu_kernels().insert_central_lines_rfft_3d_gpu(
            device_session(device), bufs, params, addrs
        )
    else:
        cpu_kernels().insert_central_lines_rfft_3d(bufs, params)

    out_vol = torch.view_as_complex(vol_r)
    out_weights = wvol if weights is not None else None
    return out_vol, out_weights


def run_line_3d_pose_grad(
    volume: torch.Tensor,
    directions: torch.Tensor,
    line_pixels: torch.Tensor,
    *,
    fftfreq_max: float | None,
    interpolation: str,
    insert: bool,
    shifts_3d: torch.Tensor | None = None,
    line_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gradients w.r.t. line directions and 3D shifts (pose backward kernel).

    ``volume`` is the field whose spatial gradient is sampled (the ``rec`` for the
    extraction, or the data-volume gradient for the insertion);
    ``line_pixels`` is the per-node cotangent. Returns ``(grad_dir (bv_dir, bp,
    3), grad_shift_3d (bv_shift_3d, bp, 3) or None)`` on the input device.
    """
    device = line_pixels.device
    use_gpu = device.type != "cpu"
    tgt = device if use_gpu else torch.device("cpu")
    if volume.dim() == 3:
        volume = volume.unsqueeze(0)
    bv = volume.shape[0]
    dir_t, bv_dir, bp = prep_directions_3d(directions, bv, tgt)
    shifts_3d_t, has_shifts_3d = prep_shifts_3d(shifts_3d, bv, bp, tgt)
    bv_shift_3d = shifts_3d_t.shape[0]
    if line_pixels.dim() == 2:
        line_pixels = line_pixels.unsqueeze(0)
    line_sidelength = resolve_line_length(line_pixels.shape[2], line_length)

    vol_r = complex_buffer(volume, tgt)
    pix_r = complex_buffer(line_pixels, tgt)
    grad_dir = torch.zeros(bv_dir, bp, 3, dtype=torch.float32, device=tgt)
    grad_shift_3d = torch.zeros(bv_shift_3d, bp, 3, dtype=torch.float32, device=tgt)

    radius = radius_cutoff(fftfreq_max, line_sidelength)
    params = KernelParams(
        oversampling=sampling_scale(volume.shape[-2], line_sidelength),
        radius_cutoff_sq=float(radius * radius),
        has_shifts_2d=0,
        has_weights=0,
        friedel_double=0,
        skip_redundant=0,
        interp=interp_code(interpolation),
        ewald_curvature=0.0,
        has_shifts_3d=int(has_shifts_3d),
        num_threads=torch.get_num_threads(),
        line_length=line_sidelength,
    )
    bufs = (vol_r, dir_t, shifts_3d_t, pix_r, grad_dir, grad_shift_3d)
    if insert:
        fn = (
            gpu_kernels().insert_central_lines_rfft_3d_pose_grad_gpu
            if use_gpu
            else cpu_kernels().insert_central_lines_rfft_3d_pose_grad
        )
    else:
        fn = (
            gpu_kernels().extract_central_lines_rfft_3d_pose_grad_gpu
            if use_gpu
            else cpu_kernels().extract_central_lines_rfft_3d_pose_grad
        )
    if use_gpu:
        addrs = prepare_launch(device, bufs)
        fn(device_session(device), bufs, params, addrs)
    else:
        fn(bufs, params)
    return grad_dir, (grad_shift_3d if has_shifts_3d else None)


def run_line_3d_weight_grad(
    grad_weight_vol: torch.Tensor,
    directions: torch.Tensor,
    line_sidelength: int,
    *,
    fftfreq_max: float | None,
    interpolation: str,
) -> torch.Tensor:
    """Gradient w.r.t. line insertion weights: gather ``grad_weight_vol``.

    Adjoint of the (Hermitian-doubled) line weight splat. Returns real
    ``(bv, bp, w)`` on the input device.
    """
    device = grad_weight_vol.device
    use_gpu = device.type != "cpu"
    tgt = device if use_gpu else torch.device("cpu")
    if grad_weight_vol.dim() == 3:
        grad_weight_vol = grad_weight_vol.unsqueeze(0)
    bv = grad_weight_vol.shape[0]
    dir_t, _bv_dir, bp = prep_directions_3d(directions, bv, tgt)
    line_half = line_sidelength // 2 + 1

    gwvol = real_buffer(grad_weight_vol, tgt)
    grad_weight = torch.zeros(bv, bp, line_half, dtype=torch.float32, device=tgt)
    radius = radius_cutoff(fftfreq_max, line_sidelength)
    params = KernelParams(
        oversampling=sampling_scale(grad_weight_vol.shape[-2], line_sidelength),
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
    bufs = (gwvol, dir_t, grad_weight)
    fn = (
        gpu_kernels().insert_central_lines_rfft_3d_weight_grad_gpu
        if use_gpu
        else cpu_kernels().insert_central_lines_rfft_3d_weight_grad
    )
    if use_gpu:
        addrs = prepare_launch(device, bufs)
        fn(device_session(device), bufs, params, addrs)
    else:
        fn(bufs, params)
    return grad_weight


class ExtractLines3D(torch.autograd.Function):
    """Differentiable 3D->1D central-line extraction.

    Differentiable w.r.t. the ``reconstruction`` (adjoint line scatter), the
    ``directions`` (a per-node 3-vector gradient) and ``shifts_3d`` (phase-ramp
    gradient) -- the latter two via the line pose-gradient kernel.
    """

    @staticmethod
    def forward(
        ctx,
        reconstruction: torch.Tensor,
        directions: torch.Tensor,
        shifts_3d: torch.Tensor | None,
        output_length: int | None,
        fftfreq_max: float | None,
        interpolation: str,
    ) -> torch.Tensor:
        line = run_extract_lines_3d(
            reconstruction,
            directions,
            output_length,
            fftfreq_max,
            interpolation,
            shifts_3d,
        )
        rec4d = reconstruction
        if reconstruction.dim() == 3:
            rec4d = reconstruction.unsqueeze(0)
        ctx.vol_shape = (rec4d.shape[1], rec4d.shape[2], rec4d.shape[3])
        ctx.line_length = (
            rec4d.shape[2] if output_length is None else int(output_length)
        )
        # the backward reads these: saved through autograd, so that modifying one
        # in place before the backward raises rather than giving a wrong gradient
        ctx.save_for_backward(reconstruction, directions, shifts_3d)
        ctx.fftfreq_max = fftfreq_max
        ctx.interpolation = interpolation
        ctx.input_dim = reconstruction.dim()
        return line

    @staticmethod
    @first_order_backward
    def backward(ctx, grad_line: torch.Tensor):
        needs = ctx.needs_input_grad
        reconstruction, directions, shifts_3d = ctx.saved_tensors
        grad_line = grad_line.contiguous()
        grad_rec = None
        if needs[0]:
            # adjoint of the line extraction: scatter grad back into the
            # volume (pure transpose, no Hermitian double-insert).
            grad_rec, _ = run_insert_lines_3d(
                grad_line,
                directions,
                ctx.vol_shape,
                fftfreq_max=ctx.fftfreq_max,
                interpolation=ctx.interpolation,
                friedel_double=False,
                shifts_3d=shifts_3d,
                line_length=ctx.line_length,
            )
            if ctx.input_dim == 3:
                grad_rec = grad_rec[0]

        grad_dir = None
        grad_shift_3d = None
        if needs[1] or needs[2]:
            gd, gs3 = run_line_3d_pose_grad(
                reconstruction,
                directions,
                grad_line,
                fftfreq_max=ctx.fftfreq_max,
                interpolation=ctx.interpolation,
                insert=False,
                shifts_3d=shifts_3d,
                line_length=ctx.line_length,
            )
            if needs[1]:
                grad_dir = reduce_to(gd, directions)
            if needs[2] and shifts_3d is not None and gs3 is not None:
                grad_shift_3d = reduce_to(gs3, shifts_3d)
        return (grad_rec, grad_dir, grad_shift_3d, None, None, None)


class InsertLines3D(torch.autograd.Function):
    """Differentiable 1D->3D central-line insertion (reconstruction).

    Hermitian double-inserts on the volume's kx = 0 and n/2 planes. Differentiable
    w.r.t. the input ``lines`` (adjoint line extraction of the symmetrised volume
    gradient, scaled by each sample's weight), ``weights`` (weight-splat adjoint),
    ``directions`` and ``shifts_3d`` (line pose-gradient kernel).

    ``weights=None`` splats unit weights, so the weight volume is the sampling
    density. An unused output's gradient arrives as ``None`` and its part of the
    backward is skipped (``zero_unused_grads``).

    The weight volume depends on the directions too (the weights are splatted at
    the sample positions), so the direction gradient also gets the pose kernel
    run on the symmetrised weight-volume gradient, with the weights as real line
    values and no shift (the weight splat has no phase ramp).
    """

    @staticmethod
    def forward(
        ctx,
        lines: torch.Tensor,
        weights: torch.Tensor | None,
        directions: torch.Tensor,
        shifts_3d: torch.Tensor | None,
        volume_shape: tuple[int, int, int],
        fftfreq_max: float | None,
        interpolation: str,
        line_length: int | None = None,
    ):
        lines4 = lines.unsqueeze(0) if lines.dim() == 2 else lines
        line_sidelength = resolve_line_length(lines4.shape[2], line_length)
        if weights is None:  # unit weights: the weight volume is the density
            weights = torch.ones(lines.shape, dtype=torch.float32, device=lines.device)
        data_vol, weight_vol = run_insert_lines_3d(
            lines,
            directions,
            rfft_shape(validate_volume_shape(volume_shape)),
            weights=weights,
            fftfreq_max=fftfreq_max,
            interpolation=interpolation,
            friedel_double=True,
            line_length=line_sidelength,
            shifts_3d=shifts_3d,
        )
        ctx.line_sidelength = line_sidelength
        # saved through autograd (see `ExtractLines3D`); `weights` may be the
        # unit weights made above
        ctx.save_for_backward(lines, weights, directions, shifts_3d)
        ctx.fftfreq_max = fftfreq_max
        ctx.interpolation = interpolation
        ctx.input_dim = lines.dim()
        ctx.set_materialize_grads(False)  # unused outputs give None
        return data_vol, weight_vol

    @staticmethod
    @first_order_backward
    def backward(ctx, grad_data: torch.Tensor | None, grad_weight: torch.Tensor | None):
        needs = ctx.needs_input_grad
        lines, weights, directions, shifts_3d = ctx.saved_tensors

        g = None
        if grad_data is not None and (needs[0] or needs[2] or needs[3]):
            g = symmetrise_hermitian_planes(grad_data)

        grad_lines = None
        if needs[0] and g is not None:
            grad_lines = run_extract_lines_3d(
                g,
                directions,
                ctx.line_sidelength,
                ctx.fftfreq_max,
                ctx.interpolation,
                shifts_3d,
            ).clone()
            # adjoint of the insertion's per-sample scale
            grad_lines = grad_lines * input_line_scale(
                ctx.line_sidelength, grad_lines.device
            )
            if ctx.input_dim == 2:
                grad_lines = grad_lines[0]

        grad_weights = None
        if needs[1] and grad_weight is not None:
            gw = run_line_3d_weight_grad(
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
        grad_shift_3d = None
        pose_kwargs = {
            "fftfreq_max": ctx.fftfreq_max,
            "interpolation": ctx.interpolation,
            "insert": True,
            "line_length": ctx.line_sidelength,
        }
        gd = None
        if g is not None and (needs[2] or needs[3]):
            gd, gs3 = run_line_3d_pose_grad(
                g, directions, lines, shifts_3d=shifts_3d, **pose_kwargs
            )
            if needs[3] and shifts_3d is not None and gs3 is not None:
                grad_shift_3d = reduce_to(gs3, shifts_3d)
        if needs[2] and grad_weight is not None:
            # the weight volume's direction dependence: a real field (zero
            # imaginary part) and real line values make the kernel's
            # Re[a conj(b)] pairing the plain product weight * spatial gradient
            gd_weight, _ = run_line_3d_pose_grad(
                symmetrise_hermitian_planes(grad_weight),
                directions,
                weights,
                **pose_kwargs,
            )
            gd = gd_weight if gd is None else gd + gd_weight
        if needs[2] and gd is not None:
            grad_dir = reduce_to(gd, directions)
        grads = (grad_lines, grad_weights, grad_dir, grad_shift_3d)
        inputs = (lines, weights, directions, shifts_3d)
        return (*zero_unused_grads(grads, inputs, needs[:4]), None, None, None, None)
