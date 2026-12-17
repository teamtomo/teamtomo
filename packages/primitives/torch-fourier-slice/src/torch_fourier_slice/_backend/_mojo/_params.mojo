"""`SliceParams` / `LineParams` read from the Python arguments of an entry point.

Shared by the CPU (`fourier_slice_cpu.mojo`) and GPU (`fourier_slice_gpu.mojo`)
entry points, which read their shapes and scalars once, before the hot loops.
"""

from std.python import PythonObject

from _common import (
    LineParams,
    SliceParams,
)


@always_inline
def _extract_slice_3d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> SliceParams:
    """Params for the slice extraction kernel; bufs = (rec, rot, shifts_2d, shifts_3d, proj).
    """
    return SliceParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[2]),
        proj_sidelength=Int(py=bufs[4].shape[2]),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=Int(py=bufs[2].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=Int(py=params_obj.has_weights),
        friedel_double=Int(py=params_obj.friedel_double),
        skip_redundant=Int(py=params_obj.skip_redundant),
        ewald_curvature=Float32(py=params_obj.ewald_curvature),
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[3].shape[0]),
        mag_yy=Float32(py=params_obj.mag_yy),
        mag_yx=Float32(py=params_obj.mag_yx),
        mag_xy=Float32(py=params_obj.mag_xy),
        mag_xx=Float32(py=params_obj.mag_xx),
        mag_scale=Float32(py=params_obj.mag_scale),
        compute_mag_grad=0,
    )


@always_inline
def _slice_3d_grad_params(
    bufs: PythonObject, params_obj: PythonObject, weight_grad: Int
) raises -> SliceParams:
    """Params for the slice pose/weight gradient kernels.

    Pose grad (weight_grad=0): bufs = (vol, rot, shifts_2d, shifts_3d, pixels,
    grad_rot, grad_shift, grad_shift_3d[, grad_mag]), `vol` the rec / grad_rec
    and `pixels` the projection-shaped cotangent; friedel_double=0 (the Python
    layer symmetrises the Hermitian planes). Weight grad (weight_grad=1): bufs =
    (gwvol, rot, grad_weight); friedel_double=1 (adjoint of the reconstruction
    weight splat), no shifts (a weight has no phase).
    params_obj is a `KernelParams` (read by field name; see `_validation.py`).
    """
    if weight_grad != 0:
        return SliceParams(
            bp=Int(py=bufs[1].shape[1]),
            sidelength=Int(py=bufs[0].shape[2]),
            proj_sidelength=Int(py=bufs[2].shape[2]),
            bv_rot=Int(py=bufs[1].shape[0]),
            bv_shift_2d=1,
            oversampling=Float32(py=params_obj.oversampling),
            radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
            has_shifts_2d=0,
            interp=Int(py=params_obj.interp),
            has_weights=0,
            friedel_double=1,
            skip_redundant=0,
            ewald_curvature=Float32(py=params_obj.ewald_curvature),
            has_shifts_3d=0,
            bv_shift_3d=1,
            mag_yy=Float32(py=params_obj.mag_yy),
            mag_yx=Float32(py=params_obj.mag_yx),
            mag_xy=Float32(py=params_obj.mag_xy),
            mag_xx=Float32(py=params_obj.mag_xx),
            mag_scale=Float32(py=params_obj.mag_scale),
            compute_mag_grad=0,
        )
    return SliceParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[2]),
        proj_sidelength=Int(py=bufs[4].shape[2]),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=Int(py=bufs[2].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        skip_redundant=0,
        ewald_curvature=Float32(py=params_obj.ewald_curvature),
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[3].shape[0]),
        mag_yy=Float32(py=params_obj.mag_yy),
        mag_yx=Float32(py=params_obj.mag_yx),
        mag_xy=Float32(py=params_obj.mag_xy),
        mag_xx=Float32(py=params_obj.mag_xx),
        mag_scale=Float32(py=params_obj.mag_scale),
        compute_mag_grad=Int(py=params_obj.compute_mag_grad),
    )


@always_inline
def _line_2d_grad_params(
    bufs: PythonObject, params_obj: PythonObject, weight_grad: Int
) raises -> LineParams:
    """Params for the 2D line pose/weight gradient kernels.

    Pose grad (weight_grad=0): bufs = (img, direction, shifts_2d, line_pixels,
    grad_dir, grad_shift); friedel_double=0 (Python symmetrises the kx=0 column).
    Weight grad (weight_grad=1): bufs = (gwimg, direction, grad_weight);
    friedel_double=1, no shift.
    """
    if weight_grad != 0:
        return LineParams(
            bp=Int(py=bufs[1].shape[1]),
            sidelength=Int(py=bufs[0].shape[1]),
            proj_sidelength=Int(py=params_obj.line_length),
            bv_rot=Int(py=bufs[1].shape[0]),
            bv_shift_2d=1,
            oversampling=Float32(py=params_obj.oversampling),
            radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
            has_shifts_2d=0,
            interp=Int(py=params_obj.interp),
            has_weights=0,
            friedel_double=1,
            has_shifts_3d=0,
            bv_shift_3d=1,
        )
    return LineParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[1]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=Int(py=bufs[2].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        has_shifts_3d=0,
        bv_shift_3d=1,
    )


@always_inline
def _extract_line_2d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> LineParams:
    """Params for the 2D line extraction kernel; bufs = (img, direction, shifts_2d, line).
    """
    return LineParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[1]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=Int(py=bufs[2].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        has_shifts_3d=0,
        bv_shift_3d=1,
    )


@always_inline
def _insert_line_2d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> LineParams:
    """Params for the 2D line scatter; bufs = (lines, weights, direction, shifts_2d, vol, wvol).

    The shapes of `weights` and `wvol` are not read (see `_insert_slice_3d_params`).
    """
    return LineParams(
        bp=Int(py=bufs[0].shape[1]),
        sidelength=Int(py=bufs[4].shape[1]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[2].shape[0]),
        bv_shift_2d=Int(py=bufs[3].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=Int(py=params_obj.has_weights),
        friedel_double=Int(py=params_obj.friedel_double),
        has_shifts_3d=0,
        bv_shift_3d=1,
    )


@always_inline
def _extract_line_3d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> LineParams:
    """Params for the line extraction kernel; bufs = (rec, direction, shifts_3d, line).

    Directions are `(bv_dir, bp, 3)`; `bv_rot` carries the direction broadcast
    batch `bv_dir`.
    """
    return LineParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[2]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=1,  # unused (a line has no image plane)
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=0,
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[2].shape[0]),
    )


@always_inline
def _insert_line_3d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> LineParams:
    """Params for the line scatter kernel; bufs = (lines, weights, direction, shifts_3d, vol, wvol).

    The shapes of `weights` and `wvol` are not read (see `_insert_slice_3d_params`).
    """
    return LineParams(
        bp=Int(py=bufs[0].shape[1]),
        sidelength=Int(py=bufs[4].shape[2]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[2].shape[0]),
        bv_shift_2d=1,  # unused
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=0,
        interp=Int(py=params_obj.interp),
        has_weights=Int(py=params_obj.has_weights),
        friedel_double=Int(py=params_obj.friedel_double),
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[3].shape[0]),
    )


@always_inline
def _line_3d_grad_params(
    bufs: PythonObject, params_obj: PythonObject, weight_grad: Int
) raises -> LineParams:
    """Params for the line pose/weight gradient kernels.

    Pose grad (weight_grad=0): bufs = (vol, direction, shifts_3d, line_pixels,
    grad_dir, grad_shift_3d); friedel_double=0 (the Python layer symmetrises the
    kx=0 plane). Weight grad (weight_grad=1): bufs = (gwvol, direction,
    grad_weight); friedel_double=1 (adjoint of the reconstruction weight splat).
    """
    if weight_grad != 0:
        return LineParams(
            bp=Int(py=bufs[1].shape[1]),
            sidelength=Int(py=bufs[0].shape[2]),
            proj_sidelength=Int(py=params_obj.line_length),
            bv_rot=Int(py=bufs[1].shape[0]),
            bv_shift_2d=1,
            oversampling=Float32(py=params_obj.oversampling),
            radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
            has_shifts_2d=0,
            interp=Int(py=params_obj.interp),
            has_weights=0,
            friedel_double=1,
            has_shifts_3d=0,
            bv_shift_3d=1,
        )
    return LineParams(
        bp=Int(py=bufs[1].shape[1]),
        sidelength=Int(py=bufs[0].shape[2]),
        proj_sidelength=Int(py=params_obj.line_length),
        bv_rot=Int(py=bufs[1].shape[0]),
        bv_shift_2d=1,
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=0,
        interp=Int(py=params_obj.interp),
        has_weights=0,
        friedel_double=0,
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[2].shape[0]),
    )


@always_inline
def _insert_slice_3d_params(
    bufs: PythonObject, params_obj: PythonObject
) raises -> SliceParams:
    """Params for the slice scatter kernel; bufs = (slices, weights, rot, shifts_2d,
    shifts_3d, vol, wvol). The shapes of `weights` and `wvol` are not read: without
    weights the caller passes placeholders for them.
    """
    return SliceParams(
        bp=Int(py=bufs[0].shape[1]),
        sidelength=Int(py=bufs[5].shape[2]),
        proj_sidelength=Int(py=bufs[0].shape[2]),
        bv_rot=Int(py=bufs[2].shape[0]),
        bv_shift_2d=Int(py=bufs[3].shape[0]),
        oversampling=Float32(py=params_obj.oversampling),
        radius_cutoff_sq=Float32(py=params_obj.radius_cutoff_sq),
        has_shifts_2d=Int(py=params_obj.has_shifts_2d),
        interp=Int(py=params_obj.interp),
        has_weights=Int(py=params_obj.has_weights),
        friedel_double=Int(py=params_obj.friedel_double),
        skip_redundant=Int(py=params_obj.skip_redundant),
        ewald_curvature=Float32(py=params_obj.ewald_curvature),
        has_shifts_3d=Int(py=params_obj.has_shifts_3d),
        bv_shift_3d=Int(py=bufs[4].shape[0]),
        mag_yy=Float32(py=params_obj.mag_yy),
        mag_yx=Float32(py=params_obj.mag_yx),
        mag_xy=Float32(py=params_obj.mag_xy),
        mag_xx=Float32(py=params_obj.mag_xx),
        mag_scale=Float32(py=params_obj.mag_scale),
        compute_mag_grad=0,
    )
