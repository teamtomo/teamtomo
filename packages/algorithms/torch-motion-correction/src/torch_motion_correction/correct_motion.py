"""Correct movie motion using a deformation field."""

from typing import Literal

import einops
import torch
import torch.nn.functional as F
from torch_fourier_shift import fourier_shift_dft_2d
from torch_grid_utils import coordinate_grid
from torch_image_interpolation import apply_deformation_field, sample_image_2d

from torch_motion_correction.deformation_field import (
    DeformationField,
    _spline_basis_1d,
)


def correct_motion(
    image: torch.Tensor,  # (t, h, w)
    deformation_field: DeformationField,
    pixel_spacing: float,
    grad: bool = False,
    device: torch.device = None,
) -> torch.Tensor:
    """Correct movie motion using a deformation field.

    Pixel ``(y, x)`` of corrected frame ``i`` is frame ``i`` sampled (bicubic,
    zero outside the frame) at ``(y, x)`` plus the field's shift there at the
    frame's time, ``i / (t - 1)``, in pixels. The field is evaluated exactly at
    every pixel, as :func:`correct_motion_slow` does, by
    :func:`torch_image_interpolation.apply_deformation_field`, which runs a
    single fused Mojo kernel on the CPU and the GPU where it can.

    Up to torch-motion-correction 0.6 the field was evaluated on a grid of
    ``10 nh x 10 nw`` points and upsampled to the pixels with bicubic
    interpolation. That approximation was off by up to a few tenths of a pixel
    where the field bends sharply, so corrected frames now differ from those of
    earlier versions by up to that much motion.

    Parameters
    ----------
    image: torch.Tensor
        (t, h, w) array of images to motion correct. May reside on different device than
        specified compute 'device' (e.g. large super-res movie stored on CPU), in
        which case the frames are moved to ``device`` one at a time.
    deformation_field: DeformationField
        Spatiotemporal deformation field with shape (2, nt, nh, nw) in Angstroms.
        The ``grid_type`` attribute of the
        :class:`~torch_motion_correction.types.DeformationField` controls the
        interpolation method.
    pixel_spacing: float
        Pixel spacing in Angstroms
    grad: bool
        Whether to enable gradients. Default is False. When True, the frames are
        returned on ``device`` and keep their autograd history (the correction
        then runs frame by frame in torch).
    device: torch.device, optional
        Device for computation. Default is None, which uses the device of the input
        image.

    Returns
    -------
    corrected_frames: torch.Tensor
        (t, h, w) corrected images, on the same device as the input ``image`` (on
        ``device`` when ``grad`` is True).
    """
    if device is None:
        device = image.device

    deformation_field = deformation_field.to(device)
    t = image.shape[0]
    spline: Literal["catmull_rom", "bspline"] = (
        "bspline" if deformation_field.grid_type == "bspline" else "catmull_rom"
    )

    if grad:
        with torch.enable_grad():
            shifts = _frame_control_points(deformation_field, t) / pixel_spacing
            return apply_deformation_field(image.to(device), shifts, spline=spline)

    with torch.no_grad():
        shifts = _frame_control_points(deformation_field, t) / pixel_spacing
        if image.device == torch.empty(0, device=device).device:
            return apply_deformation_field(image, shifts, spline=spline)
        corrected_frames = torch.empty_like(image)
        for frame_idx in range(t):
            corrected_frames[frame_idx] = apply_deformation_field(
                image[frame_idx].to(device), shifts[frame_idx], spline=spline
            ).to(image.device)
    return corrected_frames  # (t, h, w), on image.device


def _frame_control_points(
    deformation_field: DeformationField, n_frames: int
) -> torch.Tensor:
    """The field's spatial control points at each frame's time, in Angstroms.

    The spline is linear in its control points, so contracting the time axis at
    a frame's time ``i / (n_frames - 1)`` first leaves the ``(2, nh, nw)``
    control points of that frame's spatial spline. Keeps the autograd history of
    the field's parameters.

    Returns
    -------
    torch.Tensor
        (n_frames, 2, nh, nw) control points.
    """
    data = next(iter(deformation_field.parameters()))  # (2, nt, nh, nw)
    frame_t = torch.linspace(0, 1, steps=n_frames, device=data.device)
    weights = _spline_basis_1d(
        data.shape[1], frame_t.to(data.dtype), deformation_field.grid_type
    )  # (n_frames, nt)
    return torch.einsum("ft,cthw->fchw", weights, data)


def _correct_frame(
    frame: torch.Tensor,
    pixel_spacing: float,
    frame_deformation_grid: torch.Tensor,  # (yx, h, w)
    pixel_grid: torch.Tensor,
) -> torch.Tensor:
    """Correct a single frame using a deformation grid.

    Parameters
    ----------
    frame: torch.Tensor
        (h, w) frame to correct
    pixel_spacing: float
        Pixel spacing in Angstroms
    frame_deformation_grid: torch.Tensor
        (yx, h, w) deformation grid
    pixel_grid: torch.Tensor
        (h, w, 2) yx pixel coordinate grid.

    Returns
    -------
    corrected_frame: torch.Tensor
        (h, w) corrected frame
    """
    pixel_shifts = get_pixel_shifts(
        frame=frame,
        pixel_spacing=pixel_spacing,
        frame_deformation_grid=frame_deformation_grid,
    )  # (h, w, yx)

    # TODO: make sure semantics around deformation field interpolants
    # (i.e. spatiotemporally resolved shifts) are crystal clear
    deformed_pixel_coords = pixel_grid + pixel_shifts

    # sample original image data
    corrected_frame = sample_image_2d(
        image=frame,
        coordinates=deformed_pixel_coords,
        interpolation="bicubic",
    )

    return corrected_frame


def get_pixel_shifts(
    frame: torch.Tensor,
    pixel_spacing: float,
    frame_deformation_grid: torch.Tensor,
) -> torch.Tensor:
    """Get pixel shifts from a deformation grid.

    The grid's corner samples sit on the frame's corner pixels, and the grid is
    upsampled to every pixel with bicubic interpolation.

    Parameters
    ----------
    frame: torch.Tensor
        (h, w) frame to correct
    pixel_spacing: float
        Pixel spacing in Angstroms
    frame_deformation_grid: torch.Tensor
        (yx, h, w) deformation grid

    Returns
    -------
    pixel_shifts: torch.Tensor
        (h, w, yx) pixel shifts
    """
    h, w = frame.shape

    # A regular-grid resize with align_corners=True samples the grid at exactly the
    # positions pixel / (size - 1) * (grid_size - 1), without a per-pixel sampling grid
    shifts_angstroms = F.interpolate(
        einops.rearrange(frame_deformation_grid, "yx h w -> 1 yx h w"),
        size=(h, w),
        mode="bicubic",
        align_corners=True,
    )  # (1, yx, h, w)

    pixel_shifts = shifts_angstroms / pixel_spacing
    # find pixel positions to sample image data at, accounting for deformations
    pixel_shifts = einops.rearrange(pixel_shifts, "1 yx h w -> h w yx")

    return pixel_shifts


def correct_motion_two_grids(
    image: torch.Tensor,  # (t, h, w)
    new_deformation_field: DeformationField,  # optimizable
    base_deformation_field: DeformationField,  # frozen ref
    pixel_spacing: float,
    grad: bool = True,
    device: torch.device = None,
) -> torch.Tensor:
    """Correct movie motion using two deformation fields.

    Parameters
    ----------
    image: torch.Tensor
        (t, h, w) array of images to motion correct
    new_deformation_field: DeformationField
        Optimizable deformation field with gradients, e.g. the new field from
        :meth:`DeformationField.from_initial_field`. With ``grad`` it must already be
        on ``device``, so the gradients reach its parameters.
    base_deformation_field: DeformationField
        Frozen base deformation field.
    pixel_spacing: float
        Pixel spacing in Angstroms
    grad: bool
        Whether to enable gradients. Default is True.
    device: torch.device, optional
        Device for computation. Default is None, which uses the device of the
        input image.

    Returns
    -------
    corrected_frames: torch.Tensor
        (t, h, w) corrected images

    Raises
    ------
    ValueError
        If ``grad`` is True and ``new_deformation_field`` is not on ``device``.
    """
    if device is None:
        device = image.device

    image = image.to(device)
    moved_new_field = new_deformation_field.to(device)
    if grad and moved_new_field is not new_deformation_field:
        raise ValueError(
            "new_deformation_field must be on the compute device "
            f"({device}) for gradients to reach its parameters; it is on "
            f"{new_deformation_field.device}."
        )
    new_deformation_field = moved_new_field
    base_deformation_field = base_deformation_field.to(device)

    t, h, w = image.shape

    # Derive oversampled grid resolution from the deformation field
    _, _nt, nh, nw = new_deformation_field.data.shape
    gh, gw = nh, nw

    normalized_t = torch.linspace(0, 1, steps=t, device=device)

    # Grid depends only on (h, w, device). Compute only once outside per-frame loop.
    pixel_grid = coordinate_grid(
        image_shape=(h, w),
        device=device,
    )  # (h, w, 2) yx coords

    gradient_context = torch.enable_grad() if grad else torch.no_grad()

    with gradient_context:
        corrected_frames = [
            _correct_frame_two_grids(
                frame=frame,
                new_field=new_deformation_field,
                base_field=base_deformation_field,
                frame_t=frame_t,
                grid_shape=(10 * gh, 10 * gw),
                pixel_spacing=pixel_spacing,
                pixel_grid=pixel_grid,
            )
            for frame, frame_t in zip(image, normalized_t)
        ]

    corrected_frames = torch.stack(corrected_frames, dim=0)

    return corrected_frames  # (t, h, w)


def _correct_frame_two_grids(
    frame: torch.Tensor,
    new_field: DeformationField,  # optimizable, gradients preserved
    base_field: DeformationField,  # frozen reference
    frame_t: float,
    grid_shape: tuple[int, int],
    pixel_spacing: float,
    pixel_grid: torch.Tensor,
) -> torch.Tensor:
    """Correct a single frame using two deformation fields.

    Parameters
    ----------
    frame: torch.Tensor
        (h, w) frame to correct
    new_field: DeformationField
        Optimizable deformation field with gradients
    base_field: DeformationField
        Frozen base deformation field
    frame_t: float
        Timepoint to evaluate at [0, 1]
    grid_shape: tuple[int, int]
        (h, w) shape of the grid to evaluate at
    pixel_spacing: float
        Pixel spacing in Angstroms
    pixel_grid: torch.Tensor
        (h, w, 2) yx pixel coordinate grid.

    Returns
    -------
    corrected_frame: torch.Tensor
        (h, w) corrected frame
    """
    h, w = grid_shape

    y = torch.linspace(0, 1, steps=h, device=frame.device)
    x = torch.linspace(0, 1, steps=w, device=frame.device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    yx_grid = einops.rearrange([yy, xx], "yx h w -> (h w) yx")
    tyx_grid = F.pad(yx_grid, (1, 0), value=frame_t)  # (h*w, 3)

    new_shifts = new_field(tyx_grid)  # (h*w, 2) with gradients
    base_shifts = base_field(tyx_grid).detach()  # (h*w, 2) no gradients

    # Combine shifts (addition preserves gradients from new_shifts)
    combined_shifts = new_shifts + base_shifts  # (h*w, 2)

    # Reshape back to spatial grid
    combined_shifts = einops.rearrange(combined_shifts, "(h w) yx -> yx h w", h=h, w=w)

    # Now apply the combined shifts to the frame
    corrected_frame = _correct_frame(
        frame=frame,
        frame_deformation_grid=combined_shifts,
        pixel_spacing=pixel_spacing,
        pixel_grid=pixel_grid,
    )

    return corrected_frame


def correct_motion_slow(
    image: torch.Tensor,
    deformation_field: DeformationField,
    pixel_spacing: float,
    grad: bool = False,
    device: torch.device = None,
) -> torch.Tensor:
    """Correct movie motion using a deformation field evaluated at every pixel.

    Parameters
    ----------
    image: torch.Tensor
        (t, h, w) array of images to motion correct
    deformation_field: DeformationField
        Spatiotemporal deformation field with shape (2, nt, nh, nw) in Angstroms.
    pixel_spacing: float
        Pixel spacing in Angstroms
    grad: bool
        Whether to enable gradients. Default is False.
    device: torch.device, optional
        Device for computation. Default is None, which uses the device of the
        input image.

    Returns
    -------
    corrected_frames: torch.Tensor
        (t, h, w) corrected images
    """
    if device is None:
        device = image.device

    image = image.to(device)
    deformation_field = deformation_field.to(device)

    t, h, w = image.shape
    normalized_t = torch.linspace(0, 1, steps=t, device=image.device)

    # Grid depends only on (h, w, device). Compute only once outside per-frame loop.
    pixel_grid = coordinate_grid(
        image_shape=(h, w),
        device=image.device,
    )  # (h, w, 2) yx coords

    # Use conditional gradient context to save memory
    gradient_context = torch.enable_grad() if grad else torch.no_grad()

    with gradient_context:
        # correct motion in each frame
        corrected_frames = [
            _correct_frame_slow(
                frame=frame,
                deformation_field=deformation_field,
                t=frame_t,
                pixel_grid=pixel_grid,
                pixel_spacing=pixel_spacing,
            )
            for frame, frame_t in zip(image, normalized_t)
        ]
    corrected_frames = torch.stack(corrected_frames, dim=0)
    return corrected_frames if grad else corrected_frames.detach()  # (t, h, w)


def _correct_frame_slow(
    frame: torch.Tensor,
    deformation_field: DeformationField,
    t: float,  # [0, 1]
    pixel_grid: torch.Tensor,
    pixel_spacing: float,
) -> torch.Tensor:
    """Correct a single frame using a deformation field.

    Parameters
    ----------
    frame: torch.Tensor
        (h, w) frame to correct
    deformation_field: DeformationField
        Deformation field with shifts in Angstroms.
    t: float
        Timepoint to evaluate at [0, 1]
    pixel_grid: torch.Tensor
        (h, w, 2) yx pixel coordinate grid.
    pixel_spacing: float
        Pixel spacing in Angstroms

    Returns
    -------
    corrected_frame: torch.Tensor
        (h, w) corrected frame
    """
    # grab frame dimensions
    h, w = frame.shape

    dim_lengths = torch.as_tensor(
        [h - 1, w - 1], device=frame.device, dtype=torch.float32
    )
    normalized_pixel_grid = pixel_grid / dim_lengths

    # add normalized time coordinate to every pixel coordinate
    # (h, w, 2) -> (h, w, 3)
    # yx -> tyx
    tyx = F.pad(normalized_pixel_grid, pad=(1, 0), value=t)

    # evaluate interpolated shifts at every pixel
    shifts_px = deformation_field(tyx) / pixel_spacing

    # find pixel positions to sample image data at, accounting for deformations
    deformed_pixel_coords = pixel_grid + shifts_px

    # sample original image data
    corrected_frame = sample_image_2d(
        image=frame,
        coordinates=deformed_pixel_coords,
        interpolation="bicubic",
    )

    return corrected_frame


def correct_motion_fast(
    image: torch.Tensor,
    deformation_field: DeformationField,
    pixel_spacing: float,
    device: torch.device = None,
    verbose: bool = False,
) -> torch.Tensor:
    """Fast motion correction for single-patch deformation fields using FFT.

    Requires a single-patch deformation field (final two spatial dimensions are
    both 1) and applies FFT-based whole-frame shifts via ``fourier_shift_dft_2d``.
    As in :func:`correct_motion`, the field is evaluated at each frame's time, so
    it may have any number of time points and either grid type.

    Parameters
    ----------
    image: torch.Tensor
        (t, h, w) array of images to motion correct. May reside on a different
        device than ``device`` (e.g. large super-res movie stored on CPU).
    deformation_field: DeformationField
        Deformation field with shape (2, nt, 1, 1) in Angstroms.
    pixel_spacing: float
        Pixel spacing in Angstroms
    device: torch.device, optional
        Device for computation
    verbose: bool
        Whether to print progress information. Default is False.

    Returns
    -------
    corrected_frames: torch.Tensor
        (t, h, w) corrected images, on the same device as the input ``image``.
    """
    if device is None:
        device = image.device

    deformation_field = deformation_field.to(device)

    # Check that deformation field has single patch dimensions
    if deformation_field.data.shape[-2:] != (1, 1):
        raise ValueError(
            f"Expected single patch deformation field with shape (2, nt, 1, 1), "
            f"but got shape {deformation_field.data.shape}. "
            f"Final two dimensions must be (1, 1) for single patch correction."
        )

    t, h, w = image.shape

    # Evaluate the field at each frame's time, as correct_motion does. The control
    # points are the per-frame shifts only for a Catmull-Rom field with nt == t.
    frame_t = torch.linspace(0, 1, steps=t, device=device)
    tyx = F.pad(frame_t[:, None], (0, 2))  # (t, 3)
    with torch.no_grad():
        frame_shifts = deformation_field(tyx)  # (t, 2), Å
    shifts = -frame_shifts / pixel_spacing

    if verbose:
        print(f"Single patch correction: applying shifts to {t} frames")
        print(
            f"Shift range: y=[{shifts[:, 0].min():.2f}, {shifts[:, 0].max():.2f}], "
            f"x=[{shifts[:, 1].min():.2f}, {shifts[:, 1].max():.2f}] pixels"
        )

    corrected_frames = torch.empty((t, h, w), dtype=image.dtype, device=image.device)

    for frame_idx in range(t):
        frame = image[frame_idx].to(device)
        frame_fft = torch.fft.rfftn(frame, dim=(-2, -1))
        shifted_fft = fourier_shift_dft_2d(
            dft=frame_fft,
            image_shape=(h, w),
            shifts=shifts[frame_idx],
            rfft=True,
            fftshifted=False,
        )
        corrected_frame = torch.fft.irfftn(shifted_fft, s=(h, w))
        corrected_frames[frame_idx] = corrected_frame.to(image.device)

    return corrected_frames  # (t, h, w), on image.device
