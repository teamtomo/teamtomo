"""Estimate motion to a deformation field using cross correlation."""

import math
import warnings

import einops
import torch
from scipy.signal import savgol_filter
from torch_fourier_shift import fourier_shift_dft_2d
from torch_grid_utils.patch_grid import patch_grid_lazy

from torch_motion_correction.correct_motion import correct_motion, correct_motion_fast
from torch_motion_correction.deformation_field import (
    DeformationField,
    _control_points_from_samples,
    _subtract_mean_shift,
)
from torch_motion_correction.types import (
    FourierFilterConfig,
    PatchSamplingConfig,
    XCRefinementConfig,
)
from torch_motion_correction.utils import make_filtered_rfft

# Frames cross-correlated at once by estimate_global_motion
_FRAME_BATCH_SIZE = 4


def estimate_global_motion(
    image: torch.Tensor,  # (t, h, w)
    pixel_spacing: float,  # angstroms
    reference_frame: int | None = None,
    fourier_filter: FourierFilterConfig | None = None,
    device: torch.device | None = None,
    verbose: bool = False,
    downsample_factor: int = 1,
    working_pixel_spacing: float | None = None,
    max_iterations: int = 20,
) -> DeformationField:
    """Estimate motion using cross-correlation for the whole image.

    Every frame is first matched against `reference_frame`. The shifts are then
    refined by matching each frame against the sum of all the other frames, aligned
    with the shifts found so far, so that only its own noise counts at low dose. This
    is repeated until no shift changes by more than 0.01 working pixels.

    The frames' cropped rffts are kept on `device`, so that iterating does not read
    and transform the frames again. Together they are about the size of the movie in
    float32 at `working_pixel_spacing`.

    Parameters
    ----------
    image : torch.Tensor
        (t, h, w) array of images to motion correct. May live on a different
        device than `device` (e.g. CPU); frames are transferred lazily.
    pixel_spacing : float
        Pixel spacing in angstroms
    reference_frame : int, optional
        Frame index to cross-correlate the other frames against first. If None, uses
        the middle frame. The returned shifts are zero-mean in y and in x, like those
        of the other estimators, so this frame's shift is not zero in general.
    fourier_filter : FourierFilterConfig, optional
        Fourier-space filtering parameters. Defaults to `FourierFilterConfig()`
        when None.
    device : torch.device, optional
        Device for computation
    verbose : bool
        Whether to print progress information. Default is False.
    downsample_factor : int
        Deprecated: sets `working_pixel_spacing` to `downsample_factor` times
        `pixel_spacing`, with a `FutureWarning`. Passing both raises a
        `ValueError`.
    working_pixel_spacing : float, optional
        Pixel spacing in Angstroms to cross-correlate at. Each frame's rfft is
        cropped to it after masking, which loses nothing below the band-pass cutoff.
        Default `fourier_filter.frequency_range[1] / 4`, so Nyquist is at twice
        the cutoff frequency: the cross-correlation peak spans enough pixels for
        the parabola through it and its neighbors to stay sub-pixel precise. Never
        finer than `pixel_spacing`.
    max_iterations : int
        Maximum number of refinements against the sum of the other frames. Default is
        20; most movies need 2 to 5. With 0, the frames are matched against
        `reference_frame` only.

    Returns
    -------
    DeformationField
        Global deformation field with shape (2, t, 1, 1), one shift per frame.
    """
    if fourier_filter is None:
        fourier_filter = FourierFilterConfig()

    if device is None:
        device = image.device

    t, h, w = image.shape

    # Use middle frame as reference if not specified
    if reference_frame is None:
        reference_frame = t // 2

    if verbose:
        print(
            f"Cross-correlation whole image: using frame {reference_frame} as reference"
        )

    if downsample_factor != 1:
        if working_pixel_spacing is not None:
            raise ValueError(
                "Pass working_pixel_spacing or the deprecated downsample_factor, "
                "not both"
            )
        warnings.warn(
            "downsample_factor is deprecated, use working_pixel_spacing",
            FutureWarning,
            stacklevel=2,
        )
        working_pixel_spacing = pixel_spacing * downsample_factor
    if working_pixel_spacing is None:
        working_pixel_spacing = fourier_filter.frequency_range[1] / 4

    filtered_rfft, spacing, (h_ds, w_ds) = make_filtered_rfft(
        shape=(h, w),
        pixel_spacing=pixel_spacing,
        fourier_filter=fourier_filter,
        working_pixel_spacing=working_pixel_spacing,
        device=device,
    )

    hl, hu = int(0.25 * h), int(0.75 * h)
    wl, wu = int(0.25 * w), int(0.75 * w)

    def _prepare_frame_fft(frame_idx: int) -> torch.Tensor:
        """Normalize, mask, FFT, crop and filter a single frame."""
        frame = image[frame_idx].to(device)  # transfer only this one frame
        frame_std, frame_mean = torch.std_mean(frame[hl:hu, wl:wu])
        return filtered_rfft((frame - frame_mean) / frame_std)

    def _align(frame_ffts: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
        """Undo the frames' (n, 2) yx shifts."""
        return fourier_shift_dft_2d(
            frame_ffts, (h_ds, w_ds), -shifts, rfft=True, fftshifted=False
        )

    def _measure_shifts(
        reference_ffts: torch.Tensor, frame_ffts: torch.Tensor
    ) -> torch.Tensor:
        """(n, 2) yx shifts of frames relative to references, in working pixels."""
        cross_corr = torch.fft.irfftn(
            torch.conj(reference_ffts) * frame_ffts, s=(h_ds, w_ds), dim=(-2, -1)
        )
        # Find peak positions, refined to sub-pixel precision
        peak_y, peak_x = _find_peaks(cross_corr)
        # Convert to shifts (handle wraparound)
        shift_y = torch.where(peak_y <= h_ds // 2, peak_y, peak_y - h_ds)
        shift_x = torch.where(peak_x <= w_ds // 2, peak_x, peak_x - w_ds)
        return torch.stack([shift_y, shift_x], dim=-1)

    fft_batches = [
        torch.stack([_prepare_frame_fft(int(frame_idx)) for frame_idx in batch])
        for batch in torch.arange(t).split(_FRAME_BATCH_SIZE)
    ]
    reference_fft = _prepare_frame_fft(reference_frame)
    shifts = torch.cat([_measure_shifts(reference_fft, ffts) for ffts in fft_batches])

    for iteration in range(max_iterations if t > 1 else 0):
        shift_batches = shifts.split(_FRAME_BATCH_SIZE)
        aligned_sum = torch.zeros_like(reference_fft)
        for ffts, batch_shifts in zip(fft_batches, shift_batches, strict=True):
            aligned_sum += _align(ffts, batch_shifts).sum(dim=0)

        residuals = []
        for ffts, batch_shifts in zip(fft_batches, shift_batches, strict=True):
            aligned_ffts = _align(ffts, batch_shifts)
            residuals.append(_measure_shifts(aligned_sum - aligned_ffts, aligned_ffts))

        # A residual is relative to the mean of the other t - 1 frames. Scaled, it is
        # relative to the mean of all t, which the update leaves in place.
        updates = torch.cat(residuals) * (t - 1) / t
        shifts = shifts + updates
        largest_update = updates.abs().max().item()
        if verbose:
            print(f"Iteration {iteration + 1}: largest update {largest_update:.3f} px")
        if largest_update < 0.01:
            break

    # working pixels to Angstroms, per axis: the crop rounds h and w separately
    shifts = shifts * torch.tensor(spacing, device=device)
    if verbose:
        print(
            f"Estimated shifts range (A): "
            f"y=[{shifts[:, 0].min():.1f}, {shifts[:, 0].max():.1f}], "
            f"x=[{shifts[:, 1].min():.1f}, {shifts[:, 1].max():.1f}]"
        )
    field = DeformationField.from_frame_shifts(
        shifts=shifts, pixel_spacing=1.0, device=device
    )
    return DeformationField(data=_subtract_mean_shift(field.data))


def estimate_motion_cross_correlation_patches(
    image: torch.Tensor,  # (t, h, w)
    pixel_spacing: float,  # angstroms
    patch_sampling: PatchSamplingConfig,
    reference_frame: int | None = None,
    reference_strategy: str = "mean_except_current",
    fourier_filter: FourierFilterConfig | None = None,
    refinement: XCRefinementConfig | None = None,
    initial_deformation_field: DeformationField | None = None,
    device: torch.device | None = None,
    verbose: bool = False,
    working_pixel_spacing: float | None = None,
) -> tuple[DeformationField, torch.Tensor]:
    """Estimate motion using cross-correlation for the patches.

    Parameters
    ----------
    image : torch.Tensor
        (t, h, w) array of images to motion correct. May live on a different device than
        parameter `device` (e.g. CPU). Patches are transferred lazily.
    pixel_spacing : float
        Pixel spacing in angstroms
    patch_sampling : PatchSamplingConfig
        Patch extraction configuration, including patch shape and overlap fraction.
    reference_frame : int, optional
        Frame index to use as reference. If None, uses middle frame.
    reference_strategy : str
        Strategy for reference frame selection:
        - "middle_frame": Use the middle frame as reference for all frames
        - "mean_except_current": Use mean of all frames except current frame
        as reference
    fourier_filter : FourierFilterConfig, optional
        Fourier-space filtering parameters. Defaults to `FourierFilterConfig()`
        when None.
    refinement : XCRefinementConfig, optional
        Post-processing configuration (sub-pixel refinement, temporal smoothing,
        outlier rejection, spatial control points). Defaults to
        `XCRefinementConfig()` when None.
    initial_deformation_field : DeformationField | None
        Optional deformation field to apply to the image before motion estimation.
        If provided, the image will be corrected first, and the newly calculated
        motion will be added to this field (cumulative correction).
        If shape[-2:] == (1, 1), uses `correct_motion_fast`; otherwise uses
        `correct_motion`.
    device : torch.device, optional
        Device for computation
    verbose : bool
        Whether to print progress information. Default is False.
    working_pixel_spacing: float, optional
        Pixel spacing in Angstroms to cross-correlate the patches at, as in
        ``estimate_global_motion``. Default ``fourier_filter.frequency_range[1] / 4``.

    Returns
    -------
    DeformationField
        Estimated deformation field with shape (2, t, gh, gw). Its control points span
        the whole image. Between the outermost patch centers, they follow a spline
        fitted by least squares to the shifts measured at the patch centers, with
        ``refinement.spatial_control_points`` control points, by default about a
        patch apart. Beyond them, the field goes on along y and x with the slope of a
        least-squares line through the shifts, so it does not extrapolate the noise
        in the outermost patches.
    data_patch_positions: torch.Tensor
        (t, gh, gw, 3) patch center positions
    """
    if fourier_filter is None:
        fourier_filter = FourierFilterConfig()
    if refinement is None:
        refinement = XCRefinementConfig()

    # Deconstruct config objects
    # b_factor = fourier_filter.b_factor
    # frequency_range = fourier_filter.frequency_range
    ph, pw = patch_sampling.patch_shape
    step_h, step_w = patch_sampling.patch_step
    temporal_smoothing = refinement.temporal_smoothing
    smoothing_window_size = refinement.smoothing_window_size
    outlier_rejection = refinement.outlier_rejection
    outlier_threshold = refinement.outlier_threshold

    if device is None:
        device = image.device

    t, h, w = image.shape

    # Use middle frame as reference if not specified
    if reference_frame is None:
        reference_frame = t // 2

    hl, hu = int(0.25 * h), int(0.75 * h)
    wl, wu = int(0.25 * w), int(0.75 * w)
    norm_std, norm_mean = torch.std_mean(image[:, hl:hu, wl:wu])
    norm_std = norm_std.to(device)
    norm_mean = norm_mean.to(device)

    if verbose:
        if reference_strategy == "middle_frame":
            print(
                f"Cross-correlation patches: using frame {reference_frame} as reference"
            )
        else:
            print(
                "Cross-correlation patches: using mean of all frames except "
                "current frame as reference"
            )

    # Apply initial deformation field if provided
    if initial_deformation_field is not None:
        initial_deformation_field = initial_deformation_field.to(device)

        # Check if it's a single patch deformation field (last two dims are 1, 1)
        if initial_deformation_field.data.shape[-2:] == (1, 1):
            if verbose:
                print(
                    "Applying single patch deformation field using correct_motion_fast"
                )
            image = correct_motion_fast(
                image=image,
                deformation_field=initial_deformation_field,
                pixel_spacing=pixel_spacing,
                device=device,
                verbose=verbose,
            )
        else:
            if verbose:
                print("Applying full deformation field using correct_motion")
            image = correct_motion(
                image=image,
                deformation_field=initial_deformation_field,
                pixel_spacing=pixel_spacing,
                device=device,
            )

    # Split into patch grid using PatchSamplingConfig
    lazy_patch_grid, data_patch_positions = patch_grid_lazy(
        images=image,
        patch_shape=(1, ph, pw),
        patch_step=(1, step_h, step_w),
        distribute_patches=patch_sampling.distribute_patches,
    )
    gh, gw = data_patch_positions.shape[1:3]
    if verbose:
        print(f"Number of patches per frame: {gh * gw}")

    # Mask, crop and filters (only need to set these up once)
    if working_pixel_spacing is None:
        working_pixel_spacing = fourier_filter.frequency_range[1] / 4
    filtered_rfft, spacing, (ph_ds, pw_ds) = make_filtered_rfft(
        shape=(ph, pw),
        pixel_spacing=pixel_spacing,
        fourier_filter=fourier_filter,
        working_pixel_spacing=working_pixel_spacing,
        device=device,
    )
    # working pixels per full-resolution pixel, (y, x)
    scale_y, scale_x = (s / pixel_spacing for s in spacing)

    # Normalized (t, y, x) positions of the frames and patch centers, where the shifts
    # are measured
    frame_positions = torch.linspace(0, 1, steps=t, device=device)
    patch_y = data_patch_positions[0, :, 0, 1].to(device, torch.float32) / (h - 1)
    patch_x = data_patch_positions[0, 0, :, 2].to(device, torch.float32) / (w - 1)

    # Shifts at the patch centers: zero, or those of the initial deformation field
    if initial_deformation_field is None:
        raw_field = torch.zeros((2, t, gh, gw), device=device)
    else:
        tt, yy, xx = torch.meshgrid(frame_positions, patch_y, patch_x, indexing="ij")
        with torch.no_grad():
            raw_field = initial_deformation_field(torch.stack([tt, yy, xx], dim=-1))
        raw_field = einops.rearrange(raw_field, "t gh gw yx -> yx t gh gw")
        if verbose:
            print(
                "Using existing deformation field as base for cumulative motion "
                "correction"
            )

    # Use local variable for the raw tensor during frame processing
    deformation_field_tensor = raw_field

    def _get_frame_patches(frame_idx: int) -> torch.Tensor:
        """Extract, transfer to device, and normalize one frame's patches."""
        patches = lazy_patch_grid[frame_idx]  # (1, gh, gw, 1, ph, pw), lazy device
        patches = einops.rearrange(patches, "1 gh gw 1 ph pw -> gh gw ph pw")
        patches = patches.to(device)
        return (patches - norm_mean) / norm_std

    # For "mean_except_current", the filtered rfft of the sum of every frame's
    # patches (the patches of the summed frames): filtered_rfft is linear, so the
    # reference is that minus the current frame's
    total_patches_fft = None
    if reference_strategy == "mean_except_current":
        summed, _ = patch_grid_lazy(
            images=image.sum(dim=0, keepdim=True),
            patch_shape=(1, ph, pw),
            patch_step=(1, step_h, step_w),
            distribute_patches=patch_sampling.distribute_patches,
        )
        summed = einops.rearrange(summed[0], "1 gh gw 1 ph pw -> gh gw ph pw")
        total_patches_fft = filtered_rfft(
            (summed.to(device) - t * norm_mean) / norm_std
        )
    elif reference_strategy == "middle_frame":
        ref_patches_fft_middle = filtered_rfft(_get_frame_patches(reference_frame))
    else:
        raise ValueError(f"Unknown reference_strategy: {reference_strategy}")

    # Process each frame individually to manage memory
    for frame_idx in range(t):
        if reference_strategy == "middle_frame" and frame_idx == reference_frame:
            continue  # Reference frame has zero shift

        if verbose:
            print(f"Processing frame {frame_idx}/{t - 1}")

        frame_patches_fft = filtered_rfft(_get_frame_patches(frame_idx))

        if reference_strategy == "middle_frame":
            ref_patches_fft = ref_patches_fft_middle
        else:  # "mean_except_current"
            assert total_patches_fft is not None
            ref_patches_fft = (total_patches_fft - frame_patches_fft) / (t - 1)

        # Vectorized cross-correlation for all patches at once
        cross_corr_fft = torch.conj(ref_patches_fft) * frame_patches_fft
        cross_corr = torch.fft.irfftn(cross_corr_fft, s=(ph_ds, pw_ds))

        # Vectorized sub-pixel peak finding for all patches, (gh*gw,) each
        peak_y, peak_x = _find_peaks(cross_corr.reshape(gh * gw, ph_ds, pw_ds))

        # Convert to shifts (handle wraparound), in full-resolution pixels
        shift_y = torch.where(peak_y <= ph_ds // 2, peak_y, peak_y - ph_ds) * scale_y
        shift_x = torch.where(peak_x <= pw_ds // 2, peak_x, peak_x - pw_ds) * scale_x

        # Reshape back to grid
        shift_y = shift_y.view(gh, gw)
        shift_x = shift_x.view(gh, gw)

        # Apply outlier rejection if enabled
        if outlier_rejection:
            shift_y, shift_x = _apply_outlier_rejection(
                shift_y, shift_x, outlier_threshold, frame_idx, verbose=verbose
            )
        # Add shifts to existing deformation field (cumulative motion correction)
        # Convert pixels to Angstroms
        shift_y = shift_y * pixel_spacing
        shift_x = shift_x * pixel_spacing
        deformation_field_tensor[0, frame_idx, :, :] += shift_y
        deformation_field_tensor[1, frame_idx, :, :] += shift_x

    # Apply temporal smoothing if enabled
    if temporal_smoothing:
        if verbose:
            print(
                f"Applying temporal smoothing with window size {smoothing_window_size}"
            )
        deformation_field_tensor = _apply_temporal_smoothing(
            deformation_field_tensor, smoothing_window_size, device
        )
        if verbose:
            def_min_y = deformation_field_tensor[0].min()
            def_max_y = deformation_field_tensor[0].max()
            def_min_x = deformation_field_tensor[1].min()
            def_max_x = deformation_field_tensor[1].max()
            print(
                f"After temporal smoothing - range: "
                f"y=[{def_min_y:.1f}, {def_max_y:.1f}], "
                f"x=[{def_min_x:.1f}, {def_max_x:.1f}]"
            )

    if verbose:
        def_min_y = deformation_field_tensor[0].min()
        def_max_y = deformation_field_tensor[0].max()
        def_min_x = deformation_field_tensor[1].min()
        def_max_x = deformation_field_tensor[1].max()
        print(
            f"Estimated deformation field range: "
            f"y=[{def_min_y:.1f}, {def_max_y:.1f}], "
            f"x=[{def_min_x:.1f}, {def_max_x:.1f}]"
        )
        print(f"Estimated deformation field shape: {deformation_field_tensor.shape}")

    # The control points span the whole image while the shifts were measured at the
    # patch centers, inside it. The frames are the control points in time.
    n_fit = refinement.spatial_control_points
    if n_fit is None:
        spans = (
            (patch_y[-1] - patch_y[0]) * (h - 1),
            (patch_x[-1] - patch_x[0]) * (w - 1),
        )
        n_fit = (
            _control_points_a_patch_apart(float(spans[0]), ph, gh),
            _control_points_a_patch_apart(float(spans[1]), pw, gw),
        )
    control_points = _control_points_from_samples(
        deformation_field_tensor, positions=(patch_y, patch_x), n_fit=n_fit
    )
    control_points = _subtract_mean_shift(control_points)
    return DeformationField(data=control_points), data_patch_positions


def _control_points_a_patch_apart(span: float, patch_size: int, n_centers: int) -> int:
    """Return how many control points to fit between the outermost patch centers.

    Each patch shift is the motion averaged over the patch, and overlapping patches
    share pixels, so control points closer than a patch would only follow the noise in
    the shifts. Fit as many as fit at least a patch apart, from 2 to ``n_centers``.

    Parameters
    ----------
    span : float
        Distance between the outermost patch centers, in pixels.
    patch_size : int
        Patch size along the same axis, in pixels.
    n_centers : int
        Number of patch centers along the axis.

    Returns
    -------
    int
        Number of control points: as many as patch centers when the patches do
        not overlap.
    """
    n_fit = math.floor(span / patch_size + 1e-6) + 1
    return min(max(n_fit, 2), n_centers)


def _find_peaks(cross_corr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Peak position of each cross-correlation, to sub-pixel precision.

    The whole-pixel maximum is refined with a Gaussian through it and its two
    neighbors, separately in y and in x: a parabola through their logarithms. A
    band-limited correlation peak is closer to a Gaussian than to a parabola, so
    this has less bias than a parabola through the values themselves, which is
    used where a neighbor is not positive.

    The cross-correlations come straight from an inverse FFT, so they are
    periodic: zero shift is at index 0 and a shift of -1 at the last index. The
    parabolic refinement therefore takes the peak's neighbors with wraparound,
    so that the small shifts that sit at the array edges are refined too.

    Parameters
    ----------
    cross_corr : torch.Tensor
        (n, h, w) cross-correlations.

    Returns
    -------
    peak_y: torch.Tensor
        (n,) peak rows, in [-0.5, h - 0.5).
    peak_x: torch.Tensor
        (n,) peak columns, in [-0.5, w - 0.5).
    """
    n, h, w = cross_corr.shape
    peak_indices = torch.argmax(cross_corr.reshape(n, h * w), dim=1)
    y = peak_indices // w
    x = peak_indices % w
    peak_y = y.to(cross_corr.dtype)
    peak_x = x.to(cross_corr.dtype)

    batch = torch.arange(n, device=cross_corr.device)
    center = cross_corr[batch, y, x]

    def offset(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        positive = (before > 0) & (after > 0) & (center > 0)
        tiny = torch.finfo(cross_corr.dtype).tiny
        before = torch.where(positive, before.clamp(min=tiny).log(), before)
        after = torch.where(positive, after.clamp(min=tiny).log(), after)
        middle = torch.where(positive, center.clamp(min=tiny).log(), center)
        curvature = before - 2 * middle + after
        safe = torch.where(curvature < 0, curvature, torch.ones_like(curvature))
        # the vertex of a parabola through a maximum lies within half a pixel
        vertex = (0.5 * (before - after) / safe).clamp(-0.5, 0.5)
        return torch.where(curvature < 0, vertex, torch.zeros_like(vertex))

    peak_y = peak_y + offset(
        cross_corr[batch, (y - 1) % h, x], cross_corr[batch, (y + 1) % h, x]
    )
    peak_x = peak_x + offset(
        cross_corr[batch, y, (x - 1) % w], cross_corr[batch, y, (x + 1) % w]
    )
    return peak_y, peak_x


def _apply_temporal_smoothing(
    deformation_field: torch.Tensor, window_size: int, device: torch.device
) -> torch.Tensor:
    """Apply temporal smoothing to deformation field across frames for each patch.

    Parameters
    ----------
    deformation_field : torch.Tensor
        Deformation field (2, t, gh, gw)
    window_size : int
        Window size for smoothing (must be odd)
    device : torch.device
        Device for computation

    Returns
    -------
    smoothed_deformation_field: torch.Tensor
        Smoothed deformation field (2, t, gh, gw)
    """
    if window_size % 2 == 0:
        window_size += 1  # Ensure odd window size

    # Ensure window size doesn't exceed number of frames
    t = deformation_field.shape[1]
    window_size = min(window_size, t)

    if window_size < 3:
        return deformation_field  # No smoothing for very small windows

    # Savitzky-Golay smoothing of each patch's shifts over time, in one call
    smoothed = savgol_filter(
        deformation_field.detach().cpu().numpy(), window_size, 1, axis=1
    )
    return torch.from_numpy(smoothed).to(device=device, dtype=deformation_field.dtype)


def _apply_outlier_rejection(
    shift_y: torch.Tensor,  # (gh, gw) y shifts
    shift_x: torch.Tensor,  # (gh, gw) x shifts
    outlier_threshold: float,  # robust standard deviations from median
    frame_idx: int,  # For logging
    verbose: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply outlier rejection to patch shifts using a robust spread about the median.

    The spread is 1.4826 times the median absolute deviation, which estimates the
    standard deviation for normally distributed shifts. Unlike the standard
    deviation it is barely moved by the outliers themselves, so it still finds a
    lone outlier in a small patch grid. A patch within one pixel of the median is
    never an outlier: when most patches agree exactly, as integer peaks often do
    without sub-pixel refinement, the spread is zero.

    If either X or Y shift for a patch is an outlier, both X and Y shifts
    for that patch are replaced with the mean of valid patches.

    Parameters
    ----------
    shift_y : torch.Tensor
        Y shifts in pixels for all patches in the frame (gh, gw)
    shift_x : torch.Tensor
        X shifts in pixels for all patches in the frame (gh, gw)
    outlier_threshold : float
        Threshold in robust standard deviations from the median for outlier
        detection
    frame_idx : int
        Frame index for logging purposes
    verbose : bool
        Whether to print outlier counts. Default is False.

    Returns
    -------
    corrected_shift_y: torch.Tensor
        Y shifts with outliers replaced by mean (gh, gw)
    corrected_shift_x: torch.Tensor
        X shifts with outliers replaced by mean (gh, gw)
    """
    # Flatten for easier processing
    shift_y_flat = shift_y.flatten()
    shift_x_flat = shift_x.flatten()

    # Interpolated medians, so two patches that disagree are judged symmetrically
    median_y = _median(shift_y_flat)
    median_x = _median(shift_x_flat)
    deviation_y = torch.abs(shift_y_flat - median_y)
    deviation_x = torch.abs(shift_x_flat - median_x)
    spread_y = 1.4826 * _median(deviation_y)
    spread_x = 1.4826 * _median(deviation_x)

    # Identify outliers in either direction
    outliers_y = (deviation_y > outlier_threshold * spread_y) & (deviation_y > 1.0)
    outliers_x = (deviation_x > outlier_threshold * spread_x) & (deviation_x > 1.0)

    # If either X or Y is an outlier, mark the entire patch as outlier
    outliers_combined = outliers_y | outliers_x

    if verbose and outliers_combined.any():
        print(
            f"Frame {frame_idx}: Found {int(outliers_y.sum())} Y outliers, "
            f"{int(outliers_x.sum())} X outliers, {int(outliers_combined.sum())} "
            f"patches rejected (either X or Y outlier) out of "
            f"{shift_y_flat.numel()} patches"
        )

    # Replace both X and Y of an outlier patch with the means of the valid patches
    # (the medians if none is valid); masked sums keep this on the device, without
    # waiting for the outlier count
    valid = (~outliers_combined).to(shift_y_flat.dtype)
    n_valid = valid.sum()
    mean_y = torch.where(
        n_valid > 0, (shift_y_flat * valid).sum() / n_valid.clamp(min=1), median_y
    )
    mean_x = torch.where(
        n_valid > 0, (shift_x_flat * valid).sum() / n_valid.clamp(min=1), median_x
    )
    corrected_shift_y = torch.where(outliers_combined, mean_y, shift_y_flat)
    corrected_shift_x = torch.where(outliers_combined, mean_x, shift_x_flat)
    return corrected_shift_y.view(shift_y.shape), corrected_shift_x.view(shift_x.shape)


def _median(values: torch.Tensor) -> torch.Tensor:
    """Median of a 1D tensor, the mean of the middle two for an even length.

    As ``torch.quantile(values, 0.5)``, without its check for NaNs, which waits
    for the device.
    """
    ordered = torch.sort(values).values
    n = values.numel()
    return (ordered[(n - 1) // 2] + ordered[n // 2]) / 2
