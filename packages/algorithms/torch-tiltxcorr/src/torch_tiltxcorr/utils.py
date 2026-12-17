"""Image tapering, stretching and cross-correlation helpers."""

import torch
from torch_affine_utils.transforms_2d import R, S, T
from torch_affine_utils import homogenise_coordinates
from torch_grid_utils.shapes_2d import rectangle
from torch_transform_image import affine_transform_image_2d
from torch_fourier_rescale import fourier_rescale_2d


def taper_image_edges(images: torch.Tensor, fraction: float = 0.1) -> torch.Tensor:
    """Apply a soft rectangular taper to each image's outer edge border.

    `fraction` (IMOD's recommended default: 0.1) sets the taper width as a
    fraction of the shorter spatial dimension, used to suppress edge
    artifacts before zero-padding an image for FFT-based cross-correlation.
    The mask is flat (1.0) over the central `1 - fraction` of each spatial
    dimension and cosine-tapers to 0 over the outer `fraction`.
    """
    h, w = images.shape[-2:]
    taper_width = min(h, w) * fraction
    taper_mask_shape = (int(h - taper_width), int(w - taper_width))
    mask = rectangle(
        dimensions=taper_mask_shape,
        image_shape=(h, w),
        smoothing_radius=taper_width / 2,
        device=images.device,
    )
    return images * mask


def apply_stretch_perpendicular_to_tilt_axis(
    image: torch.Tensor,
    tilt_axis_angle: float,
    scale_factor: float,
) -> torch.Tensor:
    """Stretch image(s) perpendicular to the tilt axis, about the image center.

    Parameters
    ----------
    image : torch.Tensor
        `(h, w)` image or `(..., h, w)` batch of images; every image gets the
        same stretch.
    tilt_axis_angle : float
        Tilt axis angle in degrees.
    scale_factor : float
        Stretch factor perpendicular to the tilt axis.

    Returns
    -------
    torch.Tensor
        Stretched image(s), always the same shape as `image`.
    """
    # grab image dimensions and calculate center
    batch_shape = image.shape[:-2]
    h, w = image.shape[-2:]
    device = image.device
    center = torch.tensor((h // 2, w // 2), device=device, dtype=image.dtype)

    # construct transforms
    T0 = T(-1 * center, device=device)  # origin from array [0, 0] to center of image
    R0 = R(
        -1 * tilt_axis_angle, device=device
    )  # rotate coords so tilt axis is aligned along image Y
    S0 = S(
        (1, 1 / scale_factor), device=device
    )  # scale coords in X (perpendicular to tilt axis)
    R1 = R(
        tilt_axis_angle, device=device
    )  # rotate coords to align current Y with tilt axis in image
    T1 = T(center, device=device)  # origin back to [0, 0]

    M = T1 @ R1 @ S0 @ R0 @ T0

    # apply transform
    # affine_transform_image_2d reads leading dimensions as channels and puts
    # them last: a (n, h, w) batch comes back as (h, w, n). Flatten the batch
    # to one channel dimension and move it back to the front explicitly, so
    # the output shape never depends on n (a caller cannot tell (h, w, n)
    # from (n, h, w) by shape when n == h == w).
    if not batch_shape:
        return affine_transform_image_2d(image, matrices=M, interpolation="bicubic")
    stretched = affine_transform_image_2d(
        image.reshape(-1, h, w), matrices=M, interpolation="bicubic"
    )  # (h, w, n)
    return stretched.movedim(-1, 0).reshape(*batch_shape, h, w)


def calculate_cross_correlation(
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """Calculate the 2D cross correlation between images of the same size.

    The position of the maximum relative to the center of the image gives a shift.
    This is the shift that when applied to `b` best aligns it to `a`.
    """
    h, w = a.shape[-2:]
    fta = torch.fft.rfftn(a, dim=(-2, -1))
    ftb = torch.fft.rfftn(b, dim=(-2, -1))
    result = fta * torch.conj(ftb)
    # AreTomo using some like this (filtered FFT-based approach):
    # result = result / torch.sqrt(result.abs() + .0001)
    # result = result * b_envelope(300, a.shape, 10)
    result = torch.fft.irfftn(result, dim=(-2, -1), s=(h, w))
    # move zero shift from [0, 0] to the centre [h // 2, w // 2] that
    # get_shift_from_correlation_image measures from; ifftshift would put it at
    # [(h + 1) // 2, (w + 1) // 2], one pixel off along odd dimensions
    result = torch.fft.fftshift(result, dim=(-2, -1))
    result /= h * w  # normalize the result
    return result


def get_shift_from_correlation_image(
    correlation_image: torch.Tensor,
) -> torch.Tensor:
    """Extract shift from 2D correlation image.

    The shift should be applied to img2 to align with img1.
    Uses Fourier upsampling for sub-voxel accuracy: extracts a region around the
    integer peak, upsamples it using bandwidth-limited Fourier rescaling, and finds
    the peak position in the upsampled image.

    Parameters
    ----------
    correlation_image : torch.Tensor
        2D correlation image

    Returns
    -------
    torch.Tensor
        `(2,)` yx shift vector, in pixels, of the peak relative to the
        image center.
    """
    # fix these values for now to ensure stable behaviour
    patch_size: int = 16
    upsample_size: int = 1024

    dtype, device = correlation_image.dtype, correlation_image.device
    shape = torch.tensor(correlation_image.shape, device=device, dtype=dtype)
    center = torch.div(shape, 2, rounding_mode="floor")

    # Find integer peak location
    flat_idx = torch.argmax(correlation_image)
    peak_coords = torch.tensor(
        torch.unravel_index(flat_idx, correlation_image.shape),
        device=device,
        dtype=dtype,
    )

    half_patch = patch_size // 2

    # Check if we can extract a full patch around the peak
    if torch.any(peak_coords < half_patch) or torch.any(
        peak_coords >= shape - half_patch
    ):
        return peak_coords - center

    # Extract patch around peak
    py, px = peak_coords.int().tolist()
    patch = correlation_image[
        py - half_patch : py + half_patch,
        px - half_patch : px + half_patch,
    ]

    # Upsample using Fourier rescaling
    upsample_factor = upsample_size / patch_size
    upsampled, _ = fourier_rescale_2d(
        image=patch,
        source_spacing=upsample_factor,
        target_spacing=1.0,
    )

    # Find peak in upsampled volume
    up_flat_idx = torch.argmax(upsampled)
    up_peak_coords = torch.tensor(
        torch.unravel_index(up_flat_idx, upsampled.shape),
        device=device,
        dtype=dtype,
    )

    # Convert upsampled peak position back to original coordinates
    up_center = upsample_size / 2
    offset = (up_peak_coords - up_center) / upsample_factor
    subpixel_peak = peak_coords + offset

    return subpixel_peak - center


def transform_shifts_from_stretched_images(
    shift: torch.Tensor,  # (2,)
    tilt_axis_angle: float,
    scale_factor: float,
) -> torch.Tensor:
    """Map a `(2,)` yx shift measured on a stretched image back to the original.

    Applies the same stretch geometry as
    `apply_stretch_perpendicular_to_tilt_axis` (scaling by `1 / scale_factor`
    perpendicular to the tilt axis) to the shift vector.
    """
    device = shift.device

    # to homogenous coordinate vector: (2,) -> (3,)
    shift_yxw = homogenise_coordinates(shift)  # (3,)

    # Compose transforms
    R0 = R(-1 * tilt_axis_angle, device=device)  # (3, 3)
    R1 = R(tilt_axis_angle, device=device)  # (3, 3)
    # S expects (y_scale, x_scale), and we scale x by 1/scale_factor
    S0 = S((1.0, 1.0 / scale_factor), device=device)  # (3, 3)

    # Compose: M = R1 @ S0 @ R0
    M = R1 @ S0 @ R0  # (3, 3)

    transformed_shift = M @ shift_yxw  # (3, 3) @ (3,) = (3,)
    return transformed_shift[:2]


def accumulate_shifts_from_stretched_images(
    pairwise_shifts: torch.Tensor,  # (b, 2)
    tilt_angles: torch.Tensor,  # (b, )
    tilt_axis_angle: float,
) -> torch.Tensor:  # (b, 2)
    """Chain shifts between adjacent tilts into shifts relative to the first image.

    `pairwise_shifts[i]` aligns image `i` to image `i - 1` and is expressed in
    the pixels of image `i`. Relative to image `i - 1`, image `i` is
    foreshortened perpendicular to the tilt axis by
    `cos(tilt_angles[i]) / cos(tilt_angles[i - 1])`, so the shift accumulated up
    to image `i - 1` is foreshortened by the same factor before the pairwise
    shift is added. A plain cumulative sum skips this and leaves an error that
    grows with the size of the shifts.

    Parameters
    ----------
    pairwise_shifts : torch.Tensor
        `(b, 2)` yx shifts between adjacent images, ordered by increasing
        absolute tilt angle. The first entry belongs to the reference image and
        is ignored.
    tilt_angles : torch.Tensor
        `(b, )` tilt angles in degrees, in the same order.
    tilt_axis_angle : float
        Tilt axis angle in degrees.

    Returns
    -------
    shifts : torch.Tensor
        `(b, 2)` yx shifts relative to the first image.
    """
    cosines = torch.cos(torch.deg2rad(tilt_angles))
    shifts = torch.zeros_like(pairwise_shifts)
    for i in range(1, len(shifts)):
        carried_shift = transform_shifts_from_stretched_images(
            shift=shifts[i - 1],
            tilt_axis_angle=tilt_axis_angle,
            scale_factor=float(cosines[i - 1] / cosines[i]),
        )
        shifts[i] = carried_shift + pairwise_shifts[i]
    return shifts
