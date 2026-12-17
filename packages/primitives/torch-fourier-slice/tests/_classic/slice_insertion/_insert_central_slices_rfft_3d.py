import einops
import torch
from torch_grid_utils import dft_center, fftfreq_to_dft_coordinates, rfft_shape

from .._dft_utils import _in_nyquist_box, _input_pixel_scale
from .._grids import _apply_ewald_curvature, _central_slice_fftfreq_grid


def insert_central_slices_rfft_3d(
    image_rfft: torch.Tensor,  # fftshifted rfft of (..., h, w) 2d image
    volume_shape: tuple[int, int, int],
    rotation_matrices: torch.Tensor,
    fftfreq_max: float | None = None,
    zyx_matrices: bool = False,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,  # in kV
    ewald_flip_sign: bool = False,  # if True, flip the sign of the Ewald curvature
    ewald_px_size: float = 1.0,  # in Angstroms / pixel
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert central slices into an fftshifted rfft.

    If `apply_ewald_curvature` is True, the central slice is bent into a curved
    surface following an Ewald sphere. Wavelength is computed from `ewald_voltage_kv`
    using relativistic electron wavelength formula. If False (default), a flat
    central slice is used.

    Each rotation matrix rotates the slice's frequency coordinates (image frame)
    into the volume frame, a passive rotation: a slice inserted with `R` is that
    of the volume rotated by `R^T`. `backproject_2d_to_3d` takes the active
    rotation `R`.

    Parameters
    ----------
    image_rfft : torch.Tensor
        `(..., h, w // 2 + 1)` rffts of 2D images, fftshifted along the `h` dimension.
        The leading dimensions must match those of `rotation_matrices`.
    volume_shape : tuple[int, int, int]
        `(d, h, w)` shape of the real-space volume to insert into.
    rotation_matrices : torch.Tensor
        `(..., 3, 3)` array of (passive) rotation matrices, one per image,
        defining the orientation of each central slice. Matrices left-multiply
        xyz column vectors unless `zyx_matrices` is `True`.
    fftfreq_max : float | None, optional
        Maximum frequency (cycles per pixel) to insert. If `None` (default), all
        frequencies are inserted.
    zyx_matrices : bool, optional
        Set to `True` if the provided matrices left-multiply zyx column vectors
        instead of xyz column vectors. Default is `False`.
    apply_ewald_curvature : bool, optional
        If `True`, bend the central slice onto an Ewald sphere. If `False`
        (default), use a flat central slice.
    ewald_voltage_kv : float, optional
        Acceleration voltage in kV, used to compute the electron wavelength.
        Default is 300.0.
    ewald_flip_sign : bool, optional
        If `True`, flip the sign of the Ewald curvature (apply the curve in the
        opposite direction). Default is `False`.
    ewald_px_size : float, optional
        Pixel size (Å / pixel). Used to convert between grid units
        (cycles / pixel) and physical spatial frequencies. Default is 1.0.

    Returns
    -------
    dft_3d, weights : tuple[torch.Tensor, torch.Tensor]
        `(d, h, w // 2 + 1)` rfft of the volume (fftshifted along `d` and `h`)
        containing the accumulated, trilinearly-interpolated data, and the
        `(d, h, w // 2 + 1)` accumulated interpolation weights for each voxel.
        Data are not normalised by the weights.
    """
    rotation_matrices = rotation_matrices.to(torch.float32)

    ft_dtype = image_rfft.dtype
    device = image_rfft.device

    # generate grid of DFT sample frequencies for a central slice spanning the xy-plane
    freq_grid = _central_slice_fftfreq_grid(
        volume_shape=volume_shape,
        rfft=True,
        fftshift=True,
        device=device,
    )  # (h, w, 3)

    # Optionally, bend the central slice into a curved surface (Ewald sphere)
    if apply_ewald_curvature:
        freq_grid = _apply_ewald_curvature(
            freq_grid=freq_grid,
            voltage_kv=ewald_voltage_kv,
            flip_sign=ewald_flip_sign,
            px_size=ewald_px_size,
        )

    # get (b, 3, 1) array of zyx coordinates to rotate (up to fftfreq_max)
    if fftfreq_max is not None:
        normed_grid = (
            einops.reduce(freq_grid**2, "h w zyx -> h w", reduction="sum") ** 0.5
        )
        freq_grid_mask = normed_grid <= fftfreq_max
    else:
        freq_grid_mask = torch.ones(
            size=image_rfft.shape[-2:], dtype=torch.bool, device=device
        )

    # count each conjugate pair of the input once: skip the redundant half of the
    # x = 0 column and halve both copies on the Nyquist column
    pixel_scale = _input_pixel_scale(freq_grid, volume_shape[-2:])  # (h, w)
    freq_grid_mask = freq_grid_mask & (pixel_scale > 0)

    valid_coords = freq_grid[freq_grid_mask, ...]  # (b, zyx)
    valid_coords = einops.rearrange(valid_coords, "b zyx -> b zyx 1")

    # get (..., b) array of data at each coordinate from image rffts
    valid_data = image_rfft[..., freq_grid_mask]

    # rotation matrices rotate xyz coordinates, make them rotate zyx coordinates
    # xyz:
    # [a b c] [x]    [ax + by + cz]
    # [d e f] [y]  = [dx + ey + fz]
    # [g h i] [z]    [gx + hy + iz]
    #
    # zyx:
    # [i h g] [z]    [gx + hy + iz]
    # [f e d] [y]  = [dx + ey + fz]
    # [c b a] [x]    [ax + by + cz]
    if not zyx_matrices:
        rotation_matrices = torch.flip(rotation_matrices, dims=(-2, -1))

    # add extra dim to rotation matrices for broadcasting
    rotation_matrices = einops.rearrange(rotation_matrices, "... i j -> ... 1 i j")

    # rotate all valid coordinates by each rotation matrix and remove last dim
    rotated_coordinates = einops.rearrange(
        rotation_matrices @ valid_coords, pattern="... b zyx 1 -> ... b zyx"
    )

    # flip coordinates in redundant half transform and take conjugate value
    conjugate_mask = rotated_coordinates[..., 2] < 0
    rotated_coordinates[conjugate_mask] *= -1
    valid_data[conjugate_mask] = torch.conj(valid_data[conjugate_mask])

    # calculate positions to sample in DFT array from fftfreq coordinates
    rotated_coordinates = fftfreq_to_dft_coordinates(
        rotated_coordinates, image_shape=volume_shape, rfft=True, fftshift=True
    )

    # initialise output volume and volume for keeping track of weights
    dft_3d = torch.zeros(
        size=rfft_shape(volume_shape),
        dtype=ft_dtype,
        device=device,
    )
    weights = torch.zeros_like(
        dft_3d,
        dtype=torch.float32 if ft_dtype == torch.complex64 else torch.float64,
        device=device,
    )

    # insert data into 3D DFT
    dft_3d, weights = _insert_into_3d_dft(
        values=valid_data,
        coordinates=rotated_coordinates,
        image=dft_3d,
        volume_shape=volume_shape,
        weights=weights,
        sample_weights=pixel_scale[freq_grid_mask],
    )
    return dft_3d, weights


def insert_central_slices_rfft_3d_multichannel(
    image_rfft: torch.Tensor,  # fftshifted rfft of (..., c, d, d) 2d image
    volume_shape: tuple[int, int, int],
    rotation_matrices: torch.Tensor,  # (..., 3, 3) dims need to match rfft
    fftfreq_max: float | None = None,
    zyx_matrices: bool = False,
    apply_ewald_curvature: bool = False,
    ewald_voltage_kv: float = 300.0,  # in kV
    ewald_flip_sign: bool = False,  # if True, flip the sign of the Ewald curvature
    ewald_px_size: float = 1.0,  # in Angstroms / pixel
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert central slices into an fftshifted rfft (multichannel version).

    If `apply_ewald_curvature` is True, the central slice is bent into a curved
    surface following an Ewald sphere. Wavelength is computed from `ewald_voltage_kv`
    using relativistic electron wavelength formula. If False (default), a flat
    central slice is used.

    Each rotation matrix rotates the slice's frequency coordinates (image frame)
    into the volume frame, a passive rotation: a slice inserted with `R` is that
    of the volume rotated by `R^T`. `backproject_2d_to_3d` takes the active
    rotation `R`.

    Parameters
    ----------
    image_rfft : torch.Tensor
        `(..., c, h, w // 2 + 1)` multichannel rffts of 2D images, fftshifted
        along the `h` dimension.
        The leading dimensions must match those of `rotation_matrices`.
    volume_shape : tuple[int, int, int]
        `(d, h, w)` shape of the real-space volume to insert into.
    rotation_matrices : torch.Tensor
        `(..., 3, 3)` array of (passive) rotation matrices, one per image,
        defining the orientation of each central slice. Matrices left-multiply
        xyz column vectors unless `zyx_matrices` is `True`.
    fftfreq_max : float | None, optional
        Maximum frequency (cycles per pixel) to insert. If `None` (default), all
        frequencies are inserted.
    zyx_matrices : bool, optional
        Set to `True` if the provided matrices left-multiply zyx column vectors
        instead of xyz column vectors. Default is `False`.
    apply_ewald_curvature : bool, optional
        If `True`, bend the central slice onto an Ewald sphere. If `False`
        (default), use a flat central slice.
    ewald_voltage_kv : float, optional
        Acceleration voltage in kV, used to compute the electron wavelength.
        Default is 300.0.
    ewald_flip_sign : bool, optional
        If `True`, flip the sign of the Ewald curvature (apply the curve in the
        opposite direction). Default is `False`.
    ewald_px_size : float, optional
        Pixel size (Å / pixel). Used to convert between grid units
        (cycles / pixel) and physical spatial frequencies. Default is 1.0.

    Returns
    -------
    dft_3d, weights : tuple[torch.Tensor, torch.Tensor]
        `(c, d, h, w // 2 + 1)` rfft of the volume (fftshifted along `d` and `h`)
        containing the accumulated, trilinearly-interpolated data, and the
        `(d, h, w // 2 + 1)` accumulated interpolation weights for each voxel.
        Data are not normalised by the weights.
    """
    rotation_matrices = rotation_matrices.to(torch.float32)
    ft_dtype = image_rfft.dtype
    device = image_rfft.device
    channels = image_rfft.shape[-3]

    # generate grid of DFT sample frequencies for a central slice spanning the xy-plane
    freq_grid = _central_slice_fftfreq_grid(
        volume_shape=volume_shape,
        rfft=True,
        fftshift=True,
        device=device,
    )  # (d, d, d, 3)

    # Optionally, bend the central slice into a curved surface (Ewald sphere)
    if apply_ewald_curvature:
        freq_grid = _apply_ewald_curvature(
            freq_grid=freq_grid,
            voltage_kv=ewald_voltage_kv,
            flip_sign=ewald_flip_sign,
            px_size=ewald_px_size,
        )

    # get (b, 3, 1) array of zyx coordinates to rotate (up to fftfreq_max)
    if fftfreq_max is not None:
        normed_grid = (
            einops.reduce(freq_grid**2, "h w zyx -> h w", reduction="sum") ** 0.5
        )
        freq_grid_mask = normed_grid <= fftfreq_max
    else:
        freq_grid_mask = torch.ones(
            size=image_rfft.shape[-2:], dtype=torch.bool, device=device
        )

    # count each conjugate pair of the input once: skip the redundant half of the
    # x = 0 column and halve both copies on the Nyquist column
    pixel_scale = _input_pixel_scale(freq_grid, volume_shape[-2:])  # (h, w)
    freq_grid_mask = freq_grid_mask & (pixel_scale > 0)

    valid_coords = freq_grid[freq_grid_mask, ...]  # (b, zyx)

    valid_coords = einops.rearrange(valid_coords, "hw zyx -> hw zyx 1")

    # get (..., b) array of data at each coordinate from image rffts
    valid_data = image_rfft[..., freq_grid_mask]

    # rotation matrices rotate xyz coordinates, make them rotate zyx coordinates
    # xyz:
    # [a b c] [x]    [ax + by + cz]
    # [d e f] [y]  = [dx + ey + fz]
    # [g h i] [z]    [gx + hy + iz]
    #
    # zyx:
    # [i h g] [z]    [gx + hy + iz]
    # [f e d] [y]  = [dx + ey + fz]
    # [c b a] [x]    [ax + by + cz]
    if not zyx_matrices:
        rotation_matrices = torch.flip(rotation_matrices, dims=(-2, -1))

    # add extra dim to rotation matrices for broadcasting
    rotation_matrices = einops.rearrange(rotation_matrices, "... i j -> ... 1 i j")

    # rotate all valid coordinates by each rotation matrix and remove last dim
    rotated_coordinates = einops.rearrange(
        rotation_matrices @ valid_coords, pattern="... hw zyx 1 -> ... hw zyx"
    )

    # flip coordinates in redundant half transform and take conjugate value
    conjugate_mask = rotated_coordinates[..., 2] < 0
    rotated_coordinates[conjugate_mask] *= -1
    # switch channel to end for torch-image-interpolation
    valid_data = einops.rearrange(valid_data, "... c hw -> ... hw c")
    valid_data[conjugate_mask] = torch.conj(valid_data[conjugate_mask])

    # calculate positions to sample in DFT array from fftfreq coordinates
    rotated_coordinates = fftfreq_to_dft_coordinates(
        rotated_coordinates, image_shape=volume_shape, rfft=True, fftshift=True
    )

    # initialise output volume and volume for keeping track of weights
    volume_dft_shape = rfft_shape(volume_shape)
    dft_3d = torch.zeros(
        size=(channels, *volume_dft_shape),
        dtype=ft_dtype,
        device=device,
    )
    weights = torch.zeros(
        size=volume_dft_shape,
        dtype=torch.float32 if ft_dtype == torch.complex64 else torch.float64,
        device=device,
    )

    # insert data into 3D DFT
    dft_3d, weights = _insert_into_3d_dft(
        values=valid_data,
        coordinates=rotated_coordinates,
        image=dft_3d,
        volume_shape=volume_shape,
        weights=weights,
        sample_weights=pixel_scale[freq_grid_mask],
    )
    return dft_3d, weights


def _insert_into_3d_dft(
    values: torch.Tensor,
    coordinates: torch.Tensor,
    image: torch.Tensor,
    volume_shape: tuple[int, int, int],
    weights: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert values into a 3D image using trilinear interpolation.

    Parameters
    ----------
    values: torch.Tensor
        `(...)` or `(..., c)` array of values to be inserted into `image`.
    coordinates: torch.Tensor
        `(..., 3)` array of 3D coordinates for each value in `data`.
        - Coordinates are ordered `zyx` and are positions in the `d`, `h` and `w`
        dimensions respectively.
        - Coordinates span the range `[0, N-1]` for a dimension of length N.
    image: torch.Tensor
        `(d, h, w)` or `(c, d, h, w)` fftshifted rfft into which data will be
        inserted.
    volume_shape: tuple[int, int, int]
        Real space shape of the volume `image` is the rfft of.
    weights: torch.Tensor | None
        `(d, h, w)` array containing weights associated with each voxel in `image`.
        This is useful for tracking weights across multiple calls to this function.
    sample_weights: torch.Tensor | None
        `(b,)` weight of each of the last `b` values (the samples of one image),
        broadcast over leading batch dimensions and applied to both the inserted
        value and its weight. None for weight 1.

    Returns
    -------
    image, weights: tuple[torch.Tensor, torch.Tensor]
        The image and weights after updating with data from `data` at `coordinates`.
    """
    # keep track of a few properties of the inputs
    input_image_is_multichannel = image.ndim == 4
    d, h, w = image.shape[-3:]

    # validate inputs
    values_shape = values.shape[:-1] if input_image_is_multichannel else values.shape
    coordinates_shape, coordinates_ndim = coordinates.shape[:-1], coordinates.shape[-1]

    if values_shape != coordinates_shape:
        raise ValueError("One coordinate triplet is required for each value in data.")
    if coordinates_ndim != 3:
        raise ValueError("Coordinates must be 3D with shape (..., 3).")
    if image.dtype != values.dtype:
        raise ValueError("Image and values must have the same dtype.")

    if weights is None:
        weights = torch.zeros(size=(d, h, w), dtype=torch.float32, device=image.device)

    # add channel dim to both image and values if input image is not multichannel
    if not input_image_is_multichannel:
        image = einops.rearrange(image, "d h w -> 1 d h w")
        values = einops.rearrange(values, "... -> ... 1")

    if sample_weights is None:
        sample_weights = torch.ones(
            values_shape[-1:], dtype=weights.dtype, device=image.device
        )
    sample_weights = sample_weights.to(weights.dtype).expand(values_shape).reshape(-1)

    # linearise data and coordinates
    values, _ = einops.pack([values], pattern="* c")
    coordinates, _ = einops.pack([coordinates], pattern="* zyx")
    coordinates = coordinates.float()

    # splat data onto grid using trilinear interpolation
    upper_bound = torch.tensor((d, h, w), device=image.device) - 1
    in_array = torch.all((coordinates >= 0) & (coordinates <= upper_bound), dim=-1)
    image, weights = _insert_into_3d_dft_linear(
        values[in_array],
        coordinates[in_array],
        sample_weights[in_array],
        image,
        weights,
        volume_shape,
    )

    # Points past the stored array but inside the Nyquist box (e.g. next to the
    # Nyquist plane, which an fftshifted DFT stores only at -n/2) are splatted with
    # their corners wrapped periodically back onto it. Points outside the box are
    # dropped.
    shape = torch.tensor(volume_shape, device=image.device, dtype=torch.float32)
    dc_index = dft_center(volume_shape, rfft=True, fftshift=True, device=image.device)
    edge = torch.nonzero(~in_array).squeeze(-1)
    edge = edge[_in_nyquist_box((coordinates[edge] - dc_index) / shape, volume_shape)]
    image, weights = _insert_into_3d_dft_linear(
        values[edge],
        coordinates[edge],
        sample_weights[edge],
        image,
        weights,
        volume_shape,
        wrap=True,
    )

    # ensure correct output image shape
    # single channel input -> (d, h, w)
    # multichannel input -> (c, d, h, w)
    if not input_image_is_multichannel:
        image = einops.rearrange(image, "1 d h w -> d h w")

    return image, weights


def _insert_into_3d_dft_linear(
    data: torch.Tensor,  # (b, c)
    coordinates: torch.Tensor,  # (b, zyx)
    sample_weights: torch.Tensor,  # (b,)
    image: torch.Tensor,  # (c, d, h, w)
    weights: torch.Tensor,  # (d, h, w)
    volume_shape: tuple[int, int, int],  # real space shape of the volume
    wrap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    # wrap: wrap corners which fall past the stored array periodically back onto it.
    # False if all corners are inside.
    # b is number of data points to insert per channel, c is number of channels
    b, c = data.shape

    # cache corner coordinates for each value to be inserted
    coordinates = einops.rearrange(coordinates, "b zyx -> zyx b")
    z0, y0, x0 = torch.floor(coordinates)
    z1, y1, x1 = torch.ceil(coordinates)

    # populate arrays of corner indices
    idx_z = torch.empty(size=(b, 2, 2, 2), dtype=torch.long, device=image.device)
    idx_y = torch.empty(size=(b, 2, 2, 2), dtype=torch.long, device=image.device)
    idx_x = torch.empty(size=(b, 2, 2, 2), dtype=torch.long, device=image.device)

    idx_z[:, 0, 0, 0], idx_y[:, 0, 0, 0], idx_x[:, 0, 0, 0] = z0, y0, x0  # C000
    idx_z[:, 0, 0, 1], idx_y[:, 0, 0, 1], idx_x[:, 0, 0, 1] = z0, y0, x1  # C001
    idx_z[:, 0, 1, 0], idx_y[:, 0, 1, 0], idx_x[:, 0, 1, 0] = z0, y1, x0  # C010
    idx_z[:, 0, 1, 1], idx_y[:, 0, 1, 1], idx_x[:, 0, 1, 1] = z0, y1, x1  # C011
    idx_z[:, 1, 0, 0], idx_y[:, 1, 0, 0], idx_x[:, 1, 0, 0] = z1, y0, x0  # C100
    idx_z[:, 1, 0, 1], idx_y[:, 1, 0, 1], idx_x[:, 1, 0, 1] = z1, y0, x1  # C101
    idx_z[:, 1, 1, 0], idx_y[:, 1, 1, 0], idx_x[:, 1, 1, 0] = z1, y1, x0  # C110
    idx_z[:, 1, 1, 1], idx_y[:, 1, 1, 1], idx_x[:, 1, 1, 1] = z1, y1, x1  # C111

    # The DFT is periodic, so a corner past the stored array is the stored voxel one
    # period away. The rfft x index is the frequency itself: wrap it into one period,
    # and store negative x frequencies as the conjugate at -k. Full dims are
    # fftshifted, so -k sits at 2 * (n // 2) - i.
    n_z, n_y, n_x = volume_shape
    corner_conj = None
    if wrap:
        x_min = n_x // 2 - n_x + 1
        idx_x = torch.remainder(idx_x - x_min, n_x) + x_min
        corner_conj = idx_x < 0
        idx_x = idx_x.abs()
        idx_z = torch.where(corner_conj, 2 * (n_z // 2) - idx_z, idx_z)
        idx_y = torch.where(corner_conj, 2 * (n_y // 2) - idx_y, idx_y)
        idx_z = torch.remainder(idx_z, n_z)
        idx_y = torch.remainder(idx_y, n_y)

    # calculate trilinear interpolation weights for each corner
    z, y, x = coordinates
    tz, ty, tx = z - z0, y - y0, x - x0  # fractional position between voxel corners
    w = torch.empty(size=(b, 2, 2, 2), device=image.device, dtype=weights.dtype)

    w[:, 0, 0, 0] = (1 - tz) * (1 - ty) * (1 - tx)  # C000
    w[:, 0, 0, 1] = (1 - tz) * (1 - ty) * tx  # C001
    w[:, 0, 1, 0] = (1 - tz) * ty * (1 - tx)  # C010
    w[:, 0, 1, 1] = (1 - tz) * ty * tx  # C011
    w[:, 1, 0, 0] = tz * (1 - ty) * (1 - tx)  # C100
    w[:, 1, 0, 1] = tz * (1 - ty) * tx  # C101
    w[:, 1, 1, 0] = tz * ty * (1 - tx)  # C110
    w[:, 1, 1, 1] = tz * ty * tx  # C111
    w = w * einops.rearrange(sample_weights, "b -> b 1 1 1")

    # make sure indices broadcast correctly
    idx_c = torch.arange(c, device=coordinates.device, dtype=torch.long)
    idx_c = einops.rearrange(idx_c, "c -> 1 c 1 1 1")
    idx_z = einops.rearrange(idx_z, "b z y x -> b 1 z y x")
    idx_y = einops.rearrange(idx_y, "b z y x -> b 1 z y x")
    idx_x = einops.rearrange(idx_x, "b z y x -> b 1 z y x")

    # insert weighted data and weight values at each corner
    data = einops.rearrange(data, "b c -> b c 1 1 1")
    w = einops.rearrange(w, "b z y x -> b 1 z y x")
    corner_values = data * w.to(data.dtype)
    if corner_conj is not None:
        corner_conj = einops.rearrange(corner_conj, "b z y x -> b 1 z y x")
        corner_values = torch.where(corner_conj, corner_values.conj(), corner_values)
    image.index_put_(
        indices=(idx_c, idx_z, idx_y, idx_x),
        values=corner_values,
        accumulate=True,
    )
    weights.index_put_(indices=(idx_z, idx_y, idx_x), values=w, accumulate=True)

    # On the x = 0 and (even n_x) x = n/2 planes both voxels of a conjugate pair
    # are stored: -0 = 0 and -n/2 is the same frequency as +n/2. For each corner on
    # them also insert the conjugate at the mirror (-z, -y). A self-mirror voxel
    # gets v + conj(v) = 2 Re(v), so the planes stay Hermitian. Full dims are
    # fftshifted, so -k sits at 2 * (n // 2) - i.
    plane_mask = idx_x == 0  # (b, 1, 2, 2, 2)
    if n_x % 2 == 0:
        plane_mask |= idx_x == n_x // 2
    idx_z_mirror = (2 * (n_z // 2) - idx_z) % n_z
    idx_y_mirror = (2 * (n_y // 2) - idx_y) % n_y

    if torch.any(plane_mask):
        plane_mask_c = plane_mask.expand(b, c, 2, 2, 2)
        image.index_put_(
            indices=(
                idx_c.expand(b, c, 2, 2, 2)[plane_mask_c],
                idx_z_mirror.expand(b, c, 2, 2, 2)[plane_mask_c],
                idx_y_mirror.expand(b, c, 2, 2, 2)[plane_mask_c],
                idx_x.expand(b, c, 2, 2, 2)[plane_mask_c],
            ),
            values=corner_values.conj()[plane_mask_c],
            accumulate=True,
        )
        weights.index_put_(
            indices=(
                idx_z_mirror[plane_mask],
                idx_y_mirror[plane_mask],
                idx_x[plane_mask],
            ),
            values=w[plane_mask],
            accumulate=True,
        )

    return image, weights
