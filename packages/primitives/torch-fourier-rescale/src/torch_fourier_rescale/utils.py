"""Utility functions for Fourier rescaling operations."""

import numbers

import numpy as np
import torch


def normalize_spacing(spacing: int | float | tuple, ndim: int) -> tuple[float, ...]:
    """Normalize spacing input to a tuple of the correct dimension."""
    if isinstance(spacing, int | float | numbers.Real):
        return (float(spacing),) * ndim
    if len(spacing) != ndim:
        raise ValueError(f"spacing must have {ndim} entries, got {spacing}")
    return tuple(float(s) for s in spacing)


def calculate_target_shape_from_spacing(
    source_shape: tuple[int, ...],
    source_spacing: tuple[float, ...],
    target_spacing: tuple[float, ...],
) -> tuple[int, ...]:
    """Calculate target shape from source shape and spacing ratio."""
    return tuple(
        int(np.round(src_sh * (src_sp / tgt_sp)))
        for src_sh, src_sp, tgt_sp in zip(
            source_shape, source_spacing, target_spacing, strict=True
        )
    )


def calculate_new_spacing(
    source_spacing: tuple[float, ...],
    source_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
) -> tuple[float, ...]:
    """Calculate the actual spacing after rescaling."""
    return tuple(
        src_sp * (src_sh / tgt_sh)
        for src_sp, src_sh, tgt_sh in zip(
            source_spacing, source_shape, target_shape, strict=True
        )
    )


def _zeros_along(dft: torch.Tensor, dim: int, length: int) -> torch.Tensor:
    """Zeros shaped like ``dft`` except ``length`` long along ``dim``."""
    shape = list(dft.shape)
    shape[dim] = length
    return dft.new_zeros(shape)


def fourier_rescale_dimension(
    dft: torch.Tensor,
    dim: int,
    source_dim_length: int,
    target_dim_length: int,
    is_rfft: bool = False,
    fftshifted: bool = True,
) -> torch.Tensor:
    """Resize a single dimension of a DFT by padding or cropping.

    Padding a dimension of even real length splits its Nyquist values. Each stands
    for both the positive and the negative Nyquist frequency, which are one at the
    source length but two at any longer one. A full dimension gets half the value
    at each; an rfft dimension keeps half at the positive one, as ``irfftn`` counts
    the negative one too.

    Parameters
    ----------
    dft : torch.Tensor
        The DFT tensor to resize
    dim : int
        The dimension to resize (negative indexing supported)
    source_dim_length : int
        The original size of the dimension in real space (needed for odd/even handling)
    target_dim_length : int
        The target size of the dimension in real space
    is_rfft : bool
        Whether this is the rfft dimension (positive frequencies only)
    fftshifted : bool
        Whether the zero frequency of a full (not rfft) dimension is in the centre,
        at index ``N // 2``. If False, it is at index 0, as ``torch.fft.fftn``
        returns it, and so is the result's: the dimension is cropped or padded
        without shifting it.

    Returns
    -------
    torch.Tensor
        The resized DFT
    """
    if target_dim_length == source_dim_length:
        return dft
    if is_rfft:
        return _rescale_rfft_dimension(dft, dim, source_dim_length, target_dim_length)
    if fftshifted:
        # DC at n // 2: move it to 0, rescale, and move it to target // 2
        dft = torch.fft.ifftshift(dft, dim=dim)
        dft = _rescale_full_dimension(dft, dim, target_dim_length)
        return torch.fft.fftshift(dft, dim=dim)
    return _rescale_full_dimension(dft, dim, target_dim_length)


def _rescale_rfft_dimension(
    dft: torch.Tensor, dim: int, source_length: int, target_length: int
) -> torch.Tensor:
    """Keep or zero-pad the non-negative frequencies 0 .. target_length // 2."""
    n, target = dft.shape[dim], target_length // 2 + 1
    if target_length < source_length:
        return dft.narrow(dim, 0, target)
    if source_length % 2 == 0:
        half_nyquist = dft.narrow(dim, n - 1, 1) / 2
        dft = torch.cat([dft.narrow(dim, 0, n - 1), half_nyquist], dim=dim)
    return torch.cat([dft, _zeros_along(dft, dim, target - n)], dim=dim)


def _rescale_full_dimension(
    dft: torch.Tensor, dim: int, target_length: int
) -> torch.Tensor:
    """Crop or pad a full dimension with its zero frequency at index 0.

    Frequencies 0 .. (n - 1) // 2 come first and the n // 2 negative ones last, so
    the highest frequencies are in the middle: crop them out, or pad zeros in there.
    """
    n, target = dft.shape[dim], target_length
    if target < n:
        positive = dft.narrow(dim, 0, (target + 1) // 2)
        negative = dft.narrow(dim, n - target // 2, target // 2)
        return torch.cat([positive, negative], dim=dim)
    positive = dft.narrow(dim, 0, (n + 1) // 2)
    if n % 2 == 1:
        negative = dft.narrow(dim, (n + 1) // 2, n // 2)
        zeros = _zeros_along(dft, dim, target - n)
        return torch.cat([positive, zeros, negative], dim=dim)
    half_nyquist = dft.narrow(dim, n // 2, 1) / 2
    negative = dft.narrow(dim, n // 2 + 1, n // 2 - 1)
    zeros = _zeros_along(dft, dim, target - n - 1)
    return torch.cat([positive, half_nyquist, zeros, half_nyquist, negative], dim=dim)


def make_rfft_hermitian(
    dft: torch.Tensor, image_shape: tuple[int, ...], fftshifted: bool = True
) -> torch.Tensor:
    """Make an rfft exactly that of a real image, as ``irfftn`` would read it.

    A real image's DFT satisfies ``F[-k] == conj(F[k])``. An rfft stores both ``k``
    and ``-k`` only where the last dimension's frequency is its own negative: at zero
    and, for an even length, at Nyquist. Each value there is averaged with the
    conjugate of its mirror; every other value is free, and is kept.

    Parameters
    ----------
    dft : torch.Tensor
        The rfft, with one dimension per entry of ``image_shape`` after any batch
        dimensions
    image_shape : tuple[int, ...]
        Shape of the image in real space
    fftshifted : bool
        Whether the zero frequency of the full (not rfft) dimensions is in the
        centre, at index ``n // 2``. If False, it is at index 0.

    Returns
    -------
    torch.Tensor
        A new tensor: ``dft`` is not modified
    """
    *full_lengths, w = image_shape
    dims = tuple(range(-len(full_lengths), 0))
    # flip sends index i to n - 1 - i. The mirror of i is -i with DC at index 0 and
    # 2 * (n // 2) - i with DC at n // 2 (mod n): one further, except centred odd n.
    shifts = tuple(0 if fftshifted and n % 2 == 1 else 1 for n in full_lengths)

    dft = dft.clone()
    for column in (0,) if w % 2 == 1 else (0, w // 2):
        values = dft[..., column]
        mirrored = torch.roll(torch.flip(values, dims), shifts, dims)
        dft[..., column] = (values + mirrored.conj()) / 2
    return dft
