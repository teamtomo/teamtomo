"""Utility functions for fourier shell correlation computation."""

import einops
import torch


def _prepare_fft_data(
    a_fft: torch.Tensor,
    b_fft: torch.Tensor,
    frequency_grid: torch.Tensor,
    fft_mask: torch.Tensor | None,
    ndim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare FFT data by applying mask and flattening spatial dimensions.

    Args:
        a_fft: FFT of first tensor
        b_fft: FFT of second tensor
        frequency_grid: Frequency grid
        fft_mask: Optional mask for fft indices
        ndim: Number of spatial dimensions

    Returns
    -------
        Tuple of (a_fft_flat, b_fft_flat, frequencies)
    """
    if fft_mask is not None:
        # Apply mask to FFTs and frequency grid
        a_fft_flat = a_fft[..., fft_mask]  # (..., n_masked_freqs)
        b_fft_flat = b_fft[..., fft_mask]
        frequencies = frequency_grid[fft_mask]
    else:
        # Flatten spatial dimensions while preserving batch dimensions using einops
        if ndim == 2:
            # 2D case: (..., h, w) -> (..., h*w)
            a_fft_flat = einops.rearrange(a_fft, "... h w -> ... (h w)")
            b_fft_flat = einops.rearrange(b_fft, "... h w -> ... (h w)")
        elif ndim == 3:
            # 3D case: (..., d, h, w) -> (..., d*h*w)
            a_fft_flat = einops.rearrange(a_fft, "... d h w -> ... (d h w)")
            b_fft_flat = einops.rearrange(b_fft, "... d h w -> ... (d h w)")
        else:
            raise ValueError(f"Unsupported ndim: {ndim}. Only 2D and 3D are supported.")

        # Flatten frequency grid
        frequencies = torch.flatten(frequency_grid)

    return a_fft_flat, b_fft_flat, frequencies


def _frequency_to_bin_coordinates(
    frequencies: torch.Tensor, bin_centers: torch.Tensor
) -> torch.Tensor:
    """Convert frequencies to continuous bin coordinates using interpolation.

    Args:
        frequencies: Flattened frequency magnitudes
        bin_centers: Frequency bin centers

    Returns
    -------
        Continuous bin coordinates for each frequency
    """
    # Use searchsorted to find the bin each frequency would fall into
    bin_indices = torch.searchsorted(bin_centers, frequencies, right=True) - 1

    # Handle edge cases
    bin_indices = torch.clamp(bin_indices, 0, len(bin_centers) - 2)

    # Calculate fractional position within the bin
    left_centers = bin_centers[bin_indices]
    right_centers = bin_centers[bin_indices + 1]

    # Avoid division by zero for the last bin
    bin_width = right_centers - left_centers
    bin_width = torch.where(bin_width == 0, torch.ones_like(bin_width), bin_width)

    # Linear interpolation coordinate
    bin_coords = bin_indices.float() + (frequencies - left_centers) / bin_width

    return bin_coords


def _compute_shell_sums(
    a_fft: torch.Tensor,
    b_fft: torch.Tensor,
    frequencies: torch.Tensor,
    bin_centers: torch.Tensor,
    voxel_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-shell sums of the cross term and powers of two flattened FFTs.

    Each Fourier component contributes to its two nearest shells with linear
    interpolation weights ``max(0, 1 - |bin_coordinate - shell|)``.

    Args:
        a_fft: Flattened FFT data for first tensor (..., n_freqs)
        b_fft: Flattened FFT data for second tensor (..., n_freqs)
        frequencies: Flattened frequency magnitudes (n_freqs,)
        bin_centers: Frequency bin centers (n_shells,)
        voxel_weights: Optional non-negative per-component weights (n_freqs,)

    Returns
    -------
        (..., 3, n_shells) tensor holding, per shell, ``sum w Re(a conj(b))``,
        ``sum w |a|^2`` and ``sum w |b|^2``. Batch dimensions are broadcast.
    """
    n_bins = len(bin_centers)
    a_fft, b_fft = torch.broadcast_tensors(a_fft, b_fft)

    # per-component terms, stacked so one scatter handles all three sums
    terms = torch.stack(
        [
            a_fft.real * b_fft.real + a_fft.imag * b_fft.imag,
            a_fft.real**2 + a_fft.imag**2,
            b_fft.real**2 + b_fft.imag**2,
        ],
        dim=-2,
    )  # (..., 3, n_freqs)
    if voxel_weights is not None:
        terms = terms * voxel_weights.to(terms.dtype)

    # split each component between the shells either side of it, components
    # beyond the last shell land in a discarded overflow bin at index n_bins
    bin_coords = _frequency_to_bin_coordinates(frequencies, bin_centers)
    lower = torch.floor(bin_coords)
    upper_weight = (bin_coords - lower).to(terms.dtype)
    lower = lower.long()
    sums = torch.zeros(
        (*terms.shape[:-1], n_bins + 1), dtype=terms.dtype, device=terms.device
    )
    sums.index_add_(-1, lower.clamp(max=n_bins), terms * (1 - upper_weight))
    sums.index_add_(-1, (lower + 1).clamp(max=n_bins), terms * upper_weight)
    return sums[..., :n_bins]


def _correlation_from_shell_sums(
    cross: torch.Tensor, power_a: torch.Tensor, power_b: torch.Tensor
) -> torch.Tensor:
    """Normalised correlation per shell from summed terms (DC shell set to 1).

    Shells with no power in either input have correlation 0.
    """
    denominator = torch.sqrt(power_a * power_b)
    correlation = torch.where(
        denominator > 0,
        cross / torch.where(denominator > 0, denominator, 1),
        torch.zeros_like(cross),
    )
    # DC component always has FSC = 1.0
    correlation[..., 0] = 1
    return correlation
