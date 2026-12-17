"""MTF functions for the Fourier filter.

Detector MTF curves for common cameras are bundled with the package (see
``data/mtf/README.md`` for provenance). They can be referenced by name, e.g.
``read_mtf("k3_standard_300kv_fl2")``; use `list_mtf_references` to see
the available names.
"""

import os
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, cast

import starfile
import torch
from torch_grid_utils.fftfreq_grid import fftfreq_norm

if TYPE_CHECKING:
    import pandas as pd

_MTF_DATA_DIR = Path(str(files("torch_fourier_filter").joinpath("data", "mtf")))

# Registry of bundled MTF star files keyed by lowercase name, derived from the
# file name without the ``mtf_`` prefix and ``.star`` suffix.
MTF_REFERENCES: dict[str, Path] = {
    path.stem.removeprefix("mtf_").lower(): path
    for path in sorted(_MTF_DATA_DIR.glob("mtf_*.star"))
}


def list_mtf_references() -> list[str]:
    """Return the names of the bundled detector MTF references."""
    return list(MTF_REFERENCES)


def get_mtf_reference_path(name: str) -> Path:
    """Return the path of a bundled detector MTF star file.

    Parameters
    ----------
    name : str
        Name of the MTF reference (case-insensitive), e.g. ``"k2_300kV"``. See
        `list_mtf_references` for the available names.

    Returns
    -------
    Path
        Path to the bundled star file.

    Raises
    ------
    KeyError
        If ``name`` is not a bundled MTF reference.
    """
    key = name.lower()
    if key not in MTF_REFERENCES:
        raise KeyError(
            f"Unknown MTF reference {name!r}. "
            f"Available references: {list_mtf_references()}"
        )
    return MTF_REFERENCES[key]


def read_mtf(file_path: str | os.PathLike[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Read the MTF from a star file or a bundled MTF reference.

    Parameters
    ----------
    file_path : str or os.PathLike
        The path to a star file with `rlnResolutionInversePixel` and
        `rlnMtfValue` columns, or the name of a bundled MTF reference
        (case-insensitive, see `list_mtf_references`). An existing file path
        takes precedence over a reference name.

    Returns
    -------
    frequencies, mtf_amplitudes : tuple[torch.Tensor, torch.Tensor]
        The frequencies in cycles per pixel (0 to 0.5 at Nyquist) and the MTF
        amplitudes (MTF(0) = 1).
    """
    if not os.path.exists(file_path) and str(file_path).lower() in MTF_REFERENCES:
        file_path = get_mtf_reference_path(str(file_path))
    df = cast("pd.DataFrame", starfile.read(file_path))
    frequencies = torch.tensor(df["rlnResolutionInversePixel"].to_numpy()).float()
    mtf_amplitudes = torch.tensor(df["rlnMtfValue"].to_numpy()).float()

    return frequencies, mtf_amplitudes


def make_mtf_grid(
    image_shape: tuple[int, int] | tuple[int, int, int],
    mtf_frequencies: torch.Tensor,  # 1D tensor
    mtf_amplitudes: torch.Tensor,  # 1D tensor
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Make a MTF grid from the frequencies and amplitudes.

    Parameters
    ----------
    image_shape : tuple[int, int] or tuple[int, int, int]
        `(h, w)` or `(d, h, w)` shape of the real-space image.
    mtf_frequencies : torch.Tensor
        1D increasing frequencies of the MTF in cycles per pixel, e.g. from
        `read_mtf`.
    mtf_amplitudes : torch.Tensor
        1D MTF amplitudes at `mtf_frequencies`.
    rfft : bool, optional
        Whether the grid should match a real FFT. Default is True.
    fftshift : bool, optional
        Whether the grid should be fftshifted. Default is False.
    device : torch.device or None, optional
        The device to compute the grid on. Default is None.

    Returns
    -------
    torch.Tensor
        The MTF linearly interpolated at the frequency of each element of the
        Fourier transform, clamped to the range of `mtf_frequencies`.
    """
    # Calculate the FFT frequency grid (normalized to physical units)
    fft_freqgrid = fftfreq_norm(
        image_shape=image_shape,
        rfft=rfft,
        fftshift=fftshift,
        device=device,
    )  # Shape: (*image_shape), this return the frequency grid in range 0-0.5

    # Now map the MTF ampltiudes onto the corresponding frequencies
    # in the 2/3D fft_freq_px using linear interpolation

    # Clamp to the range of mtf_frequencies to avoid extrapolation issues
    fft_freq_mag_clamped = torch.clamp(
        fft_freqgrid, min=mtf_frequencies.min(), max=mtf_frequencies.max()
    )

    # Perform linear interpolation
    # Using torch.searchsorted to find bins
    indices = torch.searchsorted(mtf_frequencies, fft_freq_mag_clamped.flatten())
    indices = torch.clamp(indices, 1, len(mtf_frequencies) - 1)

    # Compute weights for linear interpolation
    x0 = mtf_frequencies[indices - 1]
    x1 = mtf_frequencies[indices]
    y0 = mtf_amplitudes[indices - 1]
    y1 = mtf_amplitudes[indices]
    weights = (fft_freq_mag_clamped.flatten() - x0) / (x1 - x0)

    # Interpolate amplitudes
    interpolated_amplitudes = y0 + weights * (y1 - y0)

    # Reshape to the original frequency grid shape
    mtf = interpolated_amplitudes.view(*fft_freq_mag_clamped.shape)

    return mtf
