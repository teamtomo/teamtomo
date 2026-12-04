"""Per-frame B-factor dose weights and the matched template envelope.

Movie frames are weighted with RELION's per-frame model (Scheres, 2014)

    w_f(k) = exp(B_f k^2 / 4 + C_f)

with k the spatial frequency in 1/A, B_f each frame's B-factor and C_f its log
scale. At each frequency the weights are normalised by sqrt(sum_f w_f(k)^2), the
same convention as the Grant & Grigorieff (2015) weighting in
:mod:`torch_fourier_filter.dose_weight`.

The functions take the per-frame B-factors and log scales as tensors. The
computations are done in log space, so frames with large negative B stay finite at
high frequency.
"""

import math

import torch
from torch_grid_utils.fftfreq_grid import fftfreq_grid


def _per_frame(
    bfactor: torch.Tensor, log_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check per-frame B-factors and log scales; return them as 1D tensors."""
    bfactor = torch.as_tensor(bfactor).reshape(-1)
    log_scale = torch.as_tensor(log_scale).reshape(-1)
    if bfactor.numel() == 0:
        raise ValueError("frame weights need at least one frame")
    if bfactor.numel() != log_scale.numel():
        raise ValueError(
            f"bfactor has {bfactor.numel()} frames, log_scale {log_scale.numel()}"
        )
    if not (torch.isfinite(bfactor).all() and torch.isfinite(log_scale).all()):
        raise ValueError("bfactor and log_scale must be finite")
    return bfactor, log_scale


def _log_amplitudes(
    bfactor: torch.Tensor, log_scale: torch.Tensor, frequency: torch.Tensor
) -> torch.Tensor:
    """``B_f k^2 / 4 + C_f``, shaped ``(n_frames, *frequency.shape)``."""
    k2 = frequency**2
    shape = (-1,) + (1,) * frequency.ndim
    b = bfactor.to(frequency.device, k2.dtype).reshape(shape)
    c = log_scale.to(frequency.device, k2.dtype).reshape(shape)
    return b * k2[None] / 4 + c


def frame_weights_normalization_grid(
    bfactor: torch.Tensor,
    log_scale: torch.Tensor,
    image_shape: tuple[int, int],
    pixel_size: float,
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device | None = None,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The frequency grid and the log normalisation at each frequency.

    With :func:`frame_weights_chunk`, weights a movie a few frames at a time.

    Parameters
    ----------
    bfactor : torch.Tensor
        ``(n_frames,)`` per-frame B-factors B_f, in A^2.
    log_scale : torch.Tensor
        ``(n_frames,)`` per-frame log scales C_f.
    image_shape : tuple[int, int]
        Real-space frame shape ``(h, w)``.
    pixel_size : float
        Pixel size in A.
    rfft, fftshift : bool, optional
        The layout of the frames' DFTs. Defaults: rfft, not shifted.
    device : torch.device, optional
        Device for the grids.
    chunk_size : int, optional
        Frames accumulated at a time. Default is 16.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(frequency, log_normalization)``, each shaped like the DFT grid: |k| in
        1/A and ``log sqrt(sum_f w_f(k)^2)``.
    """
    bfactor, log_scale = _per_frame(bfactor, log_scale)
    k = (
        fftfreq_grid(
            image_shape=image_shape,
            rfft=rfft,
            fftshift=fftshift,
            norm=True,
            device=device,
        )
        / pixel_size
    )
    n_frames = bfactor.numel()
    peak = torch.full_like(k, -math.inf)
    for s in range(0, n_frames, chunk_size):
        e = min(s + chunk_size, n_frames)
        peak = torch.maximum(
            peak, _log_amplitudes(bfactor[s:e], log_scale[s:e], k).max(0).values
        )
    acc = torch.zeros_like(k)
    for s in range(0, n_frames, chunk_size):
        e = min(s + chunk_size, n_frames)
        log_w = _log_amplitudes(bfactor[s:e], log_scale[s:e], k)
        acc += torch.exp(2 * (log_w - peak[None])).sum(0)
    return k, peak + 0.5 * torch.log(acc)


def frame_weights_chunk(
    chunk_dft: torch.Tensor,
    bfactor: torch.Tensor,
    log_scale: torch.Tensor,
    frequency: torch.Tensor,
    log_normalization: torch.Tensor,
    in_place: bool = False,
) -> torch.Tensor:
    """Weight a chunk of a movie's frame DFTs with normalised weights.

    Parameters
    ----------
    chunk_dft : torch.Tensor
        ``(n_chunk, h, w)`` DFTs of some of the movie's frames.
    bfactor, log_scale : torch.Tensor
        ``(n_chunk,)`` B-factors and log scales of those frames.
    frequency, log_normalization : torch.Tensor
        From :func:`frame_weights_normalization_grid` over all the movie's frames.
    in_place : bool, optional
        Multiply ``chunk_dft`` in place. Default is False.

    Returns
    -------
    torch.Tensor
        The weighted chunk.
    """
    bfactor, log_scale = _per_frame(bfactor, log_scale)
    if bfactor.numel() != chunk_dft.shape[0]:
        raise ValueError(
            f"{bfactor.numel()} frame weights for a chunk of {chunk_dft.shape[0]} "
            "frames"
        )
    k = frequency.to(chunk_dft.device)
    log_norm = log_normalization.to(chunk_dft.device)
    w = torch.exp(_log_amplitudes(bfactor, log_scale, k) - log_norm[None])
    if in_place:
        chunk_dft *= w
        return chunk_dft
    return chunk_dft * w


def frame_weights_grid(
    bfactor: torch.Tensor,
    log_scale: torch.Tensor,
    image_shape: tuple[int, int],
    pixel_size: float,
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Normalised per-frame weights on a DFT grid, with ``sum_f w_f(k)^2 = 1``.

    Parameters
    ----------
    bfactor : torch.Tensor
        ``(n_frames,)`` per-frame B-factors B_f, in A^2.
    log_scale : torch.Tensor
        ``(n_frames,)`` per-frame log scales C_f.
    image_shape : tuple[int, int]
        Real-space frame shape ``(h, w)``.
    pixel_size : float
        Pixel size in A.
    rfft, fftshift : bool, optional
        The grid layout. Defaults: rfft, not shifted.
    device : torch.device, optional
        Device for the weights.

    Returns
    -------
    torch.Tensor
        ``(n_frames, *grid)``. Multiply each frame's DFT by its row and sum over
        frames for the weighted image.
    """
    bfactor, log_scale = _per_frame(bfactor, log_scale)
    k, log_norm = frame_weights_normalization_grid(
        bfactor, log_scale, image_shape, pixel_size, rfft, fftshift, device
    )
    return torch.exp(_log_amplitudes(bfactor, log_scale, k) - log_norm[None])


def matched_envelope(
    frequency: torch.Tensor,
    bfactor: torch.Tensor,
    log_scale: torch.Tensor,
    damage_bfactor: torch.Tensor | None = None,
    damage_log_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """The signal envelope of a frame-weighted sum, normalised to E(0) = 1.

    ``E(k) = sum_f W_f a_f / sqrt(sum_f W_f^2)``, with W_f the sum's weights and
    a_f the frames' signal amplitudes under the damage (by default the same as the
    weights, when E reduces to ``sqrt(sum_f a_f^2)``). A template whose envelope
    matches the sum's is the matched filter for that sum.

    Parameters
    ----------
    frequency : torch.Tensor
        Spatial frequencies in 1/A, any shape.
    bfactor, log_scale : torch.Tensor
        ``(n_frames,)`` B-factors and log scales the sum was weighted with.
    damage_bfactor, damage_log_scale : torch.Tensor, optional
        ``(n_frames,)`` B-factors and log scales of the frames' damage, for the
        same frames. Give both or neither. Default: the sum's weights.

    Returns
    -------
    torch.Tensor
        The envelope, shaped like ``frequency``.
    """
    bfactor, log_scale = _per_frame(bfactor, log_scale)
    if (damage_bfactor is None) != (damage_log_scale is None):
        raise ValueError("give both damage_bfactor and damage_log_scale, or neither")
    if damage_bfactor is None or damage_log_scale is None:
        damage_bfactor, damage_log_scale = bfactor, log_scale
    damage_bfactor, damage_log_scale = _per_frame(damage_bfactor, damage_log_scale)
    if damage_bfactor.numel() != bfactor.numel():
        raise ValueError(
            f"the damage has {damage_bfactor.numel()} frames, the weights "
            f"{bfactor.numel()}"
        )
    k = torch.cat(
        [
            torch.zeros(1, dtype=frequency.dtype, device=frequency.device),
            frequency.reshape(-1),
        ]
    )
    lw = _log_amplitudes(bfactor, log_scale, k)
    la = _log_amplitudes(damage_bfactor, damage_log_scale, k)
    m = (lw + la).max(0).values
    mw = lw.max(0).values
    log_e = (
        m
        + torch.log(torch.exp(lw + la - m).sum(0))
        - mw
        - 0.5 * torch.log(torch.exp(2 * (lw - mw)).sum(0))
    )
    return torch.exp(log_e[1:] - log_e[0]).reshape(frequency.shape)
