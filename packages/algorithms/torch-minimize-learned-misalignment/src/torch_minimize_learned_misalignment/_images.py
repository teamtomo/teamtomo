"""Tilt-image preparation: downsampling and Warp-style preprocessing.

MissAlignment (https://github.com/warpem/miss-alignment) downsamples the
10 Å/px tilt stack by an integer factor in Fourier space and preprocesses it
with warpylib's ``preprocess_tilt_data`` before reconstructing patches; the
pretrained networks saw exactly that preprocessing during training. Both steps
are reproduced here. ``plane_fit="warp"`` (the default) reproduces warpylib
to float precision; see :func:`preprocess_images`.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch_tilt_series.utils import subtract_plane

PlaneFit = Literal["warp", "lstsq"]

# warpylib.ops.preprocess_tilt_data: mirror padding and soft-edge width (px)
_EDGE = 128


def crop_for_downsampling(images: torch.Tensor, factor: int) -> torch.Tensor:
    """Centre-crop images so each side is an even multiple of ``factor``.

    The crop keeps pixel ``n // 2`` (the image centre in teamtomo's convention)
    at the centre, so Ångström positions relative to the centre are unchanged.
    warpylib instead keeps the full field of view and corrects the resulting
    non-integer scaling with per-axis rounding factors; a ``TiltSeries`` has
    one isotropic pixel spacing, so here at most ``2 * factor - 1`` edge pixels
    are dropped instead.
    """
    h, w = images.shape[-2:]
    step = 2 * factor
    hc, wc = h - h % step, w - w % step
    y0, x0 = h // 2 - hc // 2, w // 2 - wc // 2
    return images[..., y0 : y0 + hc, x0 : x0 + wc]


def fourier_downsample(images: torch.Tensor, factor: int) -> torch.Tensor:
    """Downsample ``(..., h, w)`` images by an integer factor by Fourier cropping.

    Identical to ``warpylib.ops.rescale`` for even input and output sizes.
    Call :func:`crop_for_downsampling` first so sizes divide exactly.
    """
    if factor == 1:
        return images
    h, w = images.shape[-2:]
    if h % (2 * factor) or w % (2 * factor):
        raise ValueError(
            f"image shape {(h, w)} is not divisible by 2 * factor = {2 * factor}; "
            "call crop_for_downsampling first"
        )
    ho, wo = h // factor, w // factor
    dft = torch.fft.rfft2(images, norm="forward")
    dft = torch.cat(
        [dft[..., : ho // 2, : wo // 2 + 1], dft[..., -ho // 2 :, : wo // 2 + 1]],
        dim=-2,
    )
    return torch.fft.irfft2(dft, s=(ho, wo), norm="forward")


def _warp_subtract_plane(images: torch.Tensor) -> torch.Tensor:
    """Warpylib's ``subtract_plane``: closed-form least squares in the input dtype.

    In float32 the closed-form normal equations lose most of their precision
    on large images, so the fitted plane is not the least-squares plane; the
    pretrained networks were trained on images preprocessed this way, which is
    why it is reproduced rather than fixed (``plane_fit="lstsq"`` fits properly).
    """
    h, w = images.shape[-2:]
    dtype, device = images.dtype, images.device
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    x, y = xx.reshape(-1), yy.reshape(-1)
    out = []
    for image in images.reshape(-1, h, w):
        z = image.reshape(-1)
        D, E, Fs = (x * x).sum(), (x * y).sum(), x.sum()
        G, H = (y * y).sum(), y.sum()
        I = torch.tensor(h * w, device=device, dtype=dtype)  # noqa: E741
        J, K, L = (x * z).sum(), (y * z).sum(), z.sum()
        denom = Fs * Fs * G - 2 * E * Fs * H + D * H * H + E * E * I - D * G * I
        a = (
            H * H * J - G * I * J + E * I * K + Fs * G * L - H * (Fs * K + E * L)
        ) / denom
        b = (
            E * I * J + Fs * Fs * K - D * I * K + D * H * L - Fs * (H * J + E * L)
        ) / denom
        c = (
            Fs * G * J - E * H * J - E * Fs * K + D * H * K + E * E * L - D * G * L
        ) / denom
        out.append(image - (a * xx + b * yy + c))
    return torch.stack(out).reshape(images.shape)


def _warp_soft_rectangle(h: int, w: int, pad: int, device) -> torch.Tensor:
    """Warpylib's soft rectangular edge mask over the padded image.

    ``mask_rectangular(region=(h, w), soft_edge=pad)`` on the
    ``(h + 2 pad, w + 2 pad)`` padded image: raised cosine of the Euclidean
    distance (in units of ``pad``) outside the inner rectangle.
    """
    y = torch.arange(h + 2 * pad, device=device, dtype=torch.float32)
    x = torch.arange(w + 2 * pad, device=device, dtype=torch.float32)
    dy = torch.maximum(pad - y, y - (pad + h - 1)).div(pad).clamp(0, 1)
    dx = torch.maximum(pad - x, x - (pad + w - 1)).div(pad).clamp(0, 1)
    r = (dy[:, None] ** 2 + dx[None, :] ** 2).sqrt().clamp(0, 1)
    return 0.5 * (1 + torch.cos(torch.pi * r))


def preprocess_images(
    images: torch.Tensor, patch_size: int = 96, plane_fit: PlaneFit = "warp"
) -> torch.Tensor:
    """Preprocess ``(n, h, w)`` tilt images as MissAlignment does.

    Per image (``warpylib.ops.preprocess_tilt_data`` with ``normalize=True``,
    ``invert=False``):

    1. subtract a fitted plane;
    2. mirror-pad by 128 px and apply a raised-cosine edge mask over the padding
       (by ``min(h, w) - 1`` px for images smaller than 129 px);
    3. hard bandpass: remove radial frequencies below ``2 / patch_size`` of
       Nyquist (scales larger than ``patch_size`` px), keep everything up to
       Nyquist;
    4. crop back and normalise the whole image to mean 0, std 1.

    ``plane_fit="warp"`` reproduces warpylib's float32 closed-form plane fit
    (inaccurate, but what the networks were trained on); ``"lstsq"`` fits the
    plane accurately. On the test data the choice moves patch scores by at most
    0.3 at 30 Å/px and 0.08 at 10 Å/px.
    """
    if images.ndim != 3:
        raise ValueError(f"expected (n, h, w) images, got shape {tuple(images.shape)}")
    images = images.float()
    if plane_fit == "warp":
        images = _warp_subtract_plane(images)
    elif plane_fit == "lstsq":
        images = subtract_plane(images)
    else:
        raise ValueError(f"plane_fit must be 'warp' or 'lstsq', got {plane_fit!r}")

    h, w = images.shape[-2:]
    # reflect padding needs pad < size; only images under 129 px are affected
    pad = min(_EDGE, h - 1, w - 1)
    padded = F.pad(images[:, None], [pad] * 4, mode="reflect")[:, 0]
    padded = padded * _warp_soft_rectangle(h, w, pad, images.device)

    fy = torch.fft.fftfreq(padded.shape[-2], device=images.device).abs()[:, None] * 2
    fx = torch.fft.rfftfreq(padded.shape[-1], device=images.device)[None, :] * 2
    radius = (fy**2 + fx**2).sqrt()  # fraction of Nyquist
    keep = (radius >= 1.0 / (patch_size / 2)) & (radius <= 1.0)
    padded = torch.fft.irfft2(torch.fft.rfft2(padded) * keep, s=padded.shape[-2:])

    out = padded[:, pad : pad + h, pad : pad + w]
    mean = out.mean(dim=(-2, -1), keepdim=True)
    std = out.std(dim=(-2, -1), keepdim=True, unbiased=False)
    return (out - mean) / std
