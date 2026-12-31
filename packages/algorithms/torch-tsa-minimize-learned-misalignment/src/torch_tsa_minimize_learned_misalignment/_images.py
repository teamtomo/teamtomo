"""Tilt-image preparation: downsampling and preprocessing.

MissAlignment (Chaillet et al.) downsamples the 10 Å/px tilt stack by an
integer factor in Fourier space and preprocesses each image (plane
subtraction, mirror padding with a soft edge, a hard high-pass and
normalisation) before reconstructing patches. The pretrained networks saw this
preprocessing during training, so both steps are reproduced here.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_cryo_image_models.utils import subtract_plane

# mirror padding and soft-edge width (px)
_EDGE = 128


def _off_mps(images: torch.Tensor) -> torch.Tensor:
    # MPS FFTs of sizes with a large prime factor (e.g. 887, or 652 = 4 x 163)
    # can take many GB of driver memory, so on MPS these once-per-step image
    # FFTs run on the CPU; the results match to ~1e-5.
    # TODO: remove once MPS FFTs of such sizes stop allocating so much.
    return images.cpu() if images.device.type == "mps" else images


def crop_for_downsampling(images: torch.Tensor, factor: int) -> torch.Tensor:
    """Centre-crop images so each side is an even multiple of ``factor``.

    The crop keeps pixel ``n // 2`` (the image centre in teamtomo's convention)
    at the centre, so Ångström positions relative to the centre are unchanged.
    At most ``2 * factor - 1`` edge pixels are dropped per axis, so the
    downsampled pixel spacing is exactly ``factor`` times the input's on both
    axes.

    Parameters
    ----------
    images: torch.Tensor
        ``(..., h, w)`` images.
    factor: int
        Downsampling factor.

    Returns
    -------
    images: torch.Tensor
        The cropped images, a view of the input.
    """
    h, w = images.shape[-2:]
    step = 2 * factor
    hc, wc = h - h % step, w - w % step
    y0, x0 = h // 2 - hc // 2, w // 2 - wc // 2
    return images[..., y0 : y0 + hc, x0 : x0 + wc]


def fourier_downsample(images: torch.Tensor, factor: int) -> torch.Tensor:
    """Downsample ``(..., h, w)`` images by an integer factor by Fourier cropping.

    Call `crop_for_downsampling` first so sizes divide exactly.

    Parameters
    ----------
    images: torch.Tensor
        ``(..., h, w)`` images.
    factor: int
        Downsampling factor.

    Returns
    -------
    images: torch.Tensor
        ``(..., h // factor, w // factor)`` images.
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
    device = images.device
    images = _off_mps(images)
    dft = torch.fft.rfft2(images, norm="forward")
    dft = torch.cat(
        [dft[..., : ho // 2, : wo // 2 + 1], dft[..., -ho // 2 :, : wo // 2 + 1]],
        dim=-2,
    )
    return torch.fft.irfft2(dft, s=(ho, wo), norm="forward").to(device)


def _soft_rectangle(h: int, w: int, pad: int, device) -> torch.Tensor:
    """Soft rectangular edge mask over a ``(h + 2 pad, w + 2 pad)`` padded image.

    1 over the inner ``(h, w)`` rectangle, falling to 0 as a raised cosine of
    the Euclidean distance (in units of ``pad``) outside it.
    """
    y = torch.arange(h + 2 * pad, device=device, dtype=torch.float32)
    x = torch.arange(w + 2 * pad, device=device, dtype=torch.float32)
    dy = torch.maximum(pad - y, y - (pad + h - 1)).div(pad).clamp(0, 1)
    dx = torch.maximum(pad - x, x - (pad + w - 1)).div(pad).clamp(0, 1)
    r = (dy[:, None] ** 2 + dx[None, :] ** 2).sqrt().clamp(0, 1)
    return 0.5 * (1 + torch.cos(torch.pi * r))


def preprocess_images(images: torch.Tensor, patch_size: int = 96) -> torch.Tensor:
    """Preprocess ``(n, h, w)`` tilt images as MissAlignment does.

    Per image:

    1. subtract the least-squares plane (fitted in float64);
    2. mirror-pad by 128 px and apply a raised-cosine edge mask over the padding
       (by ``min(h, w) - 1`` px for images smaller than 129 px);
    3. hard bandpass: remove radial frequencies below ``2 / patch_size`` of
       Nyquist (scales larger than ``patch_size`` px), keep everything up to
       Nyquist;
    4. crop back and normalise the whole image to mean 0, std 1.

    Parameters
    ----------
    images: torch.Tensor
        ``(n, h, w)`` tilt images.
    patch_size: int
        Patch side length in pixels, which sets the high-pass cutoff.

    Returns
    -------
    images: torch.Tensor
        ``(n, h, w)`` preprocessed images.
    """
    if images.ndim != 3:
        raise ValueError(f"expected (n, h, w) images, got shape {tuple(images.shape)}")
    # on the CPU for MPS input: MPS has no float64 for the plane fit, and see
    # `_off_mps` for the FFTs
    device = images.device
    images = subtract_plane(_off_mps(images).double()).float()

    h, w = images.shape[-2:]
    # reflect padding needs pad < size; only images under 129 px are affected
    pad = min(_EDGE, h - 1, w - 1)
    padded = F.pad(images[:, None], [pad] * 4, mode="reflect")[:, 0]
    padded = padded * _soft_rectangle(h, w, pad, images.device)

    fy = torch.fft.fftfreq(padded.shape[-2], device=images.device).abs()[:, None] * 2
    fx = torch.fft.rfftfreq(padded.shape[-1], device=images.device)[None, :] * 2
    radius = (fy**2 + fx**2).sqrt()  # fraction of Nyquist
    keep = (radius >= 1.0 / (patch_size / 2)) & (radius <= 1.0)
    padded = torch.fft.irfft2(torch.fft.rfft2(padded) * keep, s=padded.shape[-2:])

    out = padded[:, pad : pad + h, pad : pad + w]
    mean = out.mean(dim=(-2, -1), keepdim=True)
    std = out.std(dim=(-2, -1), keepdim=True, unbiased=False)
    return ((out - mean) / std).to(device)
