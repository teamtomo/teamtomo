"""Score the images of a tilt series and pick which to keep.

The scheme is that of ``easymode select_tilts`` by Mart G. F. So-Last
(https://github.com/mgflast/easymode): bin, normalize, and compare each image
with a reference image of the same tilt series.
"""

from __future__ import annotations

import torch
from torch_fourier_rescale import fourier_rescale_rfft_2d

from torch_tilt_selection._model import load_model

# The network takes images binned 16x from the detector pixel size, whatever that is
# in Å. Its scores are unreliable at other image sizes.
NETWORK_BINNING = 16


def score_tilts(
    images: torch.Tensor,
    pixel_spacing: float,
    *,
    detector_pixel_spacing: float | None = None,
    reference_index: int | None = None,
    tta: int = 1,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Score each image of a tilt series from 0 (bad) to 1 (good).

    Parameters
    ----------
    images: torch.Tensor
        `(tilt, h, w)` motion-corrected tilt images, not aligned or filtered.
    pixel_spacing: float
        Pixel spacing of `images` in Å.
    detector_pixel_spacing: float | None
        Pixel spacing in Å of the physical detector pixels, if `images` have been
        binned (or are in super-resolution). The network was trained on images
        binned 16x from the detector, so images are binned to 16 times this
        spacing. Defaults to `pixel_spacing`, i.e. images with the detector's
        own pixels.
    reference_index: int | None
        Index of the image the others are compared with. Use a good one, normally
        the first image acquired. Defaults to the middle image, which is the one
        nearest 0° if images are sorted by tilt angle.
    tta: int
        Number of test-time augmentation passes, 1 to 8. Scores are averaged over
        this many rotations and mirrors of the images.
    device: torch.device | str | None
        Device to run on. Defaults to CUDA, then MPS, then CPU.

    Returns
    -------
    scores: torch.Tensor
        `(tilt, )` float32 scores in [0, 1], on the device of `images`.
    """
    if images.ndim != 3:
        raise ValueError(
            f"images must be (tilt, h, w), got shape {tuple(images.shape)}"
        )
    if not 1 <= tta <= 8:
        raise ValueError(f"tta must be between 1 and 8, got {tta}")
    if reference_index is None:
        reference_index = len(images) // 2
    if detector_pixel_spacing is None:
        detector_pixel_spacing = pixel_spacing
    binning = NETWORK_BINNING * detector_pixel_spacing / pixel_spacing
    if binning < 1:
        raise ValueError(
            f"images at {pixel_spacing} Å/px are binned more than {NETWORK_BINNING}x "
            f"from the detector pixel spacing of {detector_pixel_spacing} Å/px"
        )
    device = _default_device() if device is None else torch.device(device)
    model = load_model(str(device))

    with torch.no_grad():
        # one full-size image on the device at a time
        binned = [_normalize(_bin(image.to(device), binning)) for image in images]
        scores = torch.zeros(len(images), device=device)
        for i in range(tta):
            features = torch.cat(
                [model.encode(_augment(image, i)[None]) for image in binned]
            )
            reference = features[reference_index].expand_as(features)
            scores += model.compare(reference, features)
    return (scores / tta).to(images.device)


def select_tilts(
    images: torch.Tensor,
    pixel_spacing: float,
    *,
    threshold: float = 0.5,
    detector_pixel_spacing: float | None = None,
    reference_index: int | None = None,
    tta: int = 1,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score each image of a tilt series and decide which to keep.

    Parameters
    ----------
    images: torch.Tensor
        `(tilt, h, w)` motion-corrected tilt images, not aligned or filtered.
    pixel_spacing: float
        Pixel spacing of `images` in Å.
    threshold: float
        Images with a score strictly greater than this are kept.
    detector_pixel_spacing: float | None
        Pixel spacing in Å of the physical detector pixels, if `images` have been
        binned; see `score_tilts()`.
    reference_index: int | None
        Index of the image the others are compared with; see `score_tilts()`.
        It is always kept.
    tta: int
        Number of test-time augmentation passes, 1 to 8.
    device: torch.device | str | None
        Device to run on. Defaults to CUDA, then MPS, then CPU.

    Returns
    -------
    scores: torch.Tensor
        `(tilt, )` float32 scores in [0, 1], on the device of `images`.
    keep: torch.Tensor
        `(tilt, )` boolean mask, True for images to keep.
    """
    if reference_index is None:
        reference_index = len(images) // 2
    scores = score_tilts(
        images,
        pixel_spacing,
        detector_pixel_spacing=detector_pixel_spacing,
        reference_index=reference_index,
        tta=tta,
        device=device,
    )
    keep = scores > threshold
    keep[reference_index] = True
    return scores, keep


def _bin(image: torch.Tensor, binning: float) -> torch.Tensor:
    """Fourier crop an `(h, w)` image, after trimming it to whole binned pixels."""
    h, w = (int(size / binning + 1e-6) for size in image.shape)
    trimmed = image[: round(h * binning), : round(w * binning)].float()
    # crop the DFT as easymode does, keeping pixel [0, 0] in place: shifting the image
    # by half a binned pixel changes borderline scores by up to 0.2
    dft = fourier_rescale_rfft_2d(
        torch.fft.rfft2(trimmed, norm="forward"),
        image_shape=(trimmed.shape[-2], trimmed.shape[-1]),
        target_shape=(h, w),
        fftshift=False,
    )
    return torch.fft.irfft2(dft, s=(h, w), norm="forward")


def _normalize(image: torch.Tensor) -> torch.Tensor:
    """Set the mean to 0 and the standard deviation to 1."""
    return (image - image.mean()) / (image.std(correction=0) + 1e-8)


def _augment(image: torch.Tensor, index: int) -> torch.Tensor:
    """Return the `index`-th of the 8 rotations and mirrors of an image."""
    image = torch.rot90(image, k=index % 4, dims=(-2, -1))
    return image.flip(-2) if index >= 4 else image


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
