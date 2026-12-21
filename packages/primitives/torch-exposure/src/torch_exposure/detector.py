"""Detector corrections of an exposure's frames: gain, dark, defects and hot pixels.

The conventions are those of MotionCor2 and RELION, which RIPPLE follows: a gain or
dark reference is rotated, then flipped, onto the frames' grid, and frames are
indexed with row 0 at the bottom, as IMOD displays them (TIFF frames read flipped
upside down, as IMOD, MotionCor2, RELION and RIPPLE do). All functions run on the
device of the frames and take ``(..., h, w)`` floating-point frames.
"""

from typing import Literal

import torch
import torch.nn.functional as F

Fill = Literal["neighbours", "noise", "zero"]

# the 8 neighbours of a pixel
_NEIGHBOURS = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])


def orient_reference(
    reference: torch.Tensor, rotation: int = 0, flip: int = 0
) -> torch.Tensor:
    """Rotate, then flip, a gain or dark reference onto the frames' grid.

    Parameters
    ----------
    reference : torch.Tensor
        ``(h, w)`` gain or dark reference.
    rotation : int
        Quarter turns counter-clockwise, as displayed in IMOD (row 0 at the
        bottom): 0, 1 (90°), 2 (180°) or 3 (270°). MotionCor2's ``-RotGain`` and
        RELION's ``--gain_rot``.
    flip : int
        Flip after the rotation: 0 (none), 1 (upside down, flip y) or 2 (left to
        right, flip x). MotionCor2's ``-FlipGain`` and RELION's ``--gain_flip``.

    Returns
    -------
    torch.Tensor
        The oriented reference.
    """
    if rotation not in (0, 1, 2, 3):
        raise ValueError(f"rotation must be 0, 1, 2 or 3, got {rotation}")
    if flip not in (0, 1, 2):
        raise ValueError(f"flip must be 0, 1 or 2, got {flip}")
    reference = torch.rot90(reference, k=-rotation, dims=(-2, -1))
    if flip == 1:
        reference = reference.flip(-2)
    elif flip == 2:
        reference = reference.flip(-1)
    return reference


def apply_gain(
    frames: torch.Tensor, gain: torch.Tensor, multiply: bool = True
) -> torch.Tensor:
    """Multiply (or divide) every frame by an oriented gain reference.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` frames.
    gain : torch.Tensor
        ``(h, w)`` gain reference, oriented with ``orient_reference``.
    multiply : bool
        Multiply the frames by the gain (default, as for SerialEM, MotionCor2 and
        RELION gain references) or divide them by it.

    Returns
    -------
    torch.Tensor
        The gain-corrected frames.
    """
    gain = _as_reference(gain, frames, "gain")
    return frames * gain if multiply else frames / gain


def subtract_dark(frames: torch.Tensor, dark: torch.Tensor) -> torch.Tensor:
    """Subtract an oriented dark reference from every frame.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` frames.
    dark : torch.Tensor
        ``(h, w)`` dark reference, oriented with ``orient_reference``.

    Returns
    -------
    torch.Tensor
        The dark-subtracted frames.
    """
    return frames - _as_reference(dark, frames, "dark")


def correct_defects(
    frames: torch.Tensor,
    defects: torch.Tensor,
    fill: Fill = "neighbours",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace defective pixels in every frame.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` floating-point frames.
    defects : torch.Tensor
        Boolean mask, True where a pixel is defective: ``(h, w)`` for the same
        pixels in every frame (bad lines, a defect map, a converted defect file), or
        the frames' shape for pixels per frame (hot pixels).
    fill : {"neighbours", "noise", "zero"}
        What replaces a defective pixel:

        - ``"neighbours"``: the mean of its good 8 neighbours, or the frame's mean
          over the good pixels where none is good (inside a defect wider than two
          pixels);
        - ``"noise"``: Poisson noise at the frame's mean over the good pixels, as
          RIPPLE's ``mask_fill_noise``;
        - ``"zero"``: zero.
    generator : torch.Generator, optional
        Random generator for ``fill="noise"``.

    Returns
    -------
    torch.Tensor
        The frames with their defective pixels replaced.
    """
    if not frames.is_floating_point():
        raise TypeError(f"frames must be floating point, got {frames.dtype}")
    defects = defects.to(device=frames.device, dtype=torch.bool)
    if defects.shape not in (frames.shape[-2:], frames.shape):
        raise ValueError(
            f"defects shape {tuple(defects.shape)} must be the frames' "
            f"(h, w) {tuple(frames.shape[-2:])} or {tuple(frames.shape)}"
        )
    defects = defects.expand_as(frames)
    if fill == "zero":
        return frames.masked_fill(defects, 0.0)

    good = (~defects).to(frames.dtype)
    n_good = good.sum(dim=(-2, -1), keepdim=True)
    mean_good = (frames * good).sum(dim=(-2, -1), keepdim=True) / n_good.clamp(min=1)
    if fill == "noise":
        rate = mean_good.clamp(min=0).expand_as(frames)
        return torch.where(defects, torch.poisson(rate, generator=generator), frames)
    if fill == "neighbours":
        kernel = _NEIGHBOURS.to(device=frames.device, dtype=frames.dtype)
        sum_good = _convolve(frames * good, kernel)
        n_neighbours = _convolve(good, kernel)
        mean_neighbours = sum_good / n_neighbours.clamp(min=1)
        replacement = torch.where(n_neighbours > 0, mean_neighbours, mean_good)
        return torch.where(defects, replacement, frames)
    raise ValueError(f"fill must be 'neighbours', 'noise' or 'zero', got {fill!r}")


def find_hot_pixels(frames: torch.Tensor, threshold: float = 10.0) -> torch.Tensor:
    """Find pixels far from their frame's mean, as RIPPLE does.

    A pixel is hot (or cold) when it differs from its frame's mean by more than
    ``threshold`` standard deviations, both taken over the central half of the
    frame in each dimension.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` floating-point frames.
    threshold : float
        Standard deviations from the mean.

    Returns
    -------
    torch.Tensor
        Boolean mask in the frames' shape, True at the hot pixels.
    """
    h, w = frames.shape[-2:]
    central = frames[..., h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    std, mean = torch.std_mean(central, dim=(-2, -1), keepdim=True)
    return (frames - mean).abs() > threshold * std


def remove_hot_pixels(
    frames: torch.Tensor, threshold: float = 10.0, fill: Fill = "neighbours"
) -> torch.Tensor:
    """Replace the pixels ``find_hot_pixels`` finds, as RIPPLE does.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` floating-point frames.
    threshold : float
        Standard deviations from the mean, see ``find_hot_pixels``.
    fill : {"neighbours", "noise", "zero"}
        What replaces a hot pixel, see ``correct_defects``.

    Returns
    -------
    torch.Tensor
        The frames with their hot pixels replaced.
    """
    return correct_defects(frames, find_hot_pixels(frames, threshold), fill=fill)


def _as_reference(
    reference: torch.Tensor, frames: torch.Tensor, name: str
) -> torch.Tensor:
    if reference.shape != frames.shape[-2:]:
        raise ValueError(
            f"{name} shape {tuple(reference.shape)} does not match the frames' "
            f"(h, w) {tuple(frames.shape[-2:])}; orient it with orient_reference"
        )
    return reference.to(device=frames.device, dtype=frames.dtype)


def _convolve(images: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Correlate ``(..., h, w)`` images with a 3 x 3 kernel, zero outside."""
    flat = images.reshape(-1, 1, *images.shape[-2:])
    return F.conv2d(flat, kernel.view(1, 1, 3, 3), padding=1).reshape(images.shape)
