"""Detector corrections of an exposure's frames: gain, dark, defects and hot pixels.

Frames are indexed with row 0 at the bottom, as IMOD displays them and as
MotionCor2 [1]_, RELION [2]_ and RIPPLE [3]_ read them. A gain or dark reference is
oriented onto the frames by a 2 x 2 signed permutation matrix on ``(y, x)`` index
vectors; ``orientation_from_motioncor`` converts the rotation and flip codes of
MotionCor2 and RELION, which RIPPLE follows. The dark is subtracted before the gain
is applied, as in MotionCor2 and RELION. The hot-pixel detection and the defect
fills follow RIPPLE. All functions run on the
device of the frames and take ``(..., h, w)`` floating-point frames.

References
----------
.. [1] Zheng, S. Q., Palovcak, E., Armache, J.-P., Verba, K. A., Cheng, Y. &
   Agard, D. A. (2017). MotionCor2: anisotropic correction of beam-induced motion
   for improved cryo-electron microscopy. Nature Methods, 14, 331-332.
.. [2] Zivanov, J., Nakane, T. & Scheres, S. H. W. (2019). A Bayesian approach to
   beam-induced motion correction in cryo-EM single-particle analysis. IUCrJ, 6,
   5-17.
.. [3] RIPPLE, https://github.com/Lucaslab-Berkeley/RIPPLE
"""

from typing import Literal

import torch
import torch.nn.functional as F

Fill = Literal["neighbours", "noise", "zero"]

# the 8 orientations of a rectangle: the 4 axis flips, with and without a transpose
_ORIENTATIONS = [
    torch.tensor(matrix)
    for sy, sx in ((1, 1), (-1, 1), (1, -1), (-1, -1))
    for matrix in ([[sy, 0], [0, sx]], [[0, sy], [sx, 0]])
]
# scales a median absolute deviation to the standard deviation of a Gaussian
_MAD_TO_STD = 1.4826


def orient_reference(
    reference: torch.Tensor, orientation: torch.Tensor
) -> torch.Tensor:
    """Orient a gain or dark reference onto the frames' grid.

    Parameters
    ----------
    reference : torch.Tensor
        ``(h, w)`` gain or dark reference.
    orientation : torch.Tensor
        ``(2, 2)`` signed permutation matrix ``M`` on ``(y, x)`` index vectors
        measured from the array centres: ``oriented[i] = reference[M @ i]``. The
        identity leaves the reference as it is, ``[[-1, 0], [0, 1]]`` flips it
        along y and ``[[0, 1], [1, 0]]`` transposes it. Make one from
        MotionCor2/RELION codes with ``orientation_from_motioncor``, or find it
        with ``find_reference_orientation``.

    Returns
    -------
    torch.Tensor
        The oriented reference, ``(w, h)`` if ``orientation`` swaps the axes.
    """
    (myy, myx), (mxy, mxx) = _check_orientation(orientation)
    if myy == 0:
        reference = reference.transpose(-2, -1)
        signs = (mxy, myx)
    else:
        signs = (myy, mxx)
    dims = [dim for dim, sign in zip((-2, -1), signs, strict=True) if sign < 0]
    return reference.flip(dims) if dims else reference


def orientation_from_motioncor(rotation: int = 0, flip: int = 0) -> torch.Tensor:
    """The orientation for MotionCor2's and RELION's gain rotation and flip codes.

    The reference is rotated, then flipped, as MotionCor2 and RELION do, in the
    frames' display with row 0 at the bottom (IMOD's).

    Parameters
    ----------
    rotation : int
        Quarter turns counter-clockwise: 0, 1 (90°), 2 (180°) or 3 (270°).
        MotionCor2's ``-RotGain`` and RELION's ``--gain_rot``.
    flip : int
        Flip after the rotation: 0 (none), 1 (upside down, flip y) or 2 (left to
        right, flip x). MotionCor2's ``-FlipGain`` and RELION's ``--gain_flip``.

    Returns
    -------
    torch.Tensor
        ``(2, 2)`` orientation for ``orient_reference``.
    """
    if rotation not in (0, 1, 2, 3):
        raise ValueError(f"rotation must be 0, 1, 2 or 3, got {rotation}")
    if flip not in (0, 1, 2):
        raise ValueError(f"flip must be 0, 1 or 2, got {flip}")
    quarter_turn = torch.tensor([[0, -1], [1, 0]])
    flips = {0: (1, 1), 1: (-1, 1), 2: (1, -1)}
    return torch.linalg.matrix_power(quarter_turn, rotation) @ torch.diag(
        torch.tensor(flips[flip])
    )


def find_reference_orientation(
    frames: torch.Tensor, gain: torch.Tensor, multiply: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank the orientations of a gain reference by how well the frames match it.

    Raw counts carry the detector's gain pattern: they follow ``1 / gain`` for a
    gain that multiplies the frames, and ``gain`` for one that divides them. Each
    orientation that fits the frames' shape is scored by the correlation of the
    frames' sum with that pattern, both high-pass filtered (minus their 3 x 3
    mean) so the specimen drops out.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` raw floating-point frames, not gain corrected. The more
        counts the better: the summed frames of many exposures from one session
        can be passed as a single frame.
    gain : torch.Tensor
        Gain reference, ``(h, w)`` or ``(w, h)``.
    multiply : bool
        Whether the gain multiplies the frames, as in ``apply_gain``.

    Returns
    -------
    orientations : torch.Tensor
        ``(n, 2, 2)`` orientations, best first: 8 for a square frame, otherwise
        the 4 that fit.
    correlations : torch.Tensor
        ``(n,)`` their correlations. Trust the first only if it stands clearly
        above the rest, which share one low level: frames with few counts per
        pixel, or frames that carry only part of the gain's pattern, give a
        small margin.
    """
    _check_floating(frames)
    gain = gain.to(device=frames.device, dtype=torch.float64)
    valid = torch.isfinite(gain) & (gain > 0)
    pattern = torch.where(valid, 1 / gain if multiply else gain, 0.0)
    pattern = torch.where(valid, pattern, pattern[valid].mean())
    pattern = _standardize(_high_pass(pattern))
    total = _high_pass(frames.reshape(-1, *frames.shape[-2:]).sum(0).double())
    total = _standardize(total)

    orientations, correlations = [], []
    for orientation in _ORIENTATIONS:
        oriented = orient_reference(pattern, orientation)
        if oriented.shape == total.shape:
            orientations.append(orientation)
            correlations.append((total * oriented).sum())
    if not orientations:
        raise ValueError(
            f"gain shape {tuple(gain.shape)} fits the frames' (h, w) "
            f"{tuple(frames.shape[-2:])} in no orientation"
        )
    ranked = torch.stack(correlations).float().cpu()
    order = ranked.argsort(descending=True)
    return torch.stack(orientations)[order], ranked[order]


def apply_gain(
    frames: torch.Tensor, gain: torch.Tensor, multiply: bool = True
) -> torch.Tensor:
    """Multiply (or divide) every frame by an oriented gain reference.

    Subtract a dark reference first, as MotionCor2 and RELION do.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` floating-point frames.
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

    Subtract the dark before applying the gain, as MotionCor2 and RELION do.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` floating-point frames.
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
        Boolean mask in the frames' orientation, True where a pixel is defective:
        ``(h, w)`` for the same pixels in every frame (bad lines, a defect map, a
        converted defect file, hot pixels), or the frames' shape for pixels per
        frame.
    fill : {"neighbours", "noise", "zero"}
        What replaces a defective pixel:

        - ``"neighbours"``: the mean of its good 8 neighbours, or the frame's mean
          over the good pixels where none is good (inside a defect wider than two
          pixels), as RIPPLE replaces hot pixels;
        - ``"noise"``: Poisson noise at the frame's mean over the good pixels, as
          RIPPLE's ``mask_fill_noise``;
        - ``"zero"``: zero.
    generator : torch.Generator, optional
        Random generator for ``fill="noise"``. The noise is drawn on the
        generator's device and moved to the frames'.

    Returns
    -------
    torch.Tensor
        The frames with their defective pixels replaced.
    """
    _check_floating(frames)
    defects = defects.to(device=frames.device, dtype=torch.bool)
    if defects.shape not in (frames.shape[-2:], frames.shape):
        raise ValueError(
            f"defects shape {tuple(defects.shape)} must be the frames' "
            f"(h, w) {tuple(frames.shape[-2:])} or {tuple(frames.shape)}"
        )
    if fill not in ("neighbours", "noise", "zero"):
        raise ValueError(f"fill must be 'neighbours', 'noise' or 'zero', got {fill!r}")
    # every temporary that depends only on the mask stays the mask's shape, so a
    # (h, w) mask costs frame-sized, not movie-sized, memory
    masked = frames.masked_fill(defects, 0.0)
    if fill == "zero":
        return masked

    good = (~defects).to(frames.dtype)
    n_good = good.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
    mean_good = masked.sum(dim=(-2, -1), keepdim=True) / n_good
    if fill == "noise":
        where = defects.expand_as(frames)
        rate = mean_good.clamp(min=0).expand_as(frames)[where]
        if generator is not None:
            rate = rate.to(generator.device)
        noise = torch.poisson(rate, generator=generator)
        return masked.masked_scatter_(where, noise.to(frames.device))

    n_neighbours = _neighbour_sum(good)
    replacement = _neighbour_sum(masked).div_(n_neighbours.clamp(min=1))
    replacement.mul_(defects)
    isolated = (defects & (n_neighbours == 0)).expand_as(frames)
    if isolated.any():
        replacement.masked_scatter_(isolated, mean_good.expand_as(frames)[isolated])
    return masked.add_(replacement)


def find_hot_pixels(frames: torch.Tensor, threshold: float = 10.0) -> torch.Tensor:
    """Find pixels that are hot (or dead) in the sum of the frames, as RIPPLE does.

    A hot pixel fires frame after frame, so it stands out in the sum however finely
    the exposure is fractionated, while a pixel where a few electrons landed in one
    frame does not. A pixel is flagged when it differs from the median of the 5 x 5
    window around it by more than ``threshold`` noise standard deviations; the
    local median cancels specimen contrast and edges. The noise standard deviation
    is the median absolute deviation of that residual over the central half of the
    sum in each dimension.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` floating-point frames, gain and dark corrected.
    threshold : float
        Noise standard deviations from the local median.

    Returns
    -------
    torch.Tensor
        ``(h, w)`` boolean mask, True at the hot pixels.
    """
    _check_floating(frames)
    total = frames.reshape(-1, *frames.shape[-2:]).sum(dim=0)
    residual = total - _local_median(total)
    h, w = residual.shape
    central = residual[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].flatten()
    center = central.median()
    noise_std = _MAD_TO_STD * (central - center).abs().median()
    if noise_std <= 0:
        noise_std = central.std()
    if not noise_std > 0:
        return torch.zeros_like(total, dtype=torch.bool)
    return (residual - center).abs() > threshold * noise_std


def remove_hot_pixels(
    frames: torch.Tensor, threshold: float = 10.0, fill: Fill = "neighbours"
) -> torch.Tensor:
    """Replace the pixels ``find_hot_pixels`` finds in every frame, as RIPPLE does.

    Parameters
    ----------
    frames : torch.Tensor
        ``(..., h, w)`` floating-point frames, gain and dark corrected.
    threshold : float
        Noise standard deviations from the local median, see ``find_hot_pixels``.
    fill : {"neighbours", "noise", "zero"}
        What replaces a hot pixel, see ``correct_defects``.

    Returns
    -------
    torch.Tensor
        The frames with their hot pixels replaced.
    """
    return correct_defects(frames, find_hot_pixels(frames, threshold), fill=fill)


def _check_floating(frames: torch.Tensor) -> None:
    if not frames.is_floating_point():
        raise TypeError(
            f"frames must be floating point, got {frames.dtype}: convert raw "
            "integer frames with frames.float() first"
        )


def _check_orientation(orientation: torch.Tensor) -> list[list[int]]:
    matrix = orientation.to(device="cpu", dtype=torch.int64)
    if orientation.shape != (2, 2) or not any(
        torch.equal(matrix, candidate) for candidate in _ORIENTATIONS
    ):
        raise ValueError(
            f"orientation must be a (2, 2) signed permutation matrix, got {orientation}"
        )
    return matrix.tolist()


def _high_pass(image: torch.Tensor) -> torch.Tensor:
    """The image minus its 3 x 3 mean, without the border row and column."""
    residual = image - (image + _neighbour_sum(image)) / 9
    return residual[1:-1, 1:-1]


def _standardize(image: torch.Tensor) -> torch.Tensor:
    """Zero mean and unit norm, so the sum of a product is a correlation."""
    image = image - image.mean()
    return image / image.norm()


def _as_reference(
    reference: torch.Tensor, frames: torch.Tensor, name: str
) -> torch.Tensor:
    _check_floating(frames)
    if reference.shape != frames.shape[-2:]:
        raise ValueError(
            f"{name} shape {tuple(reference.shape)} does not match the frames' "
            f"(h, w) {tuple(frames.shape[-2:])}; orient it with orient_reference"
        )
    return reference.to(device=frames.device, dtype=frames.dtype)


def _neighbour_sum(images: torch.Tensor) -> torch.Tensor:
    """Sum of the 8 neighbours of each pixel of ``(..., h, w)`` images, zero outside.

    Accumulated in place, so the only temporary is the result.
    """
    h, w = images.shape[-2:]
    total = torch.zeros_like(images)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            # total[y, x] += images[y + dy, x + dx] wherever both are inside
            total[..., max(-dy, 0) : h - max(dy, 0), max(-dx, 0) : w - max(dx, 0)] += (
                images[..., max(dy, 0) : h - max(-dy, 0), max(dx, 0) : w - max(-dx, 0)]
            )
    return total


def _local_median(image: torch.Tensor, size: int = 5, rows: int = 256) -> torch.Tensor:
    """Median of the ``size`` x ``size`` window around each pixel, edges replicated.

    Strips of ``rows`` rows keep the unfolded windows to ``rows * w * size**2``.
    """
    pad = size // 2
    padded = F.pad(image[None, None], (pad, pad, pad, pad), mode="replicate")[0, 0]
    h, w = image.shape
    median = torch.empty_like(image)
    for top in range(0, h, rows):
        bottom = min(top + rows, h)
        strip = padded[top : bottom + 2 * pad]
        windows = strip.unfold(0, size, 1).unfold(1, size, 1)
        median[top:bottom] = windows.reshape(bottom - top, w, -1).median(-1).values
    return median
