"""Filling the missing wedge of tomograms with a trained network."""

import torch
from torch_noise2noise_denoising import apply_network

from ttts_noise2noise_and_wedge_filling._ctf import _phase_flip, _transfer_function
from ttts_noise2noise_and_wedge_filling._wedge import (
    _apply_fourier_filter,
    _measured_mask,
)
from ttts_noise2noise_and_wedge_filling.config import TomogramCTF
from ttts_noise2noise_and_wedge_filling.model import MissingWedgeModel


def fill_missing_wedge_3d(
    volume: torch.Tensor,
    model: MissingWedgeModel,
    tilt_range: tuple[float, float],
    ctf: TomogramCTF,
    patch_sidelength: int | None = None,
    overlap: int | None = None,
    batch_size: int = 16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Denoise volume(s), fill their missing wedge and correct their CTF.

    The volume is split into overlapping patches, which are passed through the
    network in batches and blended back together.

    Parameters
    ----------
    volume : torch.Tensor
        `(..., d, h, w)` volume(s) from tilts around their y axis.
    model : MissingWedgeModel
        Model from `train_missing_wedge_3d`.
    tilt_range : tuple[float, float]
        Lowest and highest tilt angle of the volume(s) in degrees, as passed to
        `train_missing_wedge_3d`.
    ctf : TomogramCTF
        CTF of the volume(s).
    patch_sidelength : int | None
        Sidelength of the patches passed through the network. Must be divisible
        by `2 ** model.config.depth`. Defaults to the training patch sidelength.
    overlap : int | None
        Overlap between neighbouring patches in voxels, at most half the patch
        sidelength. Defaults to half the patch sidelength: the wedge is filled from
        the whole patch, so predictions near its edges are worse. A third is 2 to 3
        times faster and fills in slightly less.
    batch_size : int
        Number of patches passed through the network at once.
    device : torch.device | str | None
        Device to run the network on. Defaults to the device the network is on.
        Passing a device moves the network there.

    Returns
    -------
    filled : torch.Tensor
        `(..., d, h, w)` denoised, filled and corrected volume(s), on the same device as
        `volume`.
    """
    if not isinstance(model, MissingWedgeModel):
        raise TypeError(
            f"expected a MissingWedgeModel from train_missing_wedge_3d, got a "
            f"{type(model).__name__}."
        )
    if patch_sidelength is None:
        patch_sidelength = model.config.patch_sidelength
    device = torch.device(device) if device is not None else model.device
    patch_shape = (patch_sidelength,) * 3
    input_filter = _measured_mask(patch_shape, tilt_range, device=device) * _phase_flip(
        _transfer_function(patch_shape, ctf, device=device)
    )
    return apply_network(
        volume,
        model,
        ndim=3,
        patch_sidelength=patch_sidelength,
        overlap=overlap if overlap is not None else patch_sidelength // 2,
        batch_size=batch_size,
        device=device,
        prepare_patches=lambda patches: _apply_fourier_filter(patches, input_filter),
    )
