"""Training losses for denoising and for filling the missing wedge."""

from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn.functional as F

from torch_denoise._ctf import _phase_flip, _transfer_function
from torch_denoise._sampling import _PatchPairs
from torch_denoise._wedge import (
    _apply_fourier_filter,
    _measured_mask,
    _rotate_cube,
    _wedge_filling_rotations,
)
from torch_denoise.config import MissingWedgeConfig, TomogramCTF
from torch_denoise.unet import UNet

# (network, patch pairs, generator for random choices) -> scalar loss
_LossFunction = Callable[[UNet, _PatchPairs, torch.Generator], torch.Tensor]


def _predict(
    network: UNet, inputs: torch.Tensor, mixed_precision: bool
) -> torch.Tensor:
    with torch.autocast(
        inputs.device.type, dtype=torch.bfloat16, enabled=mixed_precision
    ):
        predictions = network(inputs)
    return cast("torch.Tensor", predictions.float())


def _noise2noise_loss(mixed_precision: bool) -> _LossFunction:
    """Mean squared error between the prediction from one half and the other half."""

    def loss_function(
        network: UNet, pairs: _PatchPairs, generator: torch.Generator
    ) -> torch.Tensor:
        predictions = _predict(network, pairs.inputs, mixed_precision)
        return F.mse_loss(predictions, pairs.targets)

    return loss_function


class _MissingWedgeLoss:
    """Noise2Noise loss which also teaches the network to fill the missing wedge.

    Follows IsoNet2. The network first fills the wedge of the input half. Rotating the
    filled patch turns measured frequencies into the wedge, where they are removed
    again: the network has to restore them, and the other half, rotated the same way,
    says what they should be. Only frequencies measured in the other half count.

    With a CTF per tomogram, the network predicts what the tomogram would be without
    it: its predictions are multiplied by the CTF wherever they stand in for data or are
    compared with it. A frequency the CTF removes counts for nothing in the loss, and is
    restored only as far as it follows from the others.
    """

    def __init__(
        self,
        tilt_ranges: Sequence[tuple[float, float]],
        config: MissingWedgeConfig,
        device: torch.device,
        ctfs: Sequence[TomogramCTF] | None = None,
    ) -> None:
        self.wedge_loss_weight = config.wedge_loss_weight
        self.mixed_precision = config.mixed_precision
        self.rotations = _wedge_filling_rotations()
        # a quarter turn around the tilt axis: moves the wedge onto measured frequencies
        self.quarter_turn = torch.tensor([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]])

        shape = (config.patch_sidelength,) * 3
        unique_ranges = sorted(set(tilt_ranges))
        self.range_indices = torch.tensor(
            [unique_ranges.index(tilt_range) for tilt_range in tilt_ranges]
        )
        self.measured = torch.stack(
            [_measured_mask(shape, limits, device=device) for limits in unique_ranges]
        )
        self.rotated_measured = torch.stack(
            [
                torch.stack(
                    [
                        _measured_mask(shape, limits, rotation, device=device)
                        for rotation in self.rotations
                    ]
                )
                for limits in unique_ranges
            ]
        )
        self.transfer_functions = (
            torch.stack(
                [
                    _transfer_function(
                        shape, ctf, config.correct_ctf_below_first_peak, device=device
                    )
                    for ctf in ctfs
                ]
            )
            if ctfs is not None
            else None
        )

    def __call__(
        self, network: UNet, pairs: _PatchPairs, generator: torch.Generator
    ) -> torch.Tensor:
        range_indices = self.range_indices[pairs.image_indices]
        rotation_indices = torch.randint(
            len(self.rotations), (len(pairs.inputs),), generator=generator
        )
        rotations = self.rotations[rotation_indices]
        measured = self.measured[range_indices][:, None]
        rotated_measured = self.rotated_measured[range_indices, rotation_indices]
        rotated_measured = rotated_measured[:, None]

        if self.transfer_functions is None:
            transfer = None
            inputs = _apply_fourier_filter(pairs.inputs, measured)
        else:
            transfer = self.transfer_functions[pairs.image_indices][:, None]
            inputs = _apply_fourier_filter(
                pairs.inputs, measured * _phase_flip(transfer)
            )
        with torch.no_grad():
            filling = _predict(network, inputs, self.mixed_precision)
        if transfer is not None:
            filling = _apply_fourier_filter(filling, transfer.abs())
        filling = filling + self._wedge_noise(pairs)
        filled = inputs + _apply_fourier_filter(filling, ~measured)

        rotated_inputs = _apply_fourier_filter(
            _rotate_each(filled, rotations), measured
        )
        rotated_targets = _rotate_each(pairs.targets, rotations)
        predictions = _predict(network, rotated_inputs, self.mixed_precision)
        weights = rotated_measured * torch.where(measured, 1.0, self.wedge_loss_weight)
        return _fourier_weighted_mse(
            predictions, rotated_targets, weights, transfer_function=transfer
        )

    def _wedge_noise(self, pairs: _PatchPairs) -> torch.Tensor:
        """Noise like that of one half, at the frequencies of the missing wedge.

        The prediction in the wedge is nearly noise-free. Without added noise the
        rotated patch would have a quiet sector, which real inputs never have. The
        difference of the halves holds only noise; it is taken from another patch of
        the batch so that it is independent of the target.
        """
        noise = (pairs.inputs - pairs.targets).roll(1, dims=0) / 2**0.5
        return _rotate_cube(noise, self.quarter_turn)


def _rotate_each(patches: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            _rotate_cube(patch, rotation)
            for patch, rotation in zip(patches, rotations, strict=True)
        ]
    )


def _fourier_weighted_mse(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    transfer_function: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean squared error with a weight per frequency.

    With equal weights this is the mean squared error over voxels (Parseval).

    Parameters
    ----------
    predictions, targets : torch.Tensor
        `(..., d, h, w)` volumes.
    weights : torch.Tensor
        `(..., d, h, w // 2 + 1)` weights matching `torch.fft.rfftn`.
    transfer_function : torch.Tensor | None
        Filter of the same shape, applied to the predictions only.
    """
    if transfer_function is not None:
        predictions = _apply_fourier_filter(predictions, transfer_function)
    residual = torch.fft.rfftn(predictions - targets, dim=(-3, -2, -1), norm="ortho")
    # frequencies stored once by the rfft but standing for a conjugate pair
    multiplicity = torch.full((weights.shape[-1],), 2.0, device=weights.device)
    multiplicity[0] = 1
    if predictions.shape[-1] % 2 == 0:
        multiplicity[-1] = 1
    weights = weights * multiplicity
    return (weights * residual.abs() ** 2).sum() / weights.sum()
