"""Training loss for denoising, filling the missing wedge and correcting the CTF."""

from collections.abc import Sequence

import torch
from torch_noise2noise_denoising import PatchPairs
from torch_noise2noise_denoising.train import Predictor

from ttts_noise2noise_and_wedge_filling._ctf import _phase_flip, _transfer_function
from ttts_noise2noise_and_wedge_filling._wedge import (
    _apply_fourier_filter,
    _measured_mask,
    _rotate_cube,
    _wedge_filling_rotations,
)
from ttts_noise2noise_and_wedge_filling.config import MissingWedgeConfig, TomogramCTF


class _MissingWedgeLoss:
    """Noise2Noise loss which also teaches the network to fill the missing wedge.

    Follows IsoNet2. The network first fills the wedge of the input half. Rotating the
    filled patch turns measured frequencies into the wedge, where they are removed
    again: the network has to restore them, and the other half, rotated the same way,
    says what they should be. Only frequencies measured in the other half count.

    The network predicts what the tomogram would be without its CTF: its predictions
    are multiplied by the CTF wherever they stand in for data or are compared with it.
    A frequency the CTF removes counts for nothing in the loss, and is restored only as
    far as it follows from the others.
    """

    def __init__(
        self,
        tilt_ranges: Sequence[tuple[float, float]],
        ctfs: Sequence[TomogramCTF],
        config: MissingWedgeConfig,
        device: torch.device,
    ) -> None:
        self.wedge_loss_weight = config.wedge_loss_weight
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
        self.transfer_functions = torch.stack(
            [_transfer_function(shape, ctf, device=device) for ctf in ctfs]
        )

    def __call__(
        self, predict: Predictor, pairs: PatchPairs, generator: torch.Generator
    ) -> torch.Tensor:
        range_indices = self.range_indices[pairs.image_indices]
        rotation_indices = torch.randint(
            len(self.rotations), (len(pairs.inputs),), generator=generator
        )
        rotations = self.rotations[rotation_indices]
        measured = self.measured[range_indices][:, None]
        rotated_measured = self.rotated_measured[range_indices, rotation_indices]
        rotated_measured = rotated_measured[:, None]

        transfer = self.transfer_functions[pairs.image_indices][:, None]
        inputs = _apply_fourier_filter(pairs.inputs, measured * _phase_flip(transfer))
        with torch.no_grad():
            filling = _apply_fourier_filter(predict(inputs), transfer.abs())
        filling = filling + self._wedge_noise(pairs)
        filled = inputs + _apply_fourier_filter(filling, ~measured)

        rotated_inputs = _apply_fourier_filter(
            _rotate_each(filled, rotations), measured
        )
        rotated_targets = _rotate_each(pairs.targets, rotations)
        predictions = _apply_fourier_filter(predict(rotated_inputs), transfer)
        weights = rotated_measured * torch.where(measured, 1.0, self.wedge_loss_weight)
        return _fourier_weighted_mse(predictions, rotated_targets, weights)

    def _wedge_noise(self, pairs: PatchPairs) -> torch.Tensor:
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
    predictions: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Mean squared error with a weight per frequency.

    With equal weights this is the mean squared error over voxels (Parseval).

    Parameters
    ----------
    predictions, targets : torch.Tensor
        `(..., d, h, w)` volumes.
    weights : torch.Tensor
        `(..., d, h, w // 2 + 1)` weights matching `torch.fft.rfftn`.
    """
    residual = torch.fft.rfftn(predictions - targets, dim=(-3, -2, -1), norm="ortho")
    # frequencies stored once by the rfft but standing for a conjugate pair
    multiplicity = torch.full((weights.shape[-1],), 2.0, device=weights.device)
    multiplicity[0] = 1
    if predictions.shape[-1] % 2 == 0:
        multiplicity[-1] = 1
    weights = weights * multiplicity
    return (weights * residual.abs() ** 2).sum() / weights.sum()
