"""Configuration for training."""

from typing import Self

from pydantic import Field, model_validator
from teamtomo_basemodel import BaseModelTeamTomo


class Noise2NoiseConfig(BaseModelTeamTomo):
    """Network and training options for Noise2Noise denoising.

    The defaults follow cryoCARE: 20,000 steps of batches of 16 patches and a U-Net of
    depth 3. The learning rate is half of cryoCARE's, at which training can blow up.

    Attributes
    ----------
    patch_sidelength : int
        Sidelength of the square (2D) or cubic (3D) training patches, in pixels.
        Must be divisible by `2 ** depth`.
    batch_size : int
        Number of patch pairs per training step.
    n_steps : int
        Number of training steps.
    learning_rate : float
        Learning rate of the Adam optimizer.
    averaging_decay : float
        Decay per step of the running average of the weights, which is what training
        returns, because the weights keep jumping around from step to step. `0.999`
        averages over the last tenth of the steps so far, but at most about 1000. `0`
        disables averaging.
    depth : int
        Number of downsampling steps in the U-Net.
    base_channels : int
        Number of channels at the first level of the U-Net.
    residual : bool
        Whether the U-Net adds its input to its output.
    validation_fraction : float
        Fraction of each image, along its last axis, held out for validation.
        `0` disables validation, in which case the final network is returned.
    validation_interval : int
        Number of training steps between validation evaluations.
    n_validation_patches : int
        Number of patch pairs in the validation set.
    seed : int
        Seed for network initialization and patch sampling.
    mixed_precision : bool
        Whether to run the network in bfloat16, which is about twice as fast and takes
        half the memory. Only has an effect on CUDA GPUs which support it.
    """

    patch_sidelength: int = Field(default=64, ge=1)
    batch_size: int = Field(default=16, ge=1)
    n_steps: int = Field(default=20_000, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0)
    averaging_decay: float = Field(default=0.999, ge=0, lt=1)
    depth: int = Field(default=3, ge=1)
    base_channels: int = Field(default=32, ge=1)
    residual: bool = False
    validation_fraction: float = Field(default=0.1, ge=0, lt=0.5)
    validation_interval: int = Field(default=200, ge=1)
    n_validation_patches: int = Field(default=64, ge=1)
    seed: int = 0
    mixed_precision: bool = True

    @model_validator(mode="after")
    def _patch_fits_unet(self) -> Self:
        factor = 2**self.depth
        if self.patch_sidelength % factor != 0:
            raise ValueError(
                f"patch_sidelength ({self.patch_sidelength}) must be divisible by "
                f"2 ** depth ({factor})."
            )
        return self
