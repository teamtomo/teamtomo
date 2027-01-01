"""Configuration for training."""

from pydantic import Field
from torch_noise2noise import Noise2NoiseConfig


class MissingWedgeConfig(Noise2NoiseConfig):
    """Network and training options for denoising and filling the missing wedge.

    Takes every option of `Noise2NoiseConfig`. By default it uses fewer but larger
    patches per step, because the wedge is filled from the context a patch gives, and
    10,000 steps, after which filling no longer improved for up to eight tomograms. It
    also takes:

    Attributes
    ----------
    wedge_loss_weight : float
        Weight in the loss of the frequencies the network has to fill in, relative to
        those it only has to denoise. Too low and little is filled in real tomograms;
        too high and denoising suffers.
    """

    patch_sidelength: int = Field(default=96, ge=1)
    batch_size: int = Field(default=4, ge=1)
    n_steps: int = Field(default=10_000, ge=1)
    wedge_loss_weight: float = Field(default=10.0, gt=0)
