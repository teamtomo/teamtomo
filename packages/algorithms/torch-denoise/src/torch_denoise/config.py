"""Configuration for training and parameters of the CTF."""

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
        returns. `0.999` averages over the last tenth of the steps so far, but at most
        about 1000, because single steps differ a lot in how well they fill the missing
        wedge. `0` disables averaging.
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
    correct_ctf_below_first_peak : bool
        Whether correcting the CTF includes the frequencies below its first peak, which
        it damps the more the lower they are. This gives large features their full
        contrast. `False` leaves these frequencies as they are in the tomogram, as
        IsoNet2 does by default. Only used when a CTF is passed to
        `train_missing_wedge_3d`.
    """

    patch_sidelength: int = Field(default=96, ge=1)
    batch_size: int = Field(default=4, ge=1)
    n_steps: int = Field(default=10_000, ge=1)
    wedge_loss_weight: float = Field(default=10.0, gt=0)
    correct_ctf_below_first_peak: bool = True


class TomogramCTF(BaseModelTeamTomo):
    """Contrast transfer function of a tomogram.

    Attributes
    ----------
    pixel_spacing : float
        Voxel size of the tomogram in Å.
    defocus_um : float
        Mean defocus of the tilt series in µm; positive is underfocus.
    phase_flipped : bool
        Whether the phases were flipped before or during reconstruction, as Warp does.
        `torch-reconstruct-tomogram` doesn't flip them.
    voltage_kv : float
        Acceleration voltage in kV.
    spherical_aberration_mm : float
        Spherical aberration in mm.
    amplitude_contrast : float
        Fraction of amplitude contrast.
    phase_shift_deg : float
        Phase shift of a phase plate in degrees.
    """

    pixel_spacing: float = Field(gt=0)
    defocus_um: float = Field(gt=0)
    phase_flipped: bool
    voltage_kv: float = Field(default=300.0, gt=0)
    spherical_aberration_mm: float = Field(default=2.7, ge=0)
    amplitude_contrast: float = Field(default=0.07, ge=0, lt=1)
    phase_shift_deg: float = 0.0
