"""Configuration for training and parameters of the CTF."""

from pydantic import Field
from teamtomo_basemodel import BaseModelTeamTomo
from torch_noise2noise_denoising import Noise2NoiseConfig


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
