"""An exposure: the dose-fractionated frames of one exposure and their metadata."""

from dataclasses import dataclass

import torch


@dataclass
class Exposure:
    """The frames of one dose-fractionated exposure and their metadata.

    Motion correction turns an exposure into a micrograph, as reconstruction turns
    a tilt series into a tomogram.

    Parameters
    ----------
    frames : torch.Tensor
        ``(t, h, w)`` frames, row 0 at the bottom (as IMOD displays them).
    pixel_spacing : float
        Pixel spacing in Angstroms.
    dose_per_frame : float
        Electron dose per frame in electrons per square Angstrom.
    pre_exposure : float
        Dose the specimen received before this exposure, in electrons per square
        Angstrom (e.g. from earlier images of a tilt series). Default 0.
    voltage : float
        Acceleration voltage in kV. Default 300.
    """

    frames: torch.Tensor
    pixel_spacing: float
    dose_per_frame: float
    pre_exposure: float = 0.0
    voltage: float = 300.0

    def __post_init__(self) -> None:
        """Check the frames' shape and the metadata's ranges."""
        if self.frames.ndim != 3:
            raise ValueError(
                f"frames must be (t, h, w), got shape {tuple(self.frames.shape)}"
            )
        if self.pixel_spacing <= 0:
            raise ValueError(f"pixel_spacing must be > 0, got {self.pixel_spacing}")
        if self.dose_per_frame < 0 or self.pre_exposure < 0:
            raise ValueError("dose_per_frame and pre_exposure must be >= 0")
        if self.voltage <= 0:
            raise ValueError(f"voltage must be > 0, got {self.voltage}")

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        return self.frames.shape[0]

    @property
    def total_dose(self) -> float:
        """Dose at the end of the exposure, pre-exposure included."""
        return self.pre_exposure + self.n_frames * self.dose_per_frame
