"""A dataclass of CTF parameters, for one image or a stack of images."""

from dataclasses import dataclass, fields, replace

import torch


@dataclass
class CTF:
    """CTF parameters of an image, or of a stack of images such as a tilt series.

    Every parameter is a tensor: a scalar for one image, or one value per image,
    e.g. `(n_tilts,)` for a tilt series. Scalars are shared by all images.

    Attributes
    ----------
    defocus_um : torch.Tensor
        Defocus in micrometers, positive is underfocused.
    voltage_kev : torch.Tensor
        Acceleration voltage in kilovolts (kV).
    spherical_aberration_mm : torch.Tensor
        Spherical aberration in millimeters (mm).
    amplitude_contrast_fraction : torch.Tensor
        Fraction of amplitude contrast (value in range [0, 1]).
    phase_shift_degrees : torch.Tensor
        Angle of phase shift applied to CTF in degrees.
    envelope_B : torch.Tensor | None
        B-factor of the CTF envelope in Angströms squared (Å²), if known.

    The parameters map onto those of `calculate_ctf_1d` and `calculate_ctf_2d`
    (`defocus`, `voltage`, `spherical_aberration`, `amplitude_contrast`,
    `phase_shift`), which apply no envelope.
    """

    defocus_um: torch.Tensor
    voltage_kev: torch.Tensor
    spherical_aberration_mm: torch.Tensor
    amplitude_contrast_fraction: torch.Tensor
    phase_shift_degrees: torch.Tensor
    envelope_B: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "CTF":
        """A new CTF with every tensor on the device."""
        return replace(
            self,
            **{
                field.name: value.to(device)
                for field in fields(self)
                if (value := getattr(self, field.name)) is not None
            },
        )
