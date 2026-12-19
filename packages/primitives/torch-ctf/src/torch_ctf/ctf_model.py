"""A dataclass of CTF parameters, for one image or a stack of images."""

from dataclasses import dataclass, field, fields, replace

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
    astigmatism_um : torch.Tensor
        Astigmatism in micrometers, `(defocus_u - defocus_v) / 2`, so that
        `defocus_um` is the mean defocus. May be negative, which is the same as
        the positive value with the angle turned by 90 degrees. Default 0.
    astigmatism_angle_degrees : torch.Tensor
        Direction of `defocus_u` in degrees: 0 along x (the last image axis,
        columns), positive towards +y (increasing row index). Default 0.

    The parameters map onto those of `calculate_ctf_1d` and `calculate_ctf_2d`
    (`defocus`, `voltage`, `spherical_aberration`, `amplitude_contrast`,
    `phase_shift`, and for 2D `astigmatism`, `astigmatism_angle`), which apply
    no envelope.
    """

    defocus_um: torch.Tensor
    voltage_kev: torch.Tensor
    spherical_aberration_mm: torch.Tensor
    amplitude_contrast_fraction: torch.Tensor
    phase_shift_degrees: torch.Tensor
    envelope_B: torch.Tensor | None = None
    astigmatism_um: torch.Tensor = field(default_factory=lambda: torch.tensor(0.0))
    astigmatism_angle_degrees: torch.Tensor = field(
        default_factory=lambda: torch.tensor(0.0)
    )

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
