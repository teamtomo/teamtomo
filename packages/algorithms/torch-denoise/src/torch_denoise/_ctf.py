"""The contrast transfer function of a tomogram as a 3D Fourier filter."""

import torch
from torch_ctf import calculate_total_phase_shift
from torch_grid_utils import fftfreq_norm

from torch_denoise.config import TomogramCTF


def _transfer_function(
    image_shape: tuple[int, int, int],
    ctf: TomogramCTF,
    correct_below_first_peak: bool,
    device: torch.device | None = None,
) -> torch.Tensor:
    """What the microscope has done to each frequency of a tomogram.

    The same defocus is assumed for all tilts and the whole volume, so the function
    only depends on the distance from the origin and is unchanged by rotations.

    Parameters
    ----------
    image_shape : tuple[int, int, int]
        `(d, h, w)` shape of the volume.
    ctf : TomogramCTF
        Parameters of the CTF. Phases which have been flipped in the tomogram already
        are positive here.
    correct_below_first_peak : bool
        If `False`, frequencies below the first peak of the CTF count as fully
        transferred.
    device : torch.device | None
        Device of the filter.

    Returns
    -------
    transfer_function : torch.Tensor
        `(d, h, w // 2 + 1)` filter matching `torch.fft.rfftn`, between -1 and 1.
        It is positive up to the first zero, so dividing by it keeps the contrast.
    """
    frequencies = fftfreq_norm(image_shape=image_shape, rfft=True, device=device)
    phase = -calculate_total_phase_shift(
        defocus_um=torch.tensor(ctf.defocus_um, device=device),
        voltage_kv=torch.tensor(ctf.voltage_kv, device=device),
        spherical_aberration_mm=torch.tensor(
            ctf.spherical_aberration_mm, device=device
        ),
        phase_shift_degrees=torch.tensor(ctf.phase_shift_deg, device=device),
        amplitude_contrast_fraction=torch.tensor(ctf.amplitude_contrast, device=device),
        fftfreq_grid_angstrom_squared=(frequencies / ctf.pixel_spacing) ** 2,
    )
    transfer = torch.sin(phase)
    if not correct_below_first_peak:
        transfer = torch.where(phase < torch.pi / 2, 1.0, transfer)
    return transfer.abs() if ctf.phase_flipped else transfer


def _phase_flip(transfer_function: torch.Tensor) -> torch.Tensor:
    """Filter of 1 and -1 which makes a transfer function positive everywhere."""
    return torch.where(transfer_function < 0, -1.0, 1.0)
