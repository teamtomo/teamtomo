"""The contrast transfer function of a tomogram as a 3D Fourier filter."""

import torch
from torch_cryo_image_models import TiltSeries, calculate_defocus_at_points
from torch_ctf import calculate_total_phase_shift
from torch_grid_utils import fftfreq_norm


@torch.no_grad()
def _transfer_function(
    image_shape: tuple[int, int, int],
    tilt_series: TiltSeries,
    pixel_spacing: float,
    phase_flipped: bool,
    device: torch.device | None = None,
) -> torch.Tensor:
    """What the microscope has done to each frequency of a tomogram.

    The mean defocus at the centre of the tomogram is taken for all tilts and the whole
    volume, so the function only depends on the distance from the origin and is
    unchanged by rotations. Frequencies below the first peak of the CTF count as fully
    transferred: the CTF damps large features there but doesn't distort them, so they
    are left as they are in the tomogram.

    Parameters
    ----------
    image_shape : tuple[int, int, int]
        `(d, h, w)` shape of the volume.
    tilt_series : TiltSeries
        Tilt series of the tomogram, with its `ctf`.
    pixel_spacing : float
        Voxel size of the tomogram in Å.
    phase_flipped : bool
        Whether the phases have been flipped in the tomogram already, in which case the
        function is positive.
    device : torch.device | None
        Device of the filter.

    Returns
    -------
    transfer_function : torch.Tensor
        `(d, h, w // 2 + 1)` filter matching `torch.fft.rfftn`, between -1 and 1.
        It is positive up to the first zero, so dividing by it keeps the contrast.
    """
    ctf = tilt_series.ctf
    if ctf is None:
        raise ValueError("the CTF of the tilt series is unknown: set tilt_series.ctf.")
    centre = torch.zeros((1, 3), device=tilt_series.device)
    defocus = calculate_defocus_at_points(tilt_series, centre).mean()
    if defocus <= 0:
        raise ValueError(
            f"the mean defocus of the tilt series must be positive (underfocus), got "
            f"{float(defocus):.3g} micrometers."
        )
    frequencies = fftfreq_norm(image_shape=image_shape, rfft=True, device=device)
    phase = -calculate_total_phase_shift(
        defocus_um=defocus.to(frequencies),
        voltage_kv=ctf.voltage_kev.mean().to(frequencies),
        spherical_aberration_mm=ctf.spherical_aberration_mm.mean().to(frequencies),
        phase_shift_degrees=ctf.phase_shift_degrees.mean().to(frequencies),
        amplitude_contrast_fraction=ctf.amplitude_contrast_fraction.mean().to(
            frequencies
        ),
        fftfreq_grid_angstrom_squared=(frequencies / pixel_spacing) ** 2,
    )
    transfer = torch.where(phase < torch.pi / 2, 1.0, torch.sin(phase))
    return transfer.abs() if phase_flipped else transfer


def _phase_flip(transfer_function: torch.Tensor) -> torch.Tensor:
    """Filter of 1 and -1 which makes a transfer function positive everywhere."""
    return torch.where(transfer_function < 0, -1.0, 1.0)
