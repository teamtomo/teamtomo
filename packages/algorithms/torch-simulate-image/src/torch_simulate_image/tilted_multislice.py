"""Multislice through a tilted specimen, with slices cut along the beam."""

import math
from typing import Literal

import torch
from torch_affine_utils.transforms_3d import Ry, Rz
from torch_ctf import calculate_relativistic_electron_wavelength
from torch_grid_utils import dft_center, fftfreq_norm
from torch_image_interpolation import sample_image_3d
from torch_scattering import fresnel_propagator, interaction_parameter, multislice_step

__all__ = ["tilted_multislice"]

_PLANES_PER_BATCH = 16


def tilted_multislice(
    potential: torch.Tensor,
    tilt_deg: float | int,
    pixel_size: float,
    voltage: float,
    detector_rotation_deg: float | int = 0.0,
    fill_value: float = 0.0,
    padding: int = 0,
    subslices: int = 1,
    interpolation: Literal["trilinear", "nearest"] = "trilinear",
) -> tuple[torch.Tensor, float]:
    """Propagate a plane wave through a tilted specimen by multislice.

    The geometry is that of `tilt_volume`, ``Rz(detector_rotation) @
    Ry(tilt)`` about the volume centre, but the tilted volume is never
    built: each slice is a plane perpendicular to the beam, sampled from the
    untilted `potential` when it is reached. The number of slices grows with
    the tilt to cover the whole specimen, so nothing is cut off at high tilt
    the way the fixed box of `tilt_volume` cuts it off. Slices without
    potential are only propagated, which makes a box with a lot of vacuum
    cheap.

    At zero tilt and detector rotation this equals
    ``torch_scattering.multislice(potential, pixel_size, voltage)``.

    Parameters
    ----------
    potential : torch.Tensor
        Untilted electrostatic potential in volts, shape `(d, h, w)` in
        `(z, y, x)` order. Real for a non-absorbing specimen, complex to
        model absorption.
    tilt_deg : float | int
        Stage tilt about the y axis, in degrees; ``|tilt_deg| < 90``.
    pixel_size : float
        Isotropic voxel spacing in Angstroms: the pixel spacing of the exit
        wave and the slice thickness.
    voltage : float
        Acceleration voltage in kilovolts.
    detector_rotation_deg : float | int
        In-plane rotation from the microscope frame to the detector frame,
        in degrees, about the beam (z) axis, as in `tilt_volume`.
    fill_value : float
        Potential of the medium around the box. It fills the specimen's slab,
        the box's z range extended without limit in x and y, so a tilted ice
        layer stays a layer instead of ending at the box edges; above and
        below the slab is vacuum. Set it to the bulk solvent potential for a
        specimen in ice.
    padding : int
        Pixels added on each side of the `(h, w)` field of view while
        propagating and cropped afterwards, against the wrap-around of the
        periodic Fresnel propagator. 0 keeps the field of view periodic, as
        `torch_scattering.multislice` does.
    subslices : int
        Planes averaged per slice, spread evenly over its thickness. More
        than 1 reduces aliasing along the beam at high tilt.
    interpolation : {"trilinear", "nearest"}
        Sampling mode.

    Returns
    -------
    exit_wave : torch.Tensor
        Complex exit wave in the detector frame, shape `(h, w)`.
    exit_plane_z : float
        Distance in Angstroms from the volume centre down the beam to the
        plane where `exit_wave` lies, one slice past the last slice. It
        changes with the tilt, so to keep a defocus referenced to the
        specimen centre, image the wave at
        ``defocus_um = defocus_at_centre_um + exit_plane_z / 1e4``: an
        underfocus images a plane upstream of the wave.

    Examples
    --------
    >>> for i, tilt in enumerate(range(-60, 63, 3)):
    ...     wave, exit_z = tilted_multislice(
    ...         potential, tilt, pixel_size=4.0, voltage=300.0, fill_value=3.6
    ...     )
    ...     config = MicrographSimulationConfig(
    ...         pixel_size=4.0,
    ...         ctf=CtfConfig(defocus_um=3.0 + exit_z / 1e4, voltage_kv=300.0),
    ...     )
    ...     micrograph = simulate_micrograph(wave, config, draw_index=i)
    """
    _validate(potential, tilt_deg, pixel_size, padding, subslices)
    device = potential.device
    real_dtype = potential.real.dtype
    d, h, w = potential.shape
    centre = dft_center((d, h, w), rfft=False, fftshift=True, device=device)
    centre = centre.to(real_dtype)

    rotation = (Rz(float(detector_rotation_deg)) @ Ry(float(tilt_deg)))[:3, :3]
    # columns: the volume-frame directions of the detector z, y and x axes
    inverse_rotation = rotation.T.to(device=device, dtype=real_dtype)
    beam = inverse_rotation[:, 0]

    height, width = h + 2 * padding, w + 2 * padding
    y = torch.arange(height, device=device, dtype=real_dtype) - padding - centre[1]
    x = torch.arange(width, device=device, dtype=real_dtype) - padding - centre[2]
    yx = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1)
    # volume coordinates of the field of view on the detector plane through
    # the centre; plane s of the beam lies at plane_origin + s * beam
    plane_origin = centre + yx @ inverse_rotation[:, 1:].T

    first, last = _slab_slice_range(plane_origin, beam, d)
    subslice_offsets = (
        torch.arange(subslices, device=device, dtype=real_dtype) + 0.5
    ) / subslices - 0.5

    wavelength = calculate_relativistic_electron_wavelength(voltage * 1e3) * 1e10
    sigma = interaction_parameter(voltage)
    frequencies = fftfreq_norm(
        (height, width), rfft=False, spacing=pixel_size, device=device
    ).to(real_dtype)
    step = fresnel_propagator(frequencies, wavelength, pixel_size)

    wave = torch.ones(
        (height, width),
        dtype=torch.promote_types(real_dtype, torch.complex64),
        device=device,
    )
    empty_slices = 0
    for batch_start in range(first, last + 1, _PLANES_PER_BATCH):
        positions = torch.arange(
            batch_start,
            min(batch_start + _PLANES_PER_BATCH, last + 1),
            device=device,
            dtype=real_dtype,
        )
        planes = _sample_planes(
            potential,
            plane_origin,
            beam,
            positions[:, None] + subslice_offsets,
            fill_value,
            interpolation,
        )
        has_potential = (planes.abs().amax(dim=(-2, -1)) > 0).tolist()
        for plane, occupied in zip(planes, has_potential, strict=True):
            if not occupied:
                empty_slices += 1
                continue
            if empty_slices:
                wave = _propagate(
                    wave, frequencies, wavelength, empty_slices * pixel_size
                )
                empty_slices = 0
            wave = multislice_step(wave, plane, step, sigma, pixel_size)
    if empty_slices:
        wave = _propagate(wave, frequencies, wavelength, empty_slices * pixel_size)

    exit_wave = wave[padding : padding + h, padding : padding + w]
    return exit_wave, (last + 1) * pixel_size


def _validate(
    potential: torch.Tensor,
    tilt_deg: float | int,
    pixel_size: float,
    padding: int,
    subslices: int,
) -> None:
    if potential.ndim != 3:
        raise ValueError(f"potential must have shape (d, h, w), got {potential.shape}")
    if not abs(tilt_deg) < 90:
        raise ValueError(f"tilt_deg must lie in (-90, 90), got {tilt_deg}")
    if not pixel_size > 0:
        raise ValueError(f"pixel_size must be positive, got {pixel_size}")
    if padding < 0:
        raise ValueError(f"padding must be non-negative, got {padding}")
    if subslices < 1:
        raise ValueError(f"subslices must be at least 1, got {subslices}")


def _slab_slice_range(
    plane_origin: torch.Tensor, beam: torch.Tensor, depth: int
) -> tuple[int, int]:
    """First and last slice that overlap the slab in view.

    Voxel i spans ``[i - 0.5, i + 0.5]``, so the slab is
    ``-0.5 <= z <= depth - 0.5``, and slice s spans ``[s - 0.5, s + 0.5]``
    along the beam. A field-of-view pixel's volume z is linear in s,
    ``z = origin_z + s * beam_z`` with ``beam_z = cos(tilt) > 0``, so the
    extremes over the field of view lie at its corners.
    """
    corners = plane_origin[[0, 0, -1, -1], [0, -1, 0, -1], 0]
    beam_z = beam[0]
    entry_s = ((-0.5 - corners) / beam_z).min().item()
    exit_s = ((depth - 0.5 - corners) / beam_z).max().item()
    return math.floor(entry_s - 0.5) + 1, math.ceil(exit_s + 0.5) - 1


def _sample_planes(
    potential: torch.Tensor,
    plane_origin: torch.Tensor,
    beam: torch.Tensor,
    positions: torch.Tensor,
    fill_value: float,
    interpolation: Literal["trilinear", "nearest"],
) -> torch.Tensor:
    """Mean potential of each slice over its subslice planes, `(n, H, W)`.

    `positions` holds the subslice positions along the beam, `(n, subslices)`.
    Voxel i spans ``[i - 0.5, i + 0.5]``: the outer half voxel takes the edge
    value, so a box of n voxels is n voxels thick at any tilt.
    """
    coordinates = plane_origin + positions[..., None, None, None] * beam
    last_index = torch.tensor(potential.shape, device=potential.device) - 1
    in_box = torch.logical_and(
        coordinates >= -0.5, coordinates <= last_index + 0.5
    ).all(dim=-1)
    on_grid = torch.clamp(coordinates, min=torch.zeros_like(last_index), max=last_index)
    samples = sample_image_3d(potential - fill_value, on_grid, interpolation) * in_box
    if fill_value != 0:
        z = coordinates[..., 0]
        in_slab = torch.logical_and(z >= -0.5, z <= last_index[0] + 0.5)
        samples = samples + fill_value * in_slab
    return samples.mean(dim=1)


def _propagate(
    wave: torch.Tensor,
    frequencies: torch.Tensor,
    wavelength: float,
    distance: float,
) -> torch.Tensor:
    propagator = fresnel_propagator(frequencies, wavelength, distance)
    return torch.fft.ifft2(torch.fft.fft2(wave) * propagator)
