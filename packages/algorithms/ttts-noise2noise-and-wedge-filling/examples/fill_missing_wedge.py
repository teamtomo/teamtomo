"""Fill the missing wedge of a simulated tomogram and correct its CTF.

1. **Simulate** a phantom: a slab of randomly placed Gaussian blobs.
2. **Project** it into a tilt series from -60 to +60 degrees with
   :func:`project_3d_to_2d`, using the geometry of a :class:`TiltSeries`, and apply
   the CTF of a microscope to the projections.
3. **Split** the dose: add independent noise to two copies of every tilt. These
   stand in for the sums of the odd and even frames of each tilt movie.
4. **Reconstruct** a half-tomogram from each copy with
   :func:`reconstruct_tomogram`, both through the same alignment.
5. **Train** a 3D U-Net to predict one half-tomogram from the other with
   :func:`train_noise2noise_3d`, as in cryoCARE, and another which also fills the
   missing wedge and corrects the CTF with :func:`train_missing_wedge_3d`, as in
   IsoNet2. Apply each to both halves and average.
6. **Score** the results against the phantom, separately at the frequencies which the
   tilt series measured and at those in its missing wedge, where the reconstruction
   holds nothing.

Prerequisites::

    uv sync --all-packages --group examples              # matplotlib

Run::

    uv run --no-sync python \
        packages/algorithms/ttts-noise2noise-and-wedge-filling/examples/fill_missing_wedge.py

Environment:
    ``DEMO_DEVICE``   ``cuda`` if available, else ``cpu`` (default), or any torch
                      device.
    ``DEMO_N_STEPS``  number of training steps per network (default 1000). A few
                      hundred are enough to see the effect on a CPU.
    ``DEMO_NO_SHOW``  set to skip the interactive window (the PNG is still written).
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch_ctf import calculate_ctf_2d
from torch_fourier_slice import project_3d_to_2d
from torch_grid_utils import fftfreq_grid
from torch_noise2noise_denoising import (
    Noise2NoiseConfig,
    denoise_volume_3d,
    train_noise2noise_3d,
)
from torch_reconstruct_tomogram import reconstruct_tomogram
from torch_tilt_series import TiltSeries

from ttts_noise2noise_and_wedge_filling import (
    MissingWedgeConfig,
    TomogramCTF,
    fill_missing_wedge_3d,
    train_missing_wedge_3d,
)

DEVICE = torch.device(
    os.environ.get("DEMO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
)
N_STEPS = int(os.environ.get("DEMO_N_STEPS", "1000"))

SIDELENGTH = 128  # phantom box, in voxels
SLAB_THICKNESS = 32  # voxels in z which contain blobs
N_BLOBS = 200
TILT_ANGLES = torch.arange(-60, 61, 3, dtype=torch.float32)
# its first zero is at 0.144 cycles per voxel, within the resolution of the phantom
CTF = TomogramCTF(pixel_spacing=5.0, defocus_um=6.0, phase_flipped=False)
NOISE_LEVEL = 3.0  # noise standard deviation per half, relative to the signal's
VOLUME_SHAPE = (48, SIDELENGTH, SIDELENGTH)  # reconstructed tomogram, (d, h, w)


def simulate_phantom(generator: torch.Generator) -> torch.Tensor:
    """A cube which is empty apart from a slab of Gaussian blobs."""
    grid = (
        torch.stack(
            torch.meshgrid(*[torch.arange(SIDELENGTH)] * 3, indexing="ij"), dim=-1
        ).float()
        - SIDELENGTH // 2
    )
    lateral_extent = SIDELENGTH / 3
    extent = torch.tensor([SLAB_THICKNESS / 2, lateral_extent, lateral_extent])
    centers = (2 * torch.rand((N_BLOBS, 3), generator=generator) - 1) * extent
    sigmas = 1.5 + 2.5 * torch.rand(N_BLOBS, generator=generator)
    phantom = torch.zeros((SIDELENGTH,) * 3)
    for center, sigma in zip(centers, sigmas, strict=True):
        distance_sq = torch.sum((grid - center) ** 2, dim=-1)
        phantom += torch.exp(-distance_sq / (2 * sigma**2))
    return phantom


def apply_ctf(images: torch.Tensor) -> torch.Tensor:
    """Projections as the microscope gives them, but with dense features kept bright."""
    ctf = calculate_ctf_2d(
        defocus=torch.tensor(CTF.defocus_um, device=images.device),
        astigmatism=0,
        astigmatism_angle=0,
        voltage=CTF.voltage_kv,
        spherical_aberration=CTF.spherical_aberration_mm,
        amplitude_contrast=CTF.amplitude_contrast,
        phase_shift=CTF.phase_shift_deg,
        pixel_size=CTF.pixel_spacing,
        image_shape=tuple(images.shape[-2:]),
        rfft=True,
        fftshift=False,
    )
    return torch.fft.irfft2(torch.fft.rfft2(images) * -ctf, s=images.shape[-2:])


def correlations(volume: torch.Tensor, truth: torch.Tensor) -> tuple[float, float]:
    """Correlation with the truth at measured frequencies and in the missing wedge."""
    kz, ky, kx = fftfreq_grid(volume.shape, rfft=True, device=volume.device).unbind(-1)
    measured = kz.abs() <= kx.abs() * torch.tan(torch.deg2rad(TILT_ANGLES.max()))
    norm = torch.sqrt(kz**2 + ky**2 + kx**2)
    band = (norm > 0.02) & (norm < 0.25)
    a, b = torch.fft.rfftn(volume), torch.fft.rfftn(truth)

    def correlation(mask: torch.Tensor) -> float:
        x, y = a[mask & band], b[mask & band]
        return float((x * y.conj()).real.sum() / (x.norm() * y.norm()))

    return correlation(measured), correlation(~measured)


def main() -> None:
    """Simulate, reconstruct, train, denoise and plot."""
    generator = torch.Generator().manual_seed(0)

    # 1-2. simulate a phantom and project it with the tilt series geometry
    phantom = simulate_phantom(generator).to(DEVICE)
    tilt_series = TiltSeries(
        tilt_angles=TILT_ANGLES,
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((len(TILT_ANGLES), 2)),
        pixel_spacing=CTF.pixel_spacing,
        device=DEVICE,
    )
    rotation_matrices = (
        tilt_series.projection_matrices[:, :3, :3] @ tilt_series.tomo2stage[:3, :3]
    )
    clean = apply_ctf(project_3d_to_2d(phantom, rotation_matrices))

    # 3. two halves with independent noise
    noise_std = NOISE_LEVEL * float(clean.std())
    odd, even = (
        clean + noise_std * torch.randn(clean.shape, generator=generator).to(DEVICE)
        for _ in range(2)
    )

    # 4. one tomogram per half
    half_a, half_b = (
        reconstruct_tomogram(
            tilt_series,
            volume_shape=VOLUME_SHAPE,
            sidelength=32,
            images=images,
            preprocess=False,
        ).to(DEVICE)
        for images in (odd, even)
    )

    # 5. train on the halves, apply to each and average
    options = {
        "patch_sidelength": 32,
        "batch_size": 8,
        "n_steps": N_STEPS,
        "depth": 2,
        "base_channels": 16,
        "validation_fraction": 0.25,
        "validation_interval": max(N_STEPS // 5, 1),
    }

    def report(step: int, training_loss: float, validation_loss: float | None) -> None:
        print(
            f"step {step:5d}  training {training_loss:.4f}  val {validation_loss:.4f}"
        )

    print("Noise2Noise")
    model = train_noise2noise_3d(
        half_a, half_b, config=Noise2NoiseConfig(**options), callback=report
    )
    denoised = (denoise_volume_3d(half_a, model) + denoise_volume_3d(half_b, model)) / 2

    print("Noise2Noise, missing wedge and CTF")
    tilt_range = (float(TILT_ANGLES.min()), float(TILT_ANGLES.max()))
    model = train_missing_wedge_3d(
        half_a,
        half_b,
        tilt_range,
        CTF,
        config=MissingWedgeConfig(**options),
        callback=report,
    )
    filled = (
        fill_missing_wedge_3d(half_a, model, tilt_range, CTF)
        + fill_missing_wedge_3d(half_b, model, tilt_range, CTF)
    ) / 2

    # 6. score against the part of the phantom which was reconstructed
    margin = (SIDELENGTH - VOLUME_SHAPE[0]) // 2
    truth = phantom[margin:-margin]
    volumes = {
        "average of halves": (half_a + half_b) / 2,
        "Noise2Noise": denoised,
        "wedge filled, CTF corrected": filled,
    }
    for name, volume in volumes.items():
        measured, wedge = correlations(volume, truth)
        print(f"{name:27s} measured {measured:.3f}  missing wedge {wedge:.3f}")

    fig, axes = plt.subplots(2, 4, figsize=(14, 5.5), height_ratios=(8, 3))
    for column, (name, volume) in zip(
        axes.T, {"phantom": truth, **volumes}.items(), strict=True
    ):
        column[0].imshow(volume[VOLUME_SHAPE[0] // 2].cpu(), cmap="gray")
        column[0].set_title(name)
        column[1].imshow(volume[:, SIDELENGTH // 2].cpu(), cmap="gray")
    for ax, label in zip(axes[:, 0], ("xy slice", "xz slice"), strict=True):
        ax.set_ylabel(label)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.tight_layout()
    out = Path(__file__).with_suffix(".png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    if not os.environ.get("DEMO_NO_SHOW"):
        plt.show()


if __name__ == "__main__":
    main()
