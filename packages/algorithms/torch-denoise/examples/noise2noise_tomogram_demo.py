"""Denoise a simulated tomogram with Noise2Noise, the way cryoCARE does.

1. **Simulate** a phantom: a slab of randomly placed Gaussian blobs.
2. **Project** it into a tilt series from -60 to +60 degrees with
   :func:`project_3d_to_2d`, using the geometry of a :class:`TiltSeries`.
3. **Split** the dose: add independent noise to two copies of every tilt. These
   stand in for the sums of the odd and even frames of each tilt movie.
4. **Reconstruct** a half-tomogram from each copy with
   :func:`reconstruct_tomogram`, both through the same alignment.
5. **Train** a 3D U-Net to predict one half-tomogram from the other with
   :func:`train_noise2noise_3d`, then denoise both halves and average them.
6. **Score** the plain average of the halves and the denoised average by Fourier
   shell correlation against a tomogram reconstructed from the noise-free tilt
   series. Both share the missing wedge, so the comparison isolates denoising.

Prerequisites::

    uv sync --all-packages --group examples              # matplotlib

Run::

    uv run --no-sync python \
        packages/algorithms/torch-denoise/examples/noise2noise_tomogram_demo.py

Environment:
    ``DEMO_DEVICE``   ``cuda`` if available, else ``cpu`` (default), or any torch
                      device.
    ``DEMO_N_STEPS``  number of training steps (default 1000). A few hundred are
                      enough to see the effect on a CPU.
    ``DEMO_NO_SHOW``  set to skip the interactive window (the PNG is still written).
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch_fourier_shell_correlation import fourier_shell_correlation
from torch_fourier_slice import project_3d_to_2d
from torch_reconstruct_tomogram import reconstruct_tomogram
from torch_tilt_series import TiltSeries

from torch_denoise import Noise2NoiseConfig, denoise_volume_3d, train_noise2noise_3d

DEVICE = torch.device(
    os.environ.get("DEMO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
)
N_STEPS = int(os.environ.get("DEMO_N_STEPS", "1000"))

SIDELENGTH = 128  # phantom box, in voxels (pixel spacing 1 Angstrom)
SLAB_THICKNESS = 32  # voxels in z which contain blobs
N_BLOBS = 200
TILT_ANGLES = torch.arange(-60, 61, 3, dtype=torch.float32)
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


def main() -> None:
    """Simulate, reconstruct, train, denoise and plot."""
    generator = torch.Generator().manual_seed(0)

    # 1-2. simulate a phantom and project it with the tilt series geometry
    phantom = simulate_phantom(generator).to(DEVICE)
    tilt_series = TiltSeries(
        tilt_angles=TILT_ANGLES,
        tilt_axis_angle=torch.tensor(0.0),
        sample_translations=torch.zeros((len(TILT_ANGLES), 2)),
        pixel_spacing=1.0,
        device=DEVICE,
    )
    rotation_matrices = (
        tilt_series.projection_matrices[:, :3, :3] @ tilt_series.tomo2stage[:3, :3]
    )
    clean = project_3d_to_2d(phantom, rotation_matrices)

    # 3. two halves with independent noise
    noise_std = NOISE_LEVEL * float(clean.std())
    odd, even = (
        clean + noise_std * torch.randn(clean.shape, generator=generator).to(DEVICE)
        for _ in range(2)
    )

    # 4. one tomogram per half, plus a noise-free reference
    def reconstruct(images: torch.Tensor) -> torch.Tensor:
        return reconstruct_tomogram(
            tilt_series,
            volume_shape=VOLUME_SHAPE,
            sidelength=32,
            images=images,
            preprocess=False,
        ).to(DEVICE)

    reference, half_a, half_b = (reconstruct(images) for images in (clean, odd, even))
    average = (half_a + half_b) / 2

    # 5. train on the halves, denoise each and average
    config = Noise2NoiseConfig(
        patch_sidelength=32,
        batch_size=8,
        n_steps=N_STEPS,
        depth=2,
        base_channels=16,
        validation_fraction=0.25,
        validation_interval=max(N_STEPS // 10, 1),
    )
    model = train_noise2noise_3d(
        half_a,
        half_b,
        config=config,
        device=DEVICE,
        callback=lambda step, training, validation: print(
            f"step {step:5d}  training loss {training:.4f}  "
            f"validation loss {validation:.4f}"
        ),
    )
    denoised = (denoise_volume_3d(half_a, model) + denoise_volume_3d(half_b, model)) / 2

    # 6. score against the noise-free reconstruction
    fsc_average = fourier_shell_correlation(reference, average).cpu()
    fsc_denoised = fourier_shell_correlation(reference, denoised).cpu()
    frequencies = torch.linspace(0, 0.5, len(fsc_average))
    print(
        f"mean FSC to 0.25 cycles/voxel: average of halves "
        f"{fsc_average[frequencies <= 0.25].mean():.3f}, denoised "
        f"{fsc_denoised[frequencies <= 0.25].mean():.3f}"
    )

    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    z = VOLUME_SHAPE[0] // 2
    for ax, (title, volume) in zip(
        axes[:3],
        [
            ("noise-free reconstruction", reference),
            ("average of halves", average),
            ("Noise2Noise denoised", denoised),
        ],
        strict=True,
    ):
        ax.imshow(volume[z].cpu(), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    axes[3].plot(frequencies, fsc_average, label="average of halves")
    axes[3].plot(frequencies, fsc_denoised, label="denoised")
    axes[3].set_xlabel("spatial frequency (cycles/voxel)")
    axes[3].set_ylabel("FSC to noise-free reconstruction")
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].legend()
    fig.tight_layout()
    out = Path(__file__).with_suffix(".png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    if not os.environ.get("DEMO_NO_SHOW"):
        plt.show()


if __name__ == "__main__":
    main()
