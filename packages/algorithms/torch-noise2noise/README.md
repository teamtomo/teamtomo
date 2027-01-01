# torch-noise2noise

Noise2Noise denoising of cryo-EM images and cryo-ET tomograms in PyTorch.

A U-Net is trained to predict one noisy half of your data from the other: for example, a tomogram reconstructed from the odd frames of each tilt movie from one reconstructed from the even frames. Noise is independent between the halves and can't be predicted, so the network learns to output the signal. Training is self-supervised and per dataset; there are no pretrained weights.

Training and denoising work in 2D (micrographs) and 3D (tomograms), on `torch.Tensor`s.

## Installation

```bash
pip install torch-noise2noise
```

## Usage

```python
from torch_noise2noise import (
    Noise2NoiseConfig,
    denoise_volume_3d,
    train_noise2noise_3d,
)

# half_a, half_b: (d, h, w) tomograms from the odd and even frame sums
model = train_noise2noise_3d(half_a, half_b, config=Noise2NoiseConfig(), device="cuda")

# denoise each half and average, rather than denoising the sum of the halves
denoised = (denoise_volume_3d(half_a, model) + denoise_volume_3d(half_b, model)) / 2

model.save("noise2noise.pt")  # Noise2NoiseModel.load("noise2noise.pt") later
```

`train_noise2noise_2d` and `denoise_image_2d` work the same way on `(..., h, w)` images. Both training functions also accept sequences of images or volumes (several tomograms of a dataset, for example), which may differ in shape.

### Things to know

- **Denoise the halves, not their sum.** The sum has half the noise variance of either half, so it doesn't look like what the network was trained on. Average the two denoised halves instead.
- **The missing wedge stays empty.** Features in a denoised tomogram are as stretched along z as they were before. To fill it too, use `ttts-noise2noise-and-wedge-filling`.
- **Training length.** Training takes 20,000 steps by default; 10,000 were enough for one cellular tomogram. The network that is returned is a running average over recent steps.
- **Validation.** By default the last 10% of each image along its last axis is held out for validation, and the network with the lowest validation loss is returned. That strip must be at least `patch_sidelength` wide; set `validation_fraction=0` to train on everything.
- **Normalization.** Mean and standard deviation are computed jointly over both halves, stored with the model and reused when denoising.
- **Augmentation.** 2D patches are flipped and rotated by multiples of 90 degrees. 3D patches are only flipped in the ways that keep the missing wedge of a tomogram in place for any range of tilts around y: along y, and along z and x together.
- **Speed.** Train on a GPU. Nearly all of the time goes into the network itself. On CUDA GPUs which support it, the network runs in bfloat16; set `mixed_precision=False` for float32, which takes about twice as long. Tomograms can stay on the CPU at almost no cost.
- **Memory.** The defaults (64³ patches in batches of 16, 32 base channels) are sized for a GPU. Lower `batch_size` or `base_channels` if you run out.

### Building on it

`train_network` is the training loop of `train_noise2noise_*` with a loss of your own, and `apply_network` the tiling of `denoise_*` with your own preparation of the patches. [`ttts-noise2noise-and-wedge-filling`](https://github.com/teamtomo/teamtomo/tree/main/packages/algorithms/ttts-noise2noise-and-wedge-filling) uses them to also fill the missing wedge of tomograms and correct their CTF.

## Preparing the two halves

**Tomograms.** Motion-correct each tilt movie (`torch-motion-correction`), sum its odd and even frames separately, and reconstruct both stacks through the same alignment with `torch-reconstruct-tomogram`:

```python
half_a = reconstruct_tomogram(tilt_series, volume_shape, sidelength=64, images=odd_sums)
half_b = reconstruct_tomogram(tilt_series, volume_shape, sidelength=64, images=even_sums)
```

**Micrographs.** Motion-correct the movie, then sum its odd and even frames (`frames[0::2]`, `frames[1::2]`), dose-weighting each subset with `torch_fourier_filter.dose_weight.dose_weight_2d`.

## Example

[`examples/denoise_tomogram.py`](examples/denoise_tomogram.py) simulates a tilt series with independent noise in two halves, reconstructs two half-tomograms, denoises them and compares the result to the phantom.

## Credits

- Noise2Noise training: Lehtinen *et al.* (2018), *Noise2Noise: Learning Image Restoration without Clean Data*, ICML. [arXiv:1803.04189](https://arxiv.org/abs/1803.04189)
- Its use on tomograms from the halves of each tilt movie, and the starting point for the network and its training options: Buchholz *et al.* (2019), *Cryo-CARE: Content-Aware Image Restoration for Cryo-Transmission Electron Microscopy Data*, ISBI. [arXiv:1810.05420](https://arxiv.org/abs/1810.05420)

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
