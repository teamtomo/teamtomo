# torch-denoise

Noise2Noise denoising of cryo-EM images and cryo-ET tomograms in PyTorch.

A U-Net is trained to predict one noisy half of your data from the other: for example, a tomogram reconstructed from the odd frames of each tilt movie from one reconstructed from the even frames. Noise is independent between the halves and can't be predicted, so the network learns to output the signal. This is the approach of [cryoCARE](https://github.com/juglab/cryoCARE_pip) and Warp's Noise2Map. Training is self-supervised and per dataset; there are no pretrained weights.

Training and denoising work in 2D (micrographs) and 3D (tomograms), on `torch.Tensor`s.

## Installation

```bash
pip install torch-denoise
```

## Usage

```python
from torch_denoise import Noise2NoiseConfig, denoise_volume_3d, train_noise2noise_3d

# half_a, half_b: (d, h, w) tomograms from the odd and even frame sums
model = train_noise2noise_3d(half_a, half_b, config=Noise2NoiseConfig(), device="cuda")

# denoise each half and average, rather than denoising the sum of the halves
denoised = (denoise_volume_3d(half_a, model) + denoise_volume_3d(half_b, model)) / 2

model.save("noise2noise.pt")  # Noise2NoiseModel.load("noise2noise.pt") later
```

`train_noise2noise_2d` and `denoise_image_2d` work the same way on `(..., h, w)` images. Both training functions also accept sequences of images or volumes (several tomograms of a dataset, for example), which may differ in shape.

Things to know:

- **Denoise the halves, not their sum.** The sum has half the noise variance of either half, so it doesn't look like what the network was trained on. Average the two denoised halves instead.
- **Validation.** By default the last 10% of each image along its last axis is held out for validation, and the network with the lowest validation loss is returned. That strip must be at least `patch_sidelength` wide; set `validation_fraction=0` to train on everything.
- **Normalization.** Mean and standard deviation are computed jointly over both halves, stored with the model and reused when denoising.
- **Augmentation.** 2D patches are flipped and rotated by multiples of 90 degrees. 3D patches are only flipped, because 90 degree rotations would move the missing wedge of a tomogram.
- **Memory.** The defaults (64³ patches, batches of 16, 32 base channels) follow cryoCARE and are sized for a GPU. Lower `batch_size` or `base_channels`, or set `mixed_precision=True`, if you run out. Denoising tiles the input into overlapping patches; pass a larger `patch_sidelength` and `batch_size` to `denoise_*` to speed it up.

## Preparing the two halves

**Tomograms.** Motion-correct each tilt movie (`torch-motion-correction`), sum its odd and even frames separately, and reconstruct both stacks through the same alignment with `torch-reconstruct-tomogram`:

```python
half_a = reconstruct_tomogram(tilt_series, volume_shape, sidelength=64, images=odd_sums)
half_b = reconstruct_tomogram(tilt_series, volume_shape, sidelength=64, images=even_sums)
```

**Micrographs.** Motion-correct the movie, then sum its odd and even frames (`frames[0::2]`, `frames[1::2]`), dose-weighting each subset with `torch_fourier_filter.dose_weight.dose_weight_2d`.

## Example

[`examples/noise2noise_tomogram_demo.py`](examples/noise2noise_tomogram_demo.py) simulates a tilt series with independent noise in two halves, reconstructs two half-tomograms, trains on them and compares the result to a noise-free reconstruction by Fourier shell correlation.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
