# torch-denoise

Denoising of cryo-EM images and cryo-ET tomograms in PyTorch, with optional filling of the missing wedge and CTF correction.

A U-Net is trained to predict one noisy half of your data from the other: for example, a tomogram reconstructed from the odd frames of each tilt movie from one reconstructed from the even frames. Noise is independent between the halves and can't be predicted, so the network learns to output the signal. This is the approach of [cryoCARE](https://github.com/juglab/cryoCARE_pip) and Warp's Noise2Map. Training is self-supervised and per dataset; there are no pretrained weights.

Training and denoising work in 2D (micrographs) and 3D (tomograms), on `torch.Tensor`s. For tomograms, the network can also learn to fill the missing wedge and to correct the CTF, as in [IsoNet2](https://github.com/IsoNet-cryoET/IsoNet2).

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

### Filling the missing wedge

```python
from torch_denoise import fill_missing_wedge_3d, train_missing_wedge_3d

# lowest and highest tilt angle in degrees, around the y axis of the tomogram
tilt_range = (-60, 60)
model = train_missing_wedge_3d(half_a, half_b, tilt_range, device="cuda")
filled = (
    fill_missing_wedge_3d(half_a, model, tilt_range)
    + fill_missing_wedge_3d(half_b, model, tilt_range)
) / 2
```

This denoises as above and fills the wedge in one go. During training the network fills the wedge of a patch, the filled patch is rotated so that measured frequencies end up in the wedge, and the network has to restore them from the rest. The other half, rotated the same way, says what they should be.

- **What is filled in is a prediction.** It comes from what similar structures look like in other orientations, not from data. Use it to look at tomograms, segment them or pick particles, not to measure or average structures.
- **Tilt range.** Pass one `(lowest, highest)` pair for all tomograms or one per tomogram. For tomograms from `torch-reconstruct-tomogram` these are the lowest and highest of `tilt_series.tilt_angles`. In general, a tilt of `angle` measures the frequencies with `kz / kx = tan(angle)`. If a tomogram is flipped along z compared with its tilt angles, so is the sign of its range. With an asymmetric range a wrong sign puts the wedge in the wrong place: check that the power spectrum of the tomogram is empty where you say it is.

### Correcting the CTF

Pass the CTF of the tomograms and the same network also corrects it:

```python
from torch_denoise import TomogramCTF

ctf = TomogramCTF(pixel_spacing=6.5, defocus_um=4.4, phase_flipped=False)
model = train_missing_wedge_3d(half_a, half_b, tilt_range, ctf=ctf, device="cuda")
filled = fill_missing_wedge_3d(half_a, model, tilt_range, ctf=ctf)  # and half_b
```

The network then predicts the tomogram without its CTF. In training, its predictions are multiplied by the CTF before they are compared with the other half, as in the `network` mode of IsoNet2. Around the zeros of the CTF there is no data, so what appears there is a prediction, as in the wedge.

- **Phases.** `phase_flipped` says whether the phases of the tomogram were flipped before or during reconstruction, as Warp does. If not, `torch-denoise` flips them. A wrong value isn't detected and gives wrong structure beyond the first zero.
- **One defocus per tomogram.** Use the mean defocus of the tilt series, or pass one `TomogramCTF` per tomogram to `train_missing_wedge_3d`. Astigmatism and the change of defocus through the sample are ignored.
- **Large features.** The CTF damps low frequencies, the more the lower they are, which is why large features have so little contrast in a tomogram. This is corrected too, so expect much stronger contrast. `MissingWedgeConfig(correct_ctf_below_first_peak=False)` only corrects frequencies beyond the first peak of the CTF, as IsoNet2 does by default, and leaves large features as they are.

### Things to know

- **Denoise the halves, not their sum.** The sum has half the noise variance of either half, so it doesn't look like what the network was trained on. Average the two denoised halves instead.
- **Training length.** The network that training returns is a running average over recent steps, because single steps differ a lot in how well they fill the missing wedge. `train_missing_wedge_3d` takes 10,000 steps by default. On cellular tomograms of 256 × 818 × 1152 voxels, filling stopped improving after about 5000 steps with one tomogram and 8000 to 10,000 with eight, and then stayed the same; with a crop of 256 × 448 × 448 voxels it was best after 2000 to 3000 steps and then got slightly worse. Noise2Noise denoising takes 20,000 steps by default, as in cryoCARE; 10,000 were enough for one tomogram.
- **Validation.** By default the last 10% of each image along its last axis is held out for validation, and the network with the lowest validation loss is returned. That strip must be at least `patch_sidelength` wide; set `validation_fraction=0` to train on everything. Differences in the validation loss are tiny when filling the missing wedge, because it mostly measures noise.
- **Normalization.** Mean and standard deviation are computed jointly over both halves, stored with the model and reused when denoising.
- **Augmentation.** 2D patches are flipped and rotated by multiples of 90 degrees. 3D patches are only flipped in the ways that keep the missing wedge of a tomogram in place for any range of tilts around y: along y, and along z and x together.
- **Speed.** Train on a GPU. On an NVIDIA RTX 6000 Ada a training step with the default settings takes about 0.1 s for filling the missing wedge, and a whole 500 × 818 × 1152 tomogram takes 40 s. Nearly all of that is the network itself. On CUDA GPUs which support it, the network runs in bfloat16; set `mixed_precision=False` for float32, which takes more than twice as long. Tomograms can stay on the CPU at almost no cost. Applying a network is faster with a smaller `overlap`: a third of a patch instead of half makes `fill_missing_wedge_3d` 2 to 3 times faster and fills in slightly less.
- **Memory.** The defaults are sized for a GPU: 64³ patches in batches of 16 for denoising, as in cryoCARE, and 96³ patches in batches of 4 for filling the missing wedge, where smaller patches fill in less. Lower `batch_size` or `base_channels` if you run out.

## Preparing the two halves

**Tomograms.** Motion-correct each tilt movie (`torch-motion-correction`), sum its odd and even frames separately, and reconstruct both stacks through the same alignment with `torch-reconstruct-tomogram`:

```python
half_a = reconstruct_tomogram(tilt_series, volume_shape, sidelength=64, images=odd_sums)
half_b = reconstruct_tomogram(tilt_series, volume_shape, sidelength=64, images=even_sums)
```

**Micrographs.** Motion-correct the movie, then sum its odd and even frames (`frames[0::2]`, `frames[1::2]`), dose-weighting each subset with `torch_fourier_filter.dose_weight.dose_weight_2d`.

## Example

[`examples/tomogram_demo.py`](examples/tomogram_demo.py) simulates a tilt series with independent noise in two halves, reconstructs two half-tomograms, denoises them with and without filling the missing wedge and compares the results to the phantom, at the measured frequencies and in the wedge.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
