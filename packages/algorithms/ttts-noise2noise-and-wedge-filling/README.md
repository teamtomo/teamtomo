# ttts-noise2noise-and-wedge-filling

Denoise cryo-ET tomograms, fill their missing wedge and correct their CTF with one network, trained on two noisy halves of your own data.

A U-Net learns to predict one half of a tomogram from the other, which removes noise, as in [`torch-noise2noise-denoising`](https://github.com/teamtomo/teamtomo/tree/main/packages/algorithms/torch-noise2noise-denoising). As in [IsoNet2](https://github.com/IsoNet-cryoET/IsoNet2), it also learns to restore frequencies in the missing wedge and those the CTF has damped. Training is self-supervised and per dataset; there are no pretrained weights.

If you only want to denoise, or have micrographs, use `torch-noise2noise-denoising`.

## Installation

```bash
pip install ttts-noise2noise-and-wedge-filling
```

## Usage

```python
from ttts_noise2noise_and_wedge_filling import (
    TomogramCTF,
    fill_missing_wedge_3d,
    train_missing_wedge_3d,
)

# half_a, half_b: (d, h, w) tomograms from the odd and even frame sums
# lowest and highest tilt angle in degrees, around the y axis of the tomogram
tilt_range = (-60, 60)
ctf = TomogramCTF(pixel_spacing=6.5, defocus_um=4.4, phase_flipped=False)
model = train_missing_wedge_3d(half_a, half_b, tilt_range, ctf, device="cuda")

# apply it to each half and average, rather than applying it to the sum of the halves
filled = (
    fill_missing_wedge_3d(half_a, model, tilt_range, ctf)
    + fill_missing_wedge_3d(half_b, model, tilt_range, ctf)
) / 2

model.save("missing_wedge.pt")  # MissingWedgeModel.load("missing_wedge.pt") later
```

To train on several tomograms, which may differ in shape, pass sequences of them, with one tilt range and one `TomogramCTF` for all or one per tomogram.

**What is filled in is a prediction.** It comes from what similar structures look like in other orientations, not from data. The same goes for frequencies around the zeros of the CTF. Use the result to look at tomograms, segment them or pick particles, not to measure or average structures.

## How it works

During training the network fills the wedge of a patch, and the filled patch is rotated so that measured frequencies end up in the wedge. There they are removed, and the network has to restore them from the rest. The other half, rotated the same way, says what they should be.

The network predicts the tomogram without its CTF: in training, its predictions are multiplied by the CTF before they are compared with the other half, as in the `network` mode of IsoNet2. Only frequencies beyond the first peak of the CTF are corrected, as IsoNet2 does by default. Below it the CTF damps large features, but doesn't distort them; they keep the contrast they have in the tomogram.

## What you need to pass

- **Halves.** Tomograms from the odd and even frames of each tilt movie, reconstructed through the same alignment. See [Preparing the two halves](https://github.com/teamtomo/teamtomo/tree/main/packages/algorithms/torch-noise2noise-denoising#preparing-the-two-halves).
- **Tilt range.** For tomograms from `torch-reconstruct-tomogram` these are the lowest and highest of `tilt_series.tilt_angles`. In general, a tilt of `angle` measures the frequencies with `kz / kx = tan(angle)`. If a tomogram is flipped along z compared with its tilt angles, so is the sign of its range. With an asymmetric range a wrong sign puts the wedge in the wrong place: check that the power spectrum of the tomogram is empty where you say it is.
- **Defocus.** Use the mean defocus of the tilt series. Astigmatism and the change of defocus through the sample are ignored.
- **Phases.** `phase_flipped` says whether the phases of the tomogram were flipped before or during reconstruction, as Warp does. If not, they are flipped here. A wrong value isn't detected and gives wrong structure beyond the first zero.

## Things to know

- **Training length.** Training takes 10,000 steps by default. On cellular tomograms of 256 × 818 × 1152 voxels, filling stopped improving after about 5000 steps with one tomogram and 8000 to 10,000 with eight, and then stayed the same; with a crop of 256 × 448 × 448 voxels it was best after 2000 to 3000 steps and then got slightly worse.
- **Validation.** By default the last 10% of each tomogram along x is held out, and the network with the lowest validation loss is returned. That strip must be at least `patch_sidelength` wide; set `validation_fraction=0` to train on everything. Differences in the validation loss are tiny, because it mostly measures noise.
- **Speed.** Train on a GPU. On an NVIDIA RTX 6000 Ada a training step with the default settings takes about 0.1 s, and applying the network to a 500 × 818 × 1152 tomogram takes 40 s. A smaller `overlap`, a third of a patch instead of half, makes `fill_missing_wedge_3d` 2 to 3 times faster and fills in slightly less.
- **Memory.** The defaults, 96³ patches in batches of 4, are sized for a GPU. Lower `batch_size` or `base_channels` if you run out; smaller patches fill in less. Tomograms can stay on the CPU at almost no cost.

## Example

[`examples/fill_missing_wedge.py`](examples/fill_missing_wedge.py) simulates a tilt series with a CTF and independent noise in two halves, reconstructs two half-tomograms, denoises them with and without filling the wedge and correcting the CTF, and compares the results to the phantom.

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
