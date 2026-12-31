# ttts-noise2noise-and-wedge-filling

Denoise cryo-ET tomograms, fill their missing wedge and correct their CTF with one network, trained on two noisy halves of your own data.

A U-Net learns to predict one half of a tomogram from the other, which removes noise, as in [`torch-noise2noise`](https://github.com/teamtomo/teamtomo/tree/main/packages/algorithms/torch-noise2noise). It also learns to restore frequencies in the missing wedge and those the CTF has damped. Training is self-supervised and per dataset; there are no pretrained weights.

If you only want to denoise, or have micrographs, use `torch-noise2noise`.

## Installation

```bash
pip install ttts-noise2noise-and-wedge-filling
```

## Usage

```python
from torch_cryo_image_models import TiltSeries
from torch_reconstruct_tomogram import reconstruct_tomogram
from ttts_noise2noise_and_wedge_filling import (
    fill_missing_wedge_3d,
    train_missing_wedge_3d,
)

# with its CTF; odd_sums, even_sums: (n_tilts, h, w) sums of the frames of each tilt
tilt_series = TiltSeries.from_warp_xml("TS_01.xml")
half_a, half_b = (
    reconstruct_tomogram(
        tilt_series,
        volume_shape,
        sidelength=64,
        output_pixel_spacing=6.5,
        images=images,
        ctf_weighting=True,  # flips the phases
    )
    for images in (odd_sums, even_sums)
)

options = {"pixel_spacing": 6.5, "phase_flipped": True}
model = train_missing_wedge_3d(half_a, half_b, tilt_series, **options, device="cuda")

# apply it to each half and average, rather than applying it to the sum of the halves
filled_a, filled_b = (
    fill_missing_wedge_3d(half, model, tilt_series, **options)
    for half in (half_a, half_b)
)
filled = (filled_a + filled_b) / 2

model.save("missing_wedge.pt")  # MissingWedgeModel.load("missing_wedge.pt") later
```

To train on several tomograms, which may differ in shape, pass sequences of them, with one tilt series per tomogram.

**What is filled in is a prediction.** It comes from what similar structures look like in other orientations, not from data. The same goes for frequencies around the zeros of the CTF. Use the result to look at tomograms, segment them or pick particles, not to measure or average structures.

## How it works

During training the network fills the wedge of a patch, and the filled patch is rotated so that measured frequencies end up in the wedge. There they are removed, and the network has to restore them from the rest. The other half, rotated the same way, says what they should be.

The network predicts the tomogram without its CTF: in training, its predictions are multiplied by the CTF before they are compared with the other half. Only frequencies beyond the first peak of the CTF are corrected. Below it the CTF damps large features, but doesn't distort them; they keep the contrast they have in the tomogram.

## What you need to pass

- **Halves.** Tomograms from the odd and even frames of each tilt movie, reconstructed through the same alignment. See [Preparing the two halves](https://github.com/teamtomo/teamtomo/tree/main/packages/algorithms/torch-noise2noise#preparing-the-two-halves).
- **Tilt series.** The `TiltSeries` the tomogram was reconstructed with. Its lowest and highest tilt and its `stage2tomo` say where the missing wedge is, also after levelling the sample or flipping the tomogram.
- **CTF.** `tilt_series.ctf`, of which the mean defocus at the centre of the tomogram is used. Astigmatism and changes of defocus between tilts and through the sample are ignored.
- **Phases.** `phase_flipped` says whether the phases were flipped before or during reconstruction, as `reconstruct_tomogram` does with `ctf_weighting=True`. If not, they are flipped here, with the mean defocus. A wrong value isn't detected and gives wrong structure beyond the first zero.

For a tomogram from other software without a loader, make a `TiltSeries` from its tilt angles and CTF:

```python
import torch
from torch_ctf import CTF

tilt_series = TiltSeries(
    tilt_angles=tilt_angles,  # (n_tilts,) degrees around the y axis of the tomogram
    tilt_axis_angle=0.0,  # the axis and shifts in the images don't matter here
    sample_translations=torch.zeros((len(tilt_angles), 2)),
    ctf=CTF(
        defocus_um=4.4,
        voltage_kev=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast_fraction=0.07,
        phase_shift_degrees=0.0,
    ),
)
```

Then check that the power spectrum of the tomogram is empty where the wedge should be. A tilt of `angle` measures the frequencies with `kz / kx = tan(angle)`; if the tomogram is flipped along z, the wedge is on the other side and the tilt angles need the opposite sign.

## Things to know

- **Training length.** Training takes 10,000 steps by default. On cellular tomograms of 256 × 818 × 1152 voxels, filling stopped improving after about 5000 steps with one tomogram and 8000 to 10,000 with eight, and then stayed the same; with a crop of 256 × 448 × 448 voxels it was best after 2000 to 3000 steps and then got slightly worse.
- **Validation.** By default the last 10% of each tomogram along x is held out, and the network with the lowest validation loss is returned. That strip must be at least `patch_sidelength` wide; set `validation_fraction=0` to train on everything. Differences in the validation loss are tiny, because it mostly measures noise.
- **Speed.** Train on a GPU. On an NVIDIA RTX 6000 Ada a training step with the default settings takes about 0.1 s, and applying the network to a 500 × 818 × 1152 tomogram takes 40 s. A smaller `overlap`, a third of a patch instead of half, makes `fill_missing_wedge_3d` 2 to 3 times faster and fills in slightly less.
- **Memory.** The defaults, 96³ patches in batches of 4, are sized for a GPU. Lower `batch_size` or `base_channels` if you run out; smaller patches fill in less. Tomograms can stay on the CPU at almost no cost.

## Example

[`examples/fill_missing_wedge.py`](examples/fill_missing_wedge.py) simulates a tilt series with a CTF and independent noise in two halves, reconstructs two half-tomograms, denoises them with and without filling the wedge and correcting the CTF, and compares the results to the phantom.

## Credits

The training scheme for the missing wedge and the CTF was introduced by IsoNet and IsoNet2. If you use this package, please cite:

- Liu *et al.* (2022), *Isotropic reconstruction for electron tomography with deep learning*, Nature Communications. [10.1038/s41467-022-33957-8](https://doi.org/10.1038/s41467-022-33957-8)
- Liu *et al.* (2025), *IsoNet2 determines cellular structures at submolecular resolution without averaging*, bioRxiv. [10.64898/2025.12.09.693325](https://doi.org/10.64898/2025.12.09.693325)

## License

This project is licensed under the BSD 3-Clause License - see the LICENSE file for details.
