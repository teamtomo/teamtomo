# torch-ctf

[![License](https://img.shields.io/pypi/l/torch-ctf.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/primitives/torch-ctf/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-ctf.svg?color=green)](https://pypi.org/project/torch-ctf)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-ctf.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

CTF calculation for cryoEM in torch

## Sign convention

torch-ctf uses the convention that **positive electrostatic potential multiplied
by the CTF at underfocus gives a dark image**, as in a raw cryo-EM micrograph.

- `defocus > 0` is underfocus and `defocus < 0` is overfocus (micrometers).
- The CTF is `sin(chi)`, with

  `chi = -pi * lambda * defocus * k^2 + pi / 2 * Cs * lambda^3 * k^4 - phase_shift - arcsin(amplitude_contrast)`

  `chi` is what `calculate_total_phase_shift` returns. It is negative at low
  frequency for underfocus.
- With no phase shift, the CTF is `-amplitude_contrast` at zero frequency and, at
  underfocus, its first extremum is `-1`. For 3 µm underfocus, 300 kV, Cs 2.7 mm
  and amplitude contrast 0.07, the CTF starts at -0.07 and goes to -1 first.
- For a projection `p` of positive potential, `irfftn(rfftn(p) * ctf)` is dark
  where the particle is. Multiply the image by -1 if you want white particles on
  a dark background, as RELION expects.

This matches CTFFIND4 and cisTEM, which write the CTF as `-sin(chi')` with
`chi' = -chi`. It is the negative of RELION's CTF, which works with
contrast-inverted particles.

Every CTF in the package follows it:

| Function | Output |
| --- | --- |
| `calculate_ctf_1d`, `calculate_ctf_2d`, `calc_LPP_ctf_2D` | `sin(chi_s)`, times `exp(i chi_a)` when beam tilt or odd Zernikes are given |
| `return_complex_ctf=True` | `H = exp(-i (chi_s - chi_a))`, the wave aberration function. Applied to an exit wave `exp(+i sigma V)` (multislice simulation, Ewald sphere correction) it gives dark particles at underfocus. The real CTF is `i (H(k) - conj(H(-k))) / 2`, which is `-imag(H)` without odd aberrations |
| `calculate_ctfp_and_ctfq_2d` | `ctfp = sin(chi_s) - i cos(chi_s)` and `ctfq = sin(chi_s) + i cos(chi_s)`, both times `exp(i chi_a)`. `(ctfp + ctfq) / 2` is the real CTF, `ctfq = i H(k)` and `ctfp = -i conj(H(-k))` |
| `calculate_ctf_thickness_*` with `return_power_spectrum=False` | the CTF times `sinc(pi * lambda * k^2 * t / 2)`, so equal to the CTF at zero thickness |
| `calculate_ctf_thickness_*` with `return_power_spectrum=True` | not affected by the sign |

`chi_s` is the symmetric phase above (plus any even Zernikes) and `chi_a` the
antisymmetric phase from beam tilt and odd Zernikes. Odd aberrations multiply the
real CTF by `exp(+i chi_a)` as in RELION, so beam tilt and odd Zernike
coefficients mean the same as they do there.

### Changed in 0.7.0

Before 0.7.0 the CTF had the opposite sign: `-sin(chi)`, starting at
`+amplitude_contrast` and going to +1 first (RELION's convention). To reproduce
earlier results:

```python
ctf = -calculate_ctf_2d(...)  # also for calculate_ctf_1d and calc_LPP_ctf_2D
ctfp, ctfq = calculate_ctfp_and_ctfq_2d(...)
ctfp, ctfq = -ctfp, -ctfq
```

The complex CTF (`return_complex_ctf=True`) already gave dark particles and is
unchanged without odd aberrations. With beam tilt or odd Zernikes it used to be
`exp(-i (chi_s + chi_a))`; the odd phase now has the sign that matches the real
CTF and `ctfp`/`ctfq`. The thickness amplitude CTF already used the new sign and
has not changed; it now agrees with `calculate_ctf_1d` and `calculate_ctf_2d`. The phase helpers
(`calculate_total_phase_shift`, `calculate_defocus_phase_aberration`, the Zernike
functions) are unchanged. If you multiplied projections by -1 before applying the
CTF to get dark particles, drop that flip.

Also changed in 0.7.0:

- `calculate_ctf_1d` and `calculate_ctf_thickness_1d` take an optional
  `image_sidelength` to sample at `rfftfreq(image_sidelength)`, matching the
  `ky = 0` row of the 2D rfft CTF for odd and even sizes. The default grid is
  unchanged.
- `calculate_ctfp_and_ctfq_2d` with `discontinuity_angle=0` now makes the
  `kx = 0` column Hermitian, as intended. It reads the frequency grid as
  `[ky, kx]`; before, it read it the wrong way round and changed nothing.
- `calc_LPP_ctf_2D` and `calculate_ctf_thickness_lpp` use the plate phase
  `eta(0) - eta(k)` where they used the laser phase `eta(k)`. The laser shifts
  the unscattered beam by `eta(0)` and electrons scattered to `k` by `eta(k)`,
  and only the difference reaches the image. The CTF at `k = 0` is now
  `-amplitude_contrast`, as without a plate, and off the laser lines beyond the
  cut-on the plate adds `eta(0)`, like a uniform phase plate. Before, in focus
  with a 90 degree plate, the CTF was -1 at `k = 0` and about 0 off the laser
  lines. The peak-phase calibration now always includes `k = 0`, so it no
  longer depends on which frequencies are passed (e.g. query points that miss
  the origin).

## CTF parameters

`CTF` holds the CTF parameters of an image, or of a stack of images such as a
tilt series, as tensors: a scalar for one image or one value per image. Scalars
are shared by all images. CTF estimation returns one.

```python
import torch
from torch_ctf import CTF, calculate_ctf_2d

ctf = CTF(
    defocus_um=torch.tensor([2.0, 2.1, 2.2]),  # one value per tilt
    voltage_kev=torch.tensor(300.0),
    spherical_aberration_mm=torch.tensor(2.7),
    amplitude_contrast_fraction=torch.tensor(0.07),
    phase_shift_degrees=torch.tensor(0.0),
)
ctfs = calculate_ctf_2d(
    defocus=ctf.defocus_um,
    astigmatism=ctf.astigmatism_um,
    astigmatism_angle=ctf.astigmatism_angle_degrees,
    voltage=ctf.voltage_kev,
    spherical_aberration=ctf.spherical_aberration_mm,
    amplitude_contrast=ctf.amplitude_contrast_fraction,
    phase_shift=ctf.phase_shift_degrees,
    pixel_size=2.0,
    image_shape=(64, 64),
    rfft=True,
    fftshift=False,
)  # (3, 64, 33)
```

## Unreleased

- `CTF`, a dataclass of CTF parameters with astigmatism, is new. It replaces the
  `CTF` model of `torch-ctf-estimation`, so that estimation results and the
  packages that use them share one type.

## Development

torch-ctf is developed in the [TeamTomo monorepo](https://github.com/teamtomo/teamtomo);
see its [contributing guide](https://github.com/teamtomo/teamtomo/blob/main/CONTRIBUTING.md).
From a clone of the monorepo, run its tests with:

```sh
uv run pytest packages/primitives/torch-ctf
```
