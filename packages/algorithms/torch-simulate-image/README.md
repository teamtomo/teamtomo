# torch-simulate-image

[![License](https://img.shields.io/pypi/l/torch-simulate-image.svg?color=green)](https://github.com/teamtomo/teamtomo/blob/main/packages/algorithms/torch-simulate-image/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/torch-simulate-image.svg?color=green)](https://pypi.org/project/torch-simulate-image)
[![Python Version](https://img.shields.io/pypi/pyversions/torch-simulate-image.svg?color=green)](https://python.org)
[![CI](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml/badge.svg)](https://github.com/teamtomo/teamtomo/actions/workflows/ci.yml)

Cryo-EM **2D micrograph** simulation from complex **exit waves** in PyTorch.

This algorithm package sits downstream of `torch-scattering` and orchestrates
`torch-ctf` and `torch-fourier-filter` into a configurable pipeline:

```text
exit wave ψ → objective aperture → CTF → intensity → dose weight / envelopes
            → fluence scaling → Poisson noise → DQE → micrograph
```

## Specimen tilt

`tilt_volume` implements the cryo-ET stage geometry, `Rz(detector_rotation) @ Ry(tilt)`, as a
single resample:

```python
from torch_simulate_image import tilt_volume

tilted = tilt_volume(
    volume,                        # (d, h, w) electrostatic potential, zyx
    tilt_deg=30.0,                 # stage tilt about y
    detector_rotation_deg=-5.0,    # tilt-axis angle as recorded in an mdoc, from +y
    fill_value=3.6,                # pad out-of-bounds voxels with bulk ice
)
```

The tilt axis is **y**, as in `torch_tilt_series.TiltSeries`, so a reconstruction of the
simulated tilt series shares a frame with the input volume.

`tilt_volume` keeps the box, so at high tilt a slab specimen loses its corners.
`tilted_multislice` instead cuts slices perpendicular to the beam straight from the
untilted volume, adding slices as the tilt grows, and treats `fill_value` as a layer
of ice that extends past the box in x and y. It returns the exit wave and the
distance from the volume centre to the exit plane, which moves with the tilt;
add it to the defocus to keep focus on the specimen centre:

```python
from torch_simulate_image import CtfConfig, tilted_multislice

exit_wave, exit_z = tilted_multislice(
    potential,                     # (d, h, w) untilted potential, zyx
    tilt_deg=60.0,
    pixel_size=4.0,
    voltage=300.0,
    detector_rotation_deg=-5.0,
    fill_value=3.6,                # bulk ice potential, in volts
)
ctf = CtfConfig(defocus_um=3.0 + exit_z / 1e4, voltage_kv=300.0)
```

## Examples

Minimal API usage (voltage lives on `CtfConfig` and is reused for dose
weighting / aperture / envelopes):

```python
import torch
from torch_simulate_image import (
    CtfConfig,
    FluenceConfig,
    MicrographSimulationConfig,
    PoissonConfig,
    simulate_micrograph,
)

exit_wave = ...  # complex tensor (..., H, W) from torch_scattering.multislice
config = MicrographSimulationConfig(
    pixel_size=1.0,
    ctf=CtfConfig(defocus_um=1.5, voltage_kv=300.0),
    fluence=FluenceConfig(dose_e_per_A2=30.0),
    poisson=PoissonConfig(apply=False),
)
micrograph = simulate_micrograph(exit_wave, config)
```

End-to-end notebooks (PDB → ESP → multislice → micrograph):

- Dry atoms: [`examples/simulate_micrograph_from_pdb.ipynb`](examples/simulate_micrograph_from_pdb.ipynb)
- Continuum ice comparison (`none` / `constant` / `shang_sigworth`): [`examples/simulate_micrograph_with_solvent.ipynb`](examples/simulate_micrograph_with_solvent.ipynb)
- Ice slab + tilt series (CPU Shang–Sigworth: 5 particles, 256³, −60…+60°/3°): [`examples/simulate_tilt_series_slab.ipynb`](examples/simulate_tilt_series_slab.ipynb)
- End-to-end differentiability (shift + angle pose GD through ESP → multislice → micrograph): [`examples/differentiate_pose.ipynb`](examples/differentiate_pose.ipynb)
- Whole stack, simulation → tomogram (dose-fractionated movie per tilt with beam-induced motion and gold fiducials, then motion correction, alignment and reconstruction, every stage scored against ground truth): [`examples/simulate_movies_to_tomogram.ipynb`](examples/simulate_movies_to_tomogram.ipynb)

```bash
# from the monorepo root, or this package directory
uv sync --group examples
# then open a notebook in Jupyter / VS Code
```
