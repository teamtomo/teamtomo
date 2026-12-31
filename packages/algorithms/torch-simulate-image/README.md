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

`tilted_multislice` simulates the exit wave of a tilted specimen in the cryo-ET stage
geometry, `Rz(detector_rotation) @ Ry(tilt)`. It cuts slices perpendicular to the beam
straight from the untilted volume, adding slices as the tilt grows, so a slab is never
clipped by a fixed box; `fill_value` is a layer of ice that extends past the box in x
and y. It returns the exit wave and the distance from the volume centre to the exit
plane, which moves with the tilt; add it to the defocus to keep focus on the specimen
centre:

```python
from torch_simulate_image import CtfConfig, tilted_multislice

exit_wave, exit_z = tilted_multislice(
    potential,                     # (d, h, w) untilted potential, zyx
    (512, 512),                    # detector (H, W), centred on the tilt axis
    tilt_deg=60.0,
    pixel_size=4.0,
    voltage=300.0,
    detector_rotation_deg=-5.0,    # tilt-axis angle as recorded in an mdoc, from +y
    fill_value=3.6,                # bulk ice potential, in volts
)
ctf = CtfConfig(defocus_um=3.0 + exit_z / 1e4, voltage_kv=300.0)
```

The tilt axis is **y**, as in `torch_cryo_image_models.TiltSeries`, so a reconstruction of the
simulated tilt series shares a frame with the input volume.

Propagators that need the tilted volume itself (`projection`, `firstborn` and `rytov` in
`torch-scattering`) can use `tilt_volume`, which applies the same geometry as one resample
inside the input's box. At high tilt that clips a thin box, so prefer
`tilted_multislice` for multislice:

```python
from torch_simulate_image import tilt_volume

tilted = tilt_volume(volume, tilt_deg=30.0, detector_rotation_deg=-5.0, fill_value=3.6)
```

The box sets the cost: slices grow as `d / cos(tilt) + w * tan(tilt)`, so a box only as
thick as the specimen layer is the main saving. For particles beyond the detector to tilt
into view at high tilt, make the box wider in x than the detector given as `detector_shape`; only beam paths
that reach the detector are propagated.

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
