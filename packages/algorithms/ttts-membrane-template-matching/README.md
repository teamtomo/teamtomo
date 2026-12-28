# ttts-membrane-template-matching

Find membrane proteins in a tilt series by matching a template only where, and only in
the orientations in which, a membrane protein can be: near the middle of a segmented
membrane, with the template's membrane normal close to the local one.

```python
import mmdf
import starfile
from torch_segment_tomogram import predict_probabilities
from torch_so3 import uniform_grid_with_max_error
from torch_cryo_image_models import whiten_tilt_images
from ttts_membrane_template_matching import (
    match_membrane_template, particles_to_star, template_from_structure,
)

membrane = predict_probabilities(tomogram, tomogram_pixel_spacing, feature="membrane")
template = template_from_structure(mmdf.read("6rd4.cif"), pixel_spacing=15.0)

whitened, filters = whiten_tilt_images(images)  # binned to 15 Å per pixel
matches = match_membrane_template(
    whitened, tilt_series, template, membrane, uniform_grid_with_max_error(15),
    volume_shape, resolution=35, whitening=filters,
    max_tilt=45,  # degrees from the membrane's normal
    max_offset=30,  # Angstroms from the middle of the membrane
)
particles = matches.find_particles(min_distance=100, n=1000)
starfile.write(particles_to_star(*particles, name="TS_01"), "particles.star")
```

- `template_from_structure` simulates the potential of a PDB or mmCIF model.
  `find_membrane_in_structure` estimates where its membrane is from the transmembrane
  helices. Check it: it was within 13 degrees for six of seven proteins tried, and 36
  degrees off for one. Give `normal` and `centre` yourself if you know them, or for a
  beta barrel.
- `template_from_map` does the same for a map, with a `normal` and `centre` you give.
- A map that includes the membrane finds more than a bare structure does.
- Particle positions are the middle of the membrane in each particle.
  `template.source_poses` turns them into poses of the structure or map.
- Images must have the contrast of the template: dense is positive before the CTF.

## How it works

The scores are those of
[`ttts-template-matching`](../ttts-template-matching), with the CTF at each depth, dose,
whitening and the tilts' geometry. The segmentation gives the middle of the membrane and
its normal at every voxel. Each voxel is then compared with only the rotations that
bring the template's normal to within `max_tilt` of the local one, on either side.

A membrane that is missing from the segmentation is not searched, so particles there are
lost: look at the segmentation first.

## Credits

Membranes are segmented with the easymode networks by Mart So-Last and colleagues,
through [`torch-segment-tomogram`](../torch-segment-tomogram). Please cite So-Last, Hale,
Burt & Allegretti (2026), *easymode: general pretrained networks for cellular cryo-ET*,
bioRxiv [10.64898/2026.05.19.726344](https://doi.org/10.64898/2026.05.19.726344).
