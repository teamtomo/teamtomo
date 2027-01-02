# torch-tilt-selection

Find bad images in cryo-ET tilt series, so they can be left out of alignment
and reconstruction.

Each image is compared with what its tilt angle and the rest of the data
predict, in nine physical checks that say what is wrong with it. Nothing is
trained.

```python
import torch
from torch_tilt_selection import check_tilts, fit_reference, measure_tilts

images = torch.randn(41, 4092, 5760)  # (tilt, h, w), motion corrected, unaligned
even, odd = torch.randn(2, 41, 4092, 5760)  # averages of the even and odd frames
tilt_angles = torch.arange(-60, 61, 3)

measurements = measure_tilts(
    images,
    tilt_angles,
    tilt_axis_angle=85.0,
    pixel_spacing=1.7,
    half_images=(even, odd),
)
checks = check_tilts(measurements)
good_images = images[checks.keep]
checks.failed  # e.g. [[], [], ["occluded"], ["weak", "blurred"], ...]
checks.verdict  # "use", "check" or "exclude" the whole tilt series
```

Each check gives a severity per image: 0 is as expected, and an image fails at 1.

| check | an image fails if |
|---|---|
| `dark` | it is darker than the path length through the tilted specimen explains |
| `occluded` | something dense, not seen in the low tilts, covers over 5% of it |
| `contaminated` | over 10% of it has a much higher contrast than the rest |
| `icy` | over 12% of it has bright and dark speckles packed together, as crystalline ice does |
| `moved` | it is shifted by over 10% of its size from all neighbouring tilts |
| `weak` | its half images correlate less at 100-40 Å than its tilt explains |
| `blurred` | they correlate less along one direction than the other images' do |
| `ctf` | its CTF fit is poor, or its defocus or defocus gradient is unlikely |
| `astigmatic` | its astigmatism is unlike that of the rest of the tilt series |

- **Images** must have intensities proportional to electron counts, so don't
  normalize or filter them. They can be in any order.
- **Half images** are optional. Without them, `weak` and `blurred` are not
  checked, and a single unlikely result of the CTF fit is enough to fail `ctf`.
- **Whole sessions.** How much signal to expect is taken from the tilt series
  itself, so one that is bad throughout looks normal. To find those, take it
  from all tilt series collected in the same way:

  ```python
  reference = fit_reference(all_measurements)  # one per tilt series
  all_checks = [check_tilts(m, reference) for m in all_measurements]
  ```

- **Speed.** Most of the time goes to the CTF fit: about 1 s per 4096 x 4096
  image on an RTX A6000.

## What it finds

On 262 tilt series of cells from seven sessions (9904 images, of which 1243 are
bad), compared with a visual review by one person, all checks but `icy` give:

| expected signal from | precision | recall |
|---|---|---|
| all tilt series of the session | 0.90 | 0.69 |
| each tilt series itself | 0.84 | 0.59 |

The review started from the results of these checks, and some of the sessions were
used to choose the limits, so expect somewhat less on other data. Most of the bad
images that are missed are near the limits. A known gap is objects at the edge of the
image if the specimen itself has a strong contrast.

How much ice is too much is a matter of taste. The limit of `icy` was chosen from 72
images that the same person sorted into keep and reject: of the 34 rejected, 28 fail,
and so do 3 of the 38 kept. On the 262 tilt series it is the only check that fails for
476 images, most of which had been left as good in the review. To accept ice, look at
the other checks: `[set(failed) <= {"icy"} for failed in checks.failed]`. Ice in every
image of a tilt series is not found, because each is compared with the others.
