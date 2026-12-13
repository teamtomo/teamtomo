# torch-segment-micrograph

*torch-segment-micrograph* segments features in cryo-EM micrographs and tilt images.

You ask for a feature by name and get back per-pixel probabilities or a mask. You don't choose the network: each feature maps to the network we currently think is best for the job. Pretrained weights are downloaded the first time a network is used. The 3D counterpart is `torch-segment-tomogram`.

| Feature | Network | Network pixel spacing |
|---|---|---|
| `fiducial` | residual U-Net from fidder ([weights](https://doi.org/10.5281/zenodo.15831134)) | 8 Å/px |

## Installation

```sh
pip install torch-segment-micrograph
```

## Usage

```python
import torch
from torch_segment_micrograph import list_features, predict_mask, predict_probabilities

list_features()  # {'fiducial': FeatureInfo(name='fiducial', ...)}

image = torch.rand(4, 1024, 1024)  # (..., h, w) micrographs or tilt images
probabilities = predict_probabilities(image, 1.35, "fiducial")  # (..., h, w) in [0, 1]
mask = predict_mask(image, 1.35, "fiducial")  # threshold defaults to the feature's default
```

- `pixel_spacing` is in Å/px. Images are rescaled to the network's pixel spacing internally, and outputs come back at the input size.
- Outputs are on the same device as the input. `device=` picks where the network runs; by default it uses CUDA, then MPS, then CPU.
- `FeatureInfo` gives each network's citation.

## Training

The code that trained the fiducial network lives in [`training/`](training). It is not part of the installed package; see [training/README.md](training/README.md).
