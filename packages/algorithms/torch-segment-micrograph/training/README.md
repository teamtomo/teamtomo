# Training the fiducial segmentation network

These scripts are not part of the installed package. They need the `train` dependency group of `torch-segment-micrograph` (lightning, torchvision, imageio, typer, zenodo-get).

From the repository root:

```sh
T=packages/algorithms/torch-segment-micrograph/training
uv run --package torch-segment-micrograph --group train python $T/train.py download data/
uv run --package torch-segment-micrograph --group train python $T/train.py train --dataset-directory data/
```

`FiducialSegmentationModule` subclasses the inference network `ResidualUNet18`, so its checkpoints have the same state-dict keys. Pass a checkpoint written during training straight to `predict_probabilities(image, pixel_spacing, "fiducial", model_checkpoint_file=...)`. The released checkpoint also loads with `FiducialSegmentationModule.load_from_checkpoint(...)` for fine-tuning.
