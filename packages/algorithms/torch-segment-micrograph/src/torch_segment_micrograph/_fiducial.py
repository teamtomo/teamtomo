"""Gold fiducial segmentation with a small pretrained residual U-Net."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import einops
import numpy as np
import pooch
import torch
import torch.nn.functional as F
from torch_fourier_rescale import fourier_rescale_2d

from torch_segment_micrograph._unet import ResidualUNet18

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    from tiler import Merger, Tiler

if TYPE_CHECKING:
    import os

NETWORK_PIXEL_SPACING = 8.0  # Å/px
TILE_SHAPE = (512, 512)
TILE_OVERLAP = 0.35

# https://doi.org/10.5281/zenodo.15831134, downloaded through Zenodo's API: for a
# "doi:" URL, pooch first loads the record's web page, which often takes many
# seconds and sometimes longer than pooch's 30 s timeout.
_ZENODO_FILES = "https://zenodo.org/api/records/15831134/files/"
_WEIGHTS = pooch.create(
    path=pooch.os_cache("fidder"),
    base_url=_ZENODO_FILES,
    registry={"fidder.ckpt": "md5:1f76bfc13757b1a5e84e6f6d6b51c8fe"},
    urls={"fidder.ckpt": f"{_ZENODO_FILES}fidder.ckpt/content"},
    retry_if_failed=3,
)


def get_latest_checkpoint() -> Path:
    """Path to the pretrained checkpoint, downloaded on first use."""
    return Path(_WEIGHTS.fetch("fidder.ckpt"))


def load_model(checkpoint_file: str | os.PathLike[str] | None = None) -> ResidualUNet18:
    """Load a ResidualUNet18 in eval mode on the CPU.

    Parameters
    ----------
    checkpoint_file : str | os.PathLike[str] | None
        A Lightning checkpoint (`.ckpt`, weights under `"state_dict"`) or a
        plain state dict saved with `torch.save`. Defaults to the pretrained
        checkpoint, downloaded on first use.
    """
    if checkpoint_file is None:
        checkpoint_file = get_latest_checkpoint()
    # weights_only=True: tensors and primitive containers only, no arbitrary unpickling
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    model = ResidualUNet18()
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    model.eval()
    return model


def predict_fiducial_probabilities(
    image: torch.Tensor,
    pixel_spacing: float,
    device: torch.device | str | None = None,
    model_checkpoint_file: str | os.PathLike[str] | None = None,
) -> torch.Tensor:
    """Predict the probability of each pixel belonging to a gold fiducial.

    Parameters
    ----------
    image : torch.Tensor
        `(..., h, w)` image(s).
    pixel_spacing : float
        Isotropic pixel spacing in Å/px.
    device : torch.device | str | None
        Device to run the network on. Defaults to CUDA, then MPS, then CPU.
    model_checkpoint_file : str | os.PathLike[str] | None
        Checkpoint to load instead of the pretrained one.

    Returns
    -------
    probabilities : torch.Tensor
        `(..., h, w)` probabilities in [0, 1].
    """
    image = torch.as_tensor(image, dtype=torch.float32)
    device = _default_device() if device is None else torch.device(device)
    model = load_model(model_checkpoint_file).to(device)

    images, ps = einops.pack([image], pattern="* h w")
    probabilities = torch.stack(
        [_predict_single_image(_image, pixel_spacing, model) for _image in images]
    )
    [probabilities] = einops.unpack(probabilities, packed_shapes=ps, pattern="* h w")
    return probabilities


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _predict_single_image(
    image: torch.Tensor, pixel_spacing: float, model: ResidualUNet18
) -> torch.Tensor:
    """Predict an `(h, w)` image at the network's pixel spacing, then scale back."""
    h, w = image.shape
    image, _ = fourier_rescale_2d(
        image, source_spacing=pixel_spacing, target_spacing=NETWORK_PIXEL_SPACING
    )
    probabilities = _predict_tiled(image, model)
    probabilities = _resize_bicubic(probabilities, size=(h, w))
    return torch.clamp(probabilities, min=0, max=1)


@torch.inference_mode()
def _predict_tiled(image: torch.Tensor, model: ResidualUNet18) -> torch.Tensor:
    """Predict fiducial probabilities in overlapping tiles of an `(h, w)` image.

    Tiler returns zero tiles, and so an all-zero output, for images with a side no
    longer than the tile overlap (179 px). Such sides are reflection-padded to a
    full tile and the output is cropped back; larger images are left as they are.
    Padding with a constant instead makes the network fire on the flat padding.
    """
    data = image.cpu().numpy()
    h, w = data.shape
    pad_h, pad_w = (
        tile - n if n <= int(TILE_OVERLAP * tile) else 0
        for n, tile in zip((h, w), TILE_SHAPE, strict=True)
    )
    top, left = pad_h // 2, pad_w // 2
    # numpy's reflect mode, unlike torch's, allows pads longer than the image
    data = np.pad(data, ((top, pad_h - top), (left, pad_w - left)), mode="reflect")

    tiler = Tiler(
        data_shape=data.shape,
        tile_shape=TILE_SHAPE,
        overlap=TILE_OVERLAP,
        mode="reflect",
    )
    merger = Merger(tiler)
    device = next(model.parameters()).device
    for idx, tiles in tiler.iterate(data, batch_size=1):
        tiles = torch.as_tensor(tiles, dtype=torch.float32, device=device)
        logits = model(_normalise_2d(tiles)[:, None])  # (b, 2, h, w)
        probabilities = F.softmax(logits, dim=1)[:, 1]
        merger.add_batch(batch_id=idx, batch_size=1, data=probabilities.cpu().numpy())
    probabilities = np.asarray(merger.merge(unpad=True))
    return torch.tensor(probabilities[top : top + h, left : left + w])


def _normalise_2d(image: torch.Tensor) -> torch.Tensor:
    """Normalise `(..., h, w)` image(s) to mean=0 std=1."""
    mean = torch.mean(image, dim=(-2, -1), keepdim=True)
    std = torch.std(image, dim=(-2, -1), keepdim=True)
    return (image - mean) / std


def _resize_bicubic(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize an `(h, w)` image, antialiased."""
    return F.interpolate(
        image[None, None],
        size=size,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )[0, 0]
