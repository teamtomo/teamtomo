"""Add a soft (cosine-tapered) edge to binary masks."""

import einops
import torch
from scipy import ndimage as ndi


def _add_soft_edge_single_binary_image(
    image: torch.Tensor, smoothing_radius: float
) -> torch.FloatTensor:
    if smoothing_radius == 0:
        return image.float()
    # SciPy may return a tensor for tensor input, so give it a numpy array
    background = torch.logical_not(image).cpu().numpy()
    distances = torch.from_numpy(ndi.distance_transform_edt(background))
    # float32 before the device move: mps does not support float64
    distances = distances.float().to(image.device)
    idx = torch.logical_and(distances > 0, distances <= smoothing_radius)
    output = torch.clone(image).float()
    output[idx] = torch.cos((torch.pi / 2) * (distances[idx] / smoothing_radius))
    return output


def add_soft_edge_2d(
    image: torch.Tensor, smoothing_radius: torch.Tensor | float
) -> torch.Tensor:
    """Add a soft (cosine-tapered) edge to a 2D binary image."""
    image_packed, ps = einops.pack([image], "* h w")
    b = image_packed.shape[0]

    if isinstance(smoothing_radius, float | int):
        smoothing_radius = torch.as_tensor(
            data=[smoothing_radius], device=image.device, dtype=torch.float32
        )
    smoothing_radius = torch.broadcast_to(smoothing_radius, (b,))

    results = [
        _add_soft_edge_single_binary_image(_image, smoothing_radius=_smoothing_radius)
        for _image, _smoothing_radius in zip(
            image_packed, smoothing_radius, strict=False
        )
    ]
    results = torch.stack(results, dim=0)
    [results] = einops.unpack(results, pattern="* h w", packed_shapes=ps)
    return results


def add_soft_edge_3d(
    image: torch.Tensor, smoothing_radius: torch.Tensor | float
) -> torch.Tensor:
    """Add a soft (cosine-tapered) edge to a 3D binary image."""
    image_packed, ps = einops.pack([image], "* d h w")
    b = image_packed.shape[0]
    if isinstance(smoothing_radius, float | int):
        smoothing_radius = torch.as_tensor(
            data=[smoothing_radius], device=image.device, dtype=torch.float32
        )
    smoothing_radius = torch.broadcast_to(smoothing_radius, (b,))
    results = [
        _add_soft_edge_single_binary_image(_image, smoothing_radius=_smoothing_radius)
        for _image, _smoothing_radius in zip(
            image_packed, smoothing_radius, strict=False
        )
    ]
    results = torch.stack(results, dim=0)
    [results] = einops.unpack(results, pattern="* d h w", packed_shapes=ps)
    return results
