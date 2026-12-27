"""A movie and a field that bends sharply, shared by the motion correction tests."""

import torch

from torch_motion_correction.deformation_field import DeformationField


def rough_movie_and_field(grid_type, t=5, h=48, w=56):
    """Return a (t, h, w) movie of one image, and a rough (2, t, 7, 7) field."""
    generator = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    # vanishes towards the edges, so that a sample on an edge is ~0 on either
    # side of it
    image = torch.exp(-((y - h / 2) ** 2 + (x - w / 2) ** 2) / (2 * 7.0**2))
    image = image * (1 + 0.5 * torch.cos(x / 2) * torch.sin(y / 3))
    data = 8.0 * torch.randn((2, t, 7, 7), generator=generator)  # Angstroms
    field = DeformationField(data=data, grid_type=grid_type)
    return image.expand(t, h, w).contiguous(), field


def motion_gradients(correct, image, field):
    """Gradients for the image and the field of a weighted sum of the result."""
    image = image.detach().clone().requires_grad_()
    data = next(field.parameters())
    corrected = correct(image, field, pixel_spacing=2.0, grad=True)
    weights = torch.randn(corrected.shape, generator=torch.Generator().manual_seed(2))
    loss = (corrected * weights.to(corrected.device)).sum()
    return torch.autograd.grad(loss, (image, data))
