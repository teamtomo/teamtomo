import pytest
import torch

from torch_fourier_shift import (
    fourier_shift_image_1d,
    fourier_shift_image_2d,
    fourier_shift_image_3d,
)


@pytest.mark.parametrize(
    ("fourier_shift_image", "shape"),
    [
        (fourier_shift_image_1d, (16,)),
        (fourier_shift_image_2d, (16, 15)),
        (fourier_shift_image_3d, (16, 15, 12)),
    ],
)
def test_fractional_shifts_of_a_cosine(fourier_shift_image, shape):
    """Each image of a batch moves by its own shift, by fractions of a pixel."""
    ndim = len(shape)
    shifts = torch.tensor([[0.3, -1.6, 0.45], [-0.7, 0.2, 2.5]])[:, :ndim]
    cycles = torch.tensor([1, 2, 3])[:ndim] / torch.tensor(shape)  # per pixel
    axes = [torch.arange(n, dtype=torch.float32) for n in shape]
    pixels = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)

    def cosine(shift):
        return torch.cos(2 * torch.pi * ((pixels - shift) * cycles).sum(dim=-1))

    images = cosine(torch.zeros(ndim)).expand(2, *shape)
    shifted = fourier_shift_image(images, shifts[:, 0] if ndim == 1 else shifts)
    expected = torch.stack([cosine(shift) for shift in shifts])
    torch.testing.assert_close(shifted, expected, atol=1e-5, rtol=0)
