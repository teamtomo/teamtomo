import torch

from torch_affine_utils import homogenise_coordinates


def test_homogenise_coordinates():
    """A 1 is appended to each coordinate, for any number of dimensions."""
    yx = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    expected = torch.tensor([[[1.0, 2.0, 1.0], [3.0, 4.0, 1.0]]])
    assert torch.equal(homogenise_coordinates(yx), expected)

    zyx = [5.0, 6.0, 7.0]
    assert homogenise_coordinates(zyx).tolist() == [5.0, 6.0, 7.0, 1.0]
