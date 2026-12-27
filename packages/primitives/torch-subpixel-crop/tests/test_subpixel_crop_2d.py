import einops
import pytest
import torch

from torch_subpixel_crop import subpixel_crop_2d


def test_subpixel_crop_single_2d():
    image = torch.zeros((10, 10))
    image[4:6, 4:6] = 1

    cropped_image = subpixel_crop_2d(
        image=image, positions=torch.tensor([5, 5]).float(), sidelength=4
    )
    assert cropped_image.shape == (4, 4)

    expected = torch.zeros((4, 4))
    expected[1:3, 1:3] = 1
    assert torch.allclose(cropped_image, expected)


def test_subpixel_crop_single_2d_return_rfft():
    image = torch.zeros((10, 10))
    image[4:6, 4:6] = 1

    cropped_image_real = subpixel_crop_2d(
        image=image, positions=torch.tensor([5.5, 5.5]).float(), sidelength=4
    )

    cropped_image_rfft = subpixel_crop_2d(
        image=image,
        positions=torch.tensor([5.5, 5.5]).float(),
        sidelength=4,
        return_rfft=True,
        decenter=False,
    )
    cropped_image_rfft = torch.fft.irfftn(cropped_image_rfft, s=(4, 4))
    assert torch.allclose(cropped_image_rfft, cropped_image_real)


def test_subpixel_crop_single_2d_return_rfft_decenter():
    image = torch.zeros((10, 10))
    image[4:6, 4:6] = 1

    cropped_image_real = subpixel_crop_2d(
        image=image, positions=torch.tensor([5.5, 5.5]).float(), sidelength=4
    )

    cropped_image_decenter = subpixel_crop_2d(
        image=image,
        positions=torch.tensor([5.5, 5.5]).float(),
        sidelength=4,
        return_rfft=True,
        decenter=True,
    )
    cropped_image_decenter = torch.fft.irfftn(cropped_image_decenter, s=(4, 4))
    cropped_image_decenter = torch.fft.fftshift(cropped_image_decenter, dim=(-2, -1))
    assert torch.allclose(cropped_image_decenter, cropped_image_real)


def test_subpixel_crop_single_2d_return_rfft_decenter_odd_sidelength():
    image = torch.zeros((10, 10))
    image[4:6, 4:6] = 1

    cropped_image_real = subpixel_crop_2d(
        image=image, positions=torch.tensor([5.5, 5.5]).float(), sidelength=5
    )

    cropped_image_decenter = subpixel_crop_2d(
        image=image,
        positions=torch.tensor([5.5, 5.5]).float(),
        sidelength=5,
        return_rfft=True,
        decenter=True,
    )
    cropped_image_decenter = torch.fft.irfftn(cropped_image_decenter, s=(5, 5))
    # decenter moves the patch centre to [0]; fftshift moves it back to [n // 2]
    cropped_image_decenter = torch.fft.fftshift(cropped_image_decenter, dim=(-2, -1))
    assert torch.allclose(cropped_image_decenter, cropped_image_real, atol=1e-5)


def test_subpixel_crop_2d_with_fourier_shift():
    image = torch.zeros((10, 10))
    image[4:6, 4:6] = 1

    cropped_image = subpixel_crop_2d(
        image=image, positions=torch.tensor([5.5, 5.5]).float(), sidelength=4
    )
    assert cropped_image.shape == (4, 4)
    # extracting an image at [5, 5] (see test above), results in:
    #  [ 0, 0, 0, 0]
    #  [ 0, 1, 1, 0]
    #  [ 0, 1, 1, 0]
    #  [ 0, 0, 0, 0]
    #
    # at [6, 6] it would be:
    #  [ 1, 1, 0, 0]
    #  [ 1, 1, 0, 0]
    #  [ 0, 0, 0, 0]
    #  [ 0, 0, 0, 0]
    #
    # with a linear interpolation between these two, we would end up with:
    #  [0.25, 0.5 , 0.25, 0.  ],
    #  [0.5 , 1.  , 0.5 , 0.  ],
    #  [0.25, 0.5 , 0.25, 0.  ],
    #  [0.  , 0.  , 0.  , 0.  ]
    #
    # this package instead does the subpixel shift via a phase shift in
    # Fourier space, but the results still contains a single maximum value
    # due to interpolation of the square
    peak = torch.unravel_index(cropped_image.argmax(), (4, 4))
    assert tuple(map(float, peak)) == (1, 1)


def test_subpixel_crop_multi_2d():
    image = torch.zeros((10, 10))
    image[4:6, 4:6] = 1

    cropped_image = subpixel_crop_2d(
        image=image, positions=torch.tensor([[4, 4], [5, 5]]).float(), sidelength=4
    )
    assert cropped_image.shape == (2, 4, 4)

    expected_0 = torch.zeros((4, 4))
    expected_0[2:4, 2:4] = 1
    assert torch.allclose(cropped_image[0], expected_0)

    expected_1 = torch.zeros((4, 4))
    expected_1[1:3, 1:3] = 1
    assert torch.allclose(cropped_image[1], expected_1)


def test_subpixel_crop_multi_batch_2d():
    batch = 3
    positions = einops.repeat(
        torch.tensor([[4, 4], [5, 5]]).float(), "n yx -> n b yx", b=batch
    ).contiguous()  # clone so that we don't get a view
    positions[0, 0, 0] = 1  # change one of them to test if it works

    image = torch.zeros((2, 10, 10))
    with pytest.raises(ValueError):
        # mismatch in image and position batch should raise error
        cropped_image = subpixel_crop_2d(image=image, positions=positions, sidelength=4)

    image = torch.zeros((batch, 10, 10))
    image[..., 4:6, 4:6] = 1

    cropped_image = subpixel_crop_2d(image=image, positions=positions, sidelength=4)
    assert cropped_image.shape == (2, 3, 4, 4)

    expected_0 = torch.zeros((3, 4, 4))
    expected_0[1:, 2:4, 2:4] = 1
    assert torch.allclose(cropped_image[0], expected_0)

    expected_1 = torch.zeros((3, 4, 4))
    expected_1[:, 1:3, 1:3] = 1
    assert torch.allclose(cropped_image[1], expected_1)


@pytest.mark.parametrize("sidelength", [20, 21])
def test_subpixel_crop_2d_decenter_puts_origin_at_zero(sidelength):
    """A delta at the crop position lands at real-space index 0 after decenter."""
    image = torch.zeros((48, 48))
    image[24, 24] = 1
    patch_rfft = subpixel_crop_2d(
        image=image,
        positions=torch.tensor([24.0, 24.0]),
        sidelength=sidelength,
        return_rfft=True,
        decenter=True,
    )
    patch = torch.fft.irfftn(patch_rfft, s=(sidelength, sidelength))
    assert patch.shape == (sidelength, sidelength)
    assert int(patch.argmax()) == 0
    torch.testing.assert_close(patch[0, 0], torch.tensor(1.0), atol=1e-5, rtol=0)


def test_subpixel_crop_2d_mask_multiplies_the_patch_before_the_shift():
    """Cropping with a mask is cropping from an image that was masked in place."""
    generator = torch.Generator().manual_seed(0)
    image = torch.rand((20, 20), generator=generator)
    mask = torch.rand((8, 8), generator=generator)
    positions = torch.tensor([9.3, 10.75])
    # the patch around the rounded position
    window = (slice(5, 13), slice(7, 15))
    masked_image = torch.zeros_like(image)
    masked_image[window] = image[window] * mask

    actual = subpixel_crop_2d(image, positions, sidelength=8, mask=mask)

    expected = subpixel_crop_2d(masked_image, positions, sidelength=8)
    torch.testing.assert_close(actual, expected)
