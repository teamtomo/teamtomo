import itertools

import pytest
import torch
import torch.nn.functional as F
import torch_2dtm

from scipy.stats import special_ortho_group

from torch_2dtm.utils import normalize_template_projection


def test_batched_filters_and_orientations_match_single_calls():
    """Each filter and orientation of a batch gives what a call with it alone gives."""
    generator = torch.Generator().manual_seed(0)
    image_shape = (64, 64)
    n = 24
    inputs = {
        "image_dft": torch.fft.rfftn(torch.randn(image_shape, generator=generator)),
        "template_dft": torch.fft.rfftn(torch.randn((n, n, n), generator=generator)),
        "image_shape": image_shape,
    }
    rotation_matrices = torch.tensor(
        special_ortho_group.rvs(size=2, dim=3, random_state=0), dtype=torch.float32
    )
    # filters multiply the rffts of the 2D projections: (..., h, w // 2 + 1)
    filters = torch.rand((2, 3, n, n // 2 + 1), generator=generator).to(torch.complex64)

    batch = torch_2dtm.match_template_dft_2d(
        rotation_matrices=rotation_matrices, filters=filters, **inputs
    )

    assert batch.shape == (2, 3, 2, *image_shape)
    for i, j, k in itertools.product(range(2), range(3), range(2)):
        single = torch_2dtm.match_template_dft_2d(
            rotation_matrices=rotation_matrices[[k]], filters=filters[i, j], **inputs
        )
        torch.testing.assert_close(batch[i, j, k], single[0], rtol=0, atol=1e-4)


def _off_centre_blob_volume(n: int) -> torch.Tensor:
    """Cubic volume with an anisotropic Gaussian blob away from the centre."""
    z, y, x = torch.meshgrid(*[torch.arange(n, dtype=torch.float64)] * 3, indexing="ij")
    c = n // 2
    blob = torch.exp(
        -(
            (z - (c + 2)) ** 2 / (2 * 2.0**2)
            + (y - (c - 5)) ** 2 / (2 * 2.0**2)
            + (x - (c + 4)) ** 2 / (2 * 3.0**2)
        )
    )
    return blob


def _circular_cross_correlation(image: torch.Tensor, kernel: torch.Tensor):
    """Direct real-space cc[k] = sum_x image[(x + k) % N] * kernel[x]."""
    h, w = kernel.shape
    padded = torch.cat([image, image[: h - 1]], dim=0)
    padded = torch.cat([padded, padded[:, : w - 1]], dim=1)
    windows = padded.unfold(0, h, 1).unfold(1, w, 1)  # (H, W, h, w)
    return torch.einsum("ijhw,hw->ij", windows, kernel)


@pytest.mark.parametrize("image_shape", [(64, 64), (64, 65), (65, 65)])
@pytest.mark.parametrize("template_size", [24, 25])
def test_match_template_dft_2d_odd_sizes(image_shape, template_size):
    h_im, w_im = image_shape
    n = template_size

    # template prepared with the documented convention
    volume = _off_centre_blob_volume(n)
    template_dft = torch.fft.rfftn(
        torch.fft.ifftshift(volume.float(), dim=(-3, -2, -1))
    )

    # identity rotation projects along z, i.e. sums over the first (z) axis
    projection = volume.sum(dim=0)  # (n, n)

    # plant the (contrast-inverted) projection at a known offset on top of noise
    offset = (13, 22)
    generator = torch.Generator().manual_seed(0)
    image = 0.05 * torch.randn(image_shape, dtype=torch.float64, generator=generator)
    image[offset[0] : offset[0] + n, offset[1] : offset[1] + n] -= projection
    image_dft = torch.fft.rfftn(image.float())

    filters = torch.ones(n, n // 2 + 1, dtype=torch.complex64)
    cross_correlation = torch_2dtm.match_template_dft_2d(
        image_dft=image_dft,
        template_dft=template_dft,
        rotation_matrices=torch.eye(3).unsqueeze(0),
        filters=filters,
        image_shape=image_shape,
    )

    assert cross_correlation.shape == (1, *image_shape)

    # cc = image * conj(template) with the template's array origin at the top-left
    # corner of the padded template box, so the peak is at the planted corner
    peak = torch.unravel_index(cross_correlation[0].argmax(), image_shape)
    assert tuple(int(i) for i in peak) == offset

    # compare against a direct real-space correlation with the same template
    # processing (zero mean, contrast flip, edge-mean / variance normalization,
    # zero mean in the padded box)
    template = -(projection - projection.mean())
    template = normalize_template_projection(template, (n, n), (h_im, w_im))
    template = F.pad(template, (0, w_im - n, 0, h_im - n))
    template = template - template.mean()
    expected = _circular_cross_correlation(image, template)

    max_abs = expected.abs().max()
    torch.testing.assert_close(
        cross_correlation[0].double() / max_abs,
        expected / max_abs,
        atol=1e-4,
        rtol=0,
    )


def test_match_template_dft_2d_rotation_matrices_are_zyx():
    """The rotation matrices are zyx, the passive rotation of the template.

    ``A = Ry(90)`` (zyx) turns z towards x, so the view of the template rotated by
    ``A`` is ``image[y, x] = sum over x of template[z=x, y, :]``. Read as xyz,
    the same matrix would turn x towards z instead and the blob, which is off
    centre by a different amount along each axis, would land elsewhere.
    """
    n = 32
    volume = _off_centre_blob_volume(n)
    template_dft = torch.fft.rfftn(
        torch.fft.ifftshift(volume.float(), dim=(-3, -2, -1))
    )
    projection = volume.sum(dim=2).T  # (y, z) -> image (y, x)

    offset = (37, 58)
    image_shape = (128, 128)
    image = torch.zeros(image_shape, dtype=torch.float64)
    image[offset[0] : offset[0] + n, offset[1] : offset[1] + n] -= projection

    ry90 = torch.tensor([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    cross_correlation = torch_2dtm.match_template_dft_2d(
        image_dft=torch.fft.rfftn(image.float()),
        template_dft=template_dft,
        rotation_matrices=ry90.T.unsqueeze(0),  # passive: the transpose
        filters=torch.ones(n, n // 2 + 1, dtype=torch.complex64),
        image_shape=image_shape,
    )
    peak = torch.unravel_index(cross_correlation[0].argmax(), image_shape)
    assert tuple(int(i) for i in peak) == offset


@pytest.mark.parametrize("image_shape", [(128, 130), (128, 127), (127, 128)])
def test_match_template_dft_2d_incompatible_image_shape(image_shape):
    image_dft = torch.zeros(128, 65, dtype=torch.complex64)
    template_dft = torch.zeros(32, 32, 17, dtype=torch.complex64)
    filters = torch.ones(32, 17, dtype=torch.complex64)
    with pytest.raises(ValueError, match="image_shape"):
        torch_2dtm.match_template_dft_2d(
            image_dft=image_dft,
            template_dft=template_dft,
            rotation_matrices=torch.eye(3).unsqueeze(0),
            filters=filters,
            image_shape=image_shape,
        )


def test_match_template_dft_2d_with_image_shape_none_raises():
    """The image width is ambiguous from its rfft (64 and 65 give 33 columns)."""
    image_dft = torch.zeros(64, 33, dtype=torch.complex64)
    template_dft = torch.zeros(16, 16, 9, dtype=torch.complex64)
    filters = torch.ones(16, 9, dtype=torch.complex64)
    with pytest.raises(ValueError, match="ambiguous"):
        torch_2dtm.match_template_dft_2d(
            image_dft=image_dft,
            template_dft=template_dft,
            rotation_matrices=torch.eye(3).unsqueeze(0),
            filters=filters,
            image_shape=None,
        )


@pytest.mark.parametrize("template_shape", [(32, 32, 18), (32, 32, 16)])
def test_match_template_dft_2d_rejects_non_cubic_template(template_shape):
    image_dft = torch.zeros(64, 33, dtype=torch.complex64)
    template_dft = torch.zeros(template_shape, dtype=torch.complex64)
    filters = torch.ones(32, 17, dtype=torch.complex64)
    with pytest.raises(ValueError, match="square/cubic"):
        torch_2dtm.match_template_dft_2d(
            image_dft=image_dft,
            template_dft=template_dft,
            rotation_matrices=torch.eye(3).unsqueeze(0),
            filters=filters,
            image_shape=(64, 64),
        )
