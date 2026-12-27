"""The filters give the same values on a GPU as on the CPU."""

import pytest
import torch

from torch_fourier_filter.bandpass import bandpass_filter, bandpass_filter_hyptan
from torch_fourier_filter.dft_utils import (
    rotational_average_dft_2d,
    rotational_average_dft_3d,
)
from torch_fourier_filter.envelopes import b_envelope

DEVICES = [
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA not available"
        ),
    ),
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="MPS not available"
        ),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("filter_function", [bandpass_filter, bandpass_filter_hyptan])
def test_bandpass_filters(filter_function, device):
    args = (0.1, 0.3, 0.05, (31, 34, 33), True, False)
    result = filter_function(*args, device=device)
    assert result.device.type == device
    expected = filter_function(*args, device="cpu")
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_b_envelope(device):
    result, expected = (
        b_envelope(80.0, (48, 50), 1.3, rfft=True, fftshift=False, device=d)
        for d in (device, "cpu")
    )
    assert result.device.type == device
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("return_1d_average", [True, False])
@pytest.mark.parametrize("rfft", [True, False])
@pytest.mark.parametrize(
    ("rotational_average", "image_shape"),
    [(rotational_average_dft_2d, (32, 32)), (rotational_average_dft_3d, (16, 32, 32))],
)
def test_rotational_average(
    rotational_average, image_shape, rfft, return_1d_average, device
):
    generator = torch.Generator().manual_seed(0)
    fftn = torch.fft.rfftn if rfft else torch.fft.fftn
    power_spectrum = fftn(torch.rand(image_shape, generator=generator)).abs() ** 2
    kwargs = {"rfft": rfft, "return_1d_average": return_1d_average}
    expected = rotational_average(power_spectrum, image_shape, **kwargs)
    result = rotational_average(power_spectrum.to(device), image_shape, **kwargs)
    for actual, reference in zip(result, expected, strict=True):
        assert actual.device.type == device
        torch.testing.assert_close(actual.cpu(), reference, rtol=1e-4, atol=1e-5)
