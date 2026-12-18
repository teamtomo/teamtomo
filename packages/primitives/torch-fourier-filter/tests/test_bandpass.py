import pytest
import torch

from torch_fourier_filter.bandpass import bandpass_filter, bandpass_filter_hyptan


def test_bandpass_filter():
    freqs = torch.fft.fftfreq(20)
    in_band_idx = torch.logical_and(freqs >= 0.2, freqs <= 0.4)
    lower_idx = torch.logical_and(freqs >= 0.1, freqs <= 0.2)
    upper_idx = freqs > 0.4
    lower_falloff = torch.cos((torch.pi / 2) * ((freqs[lower_idx] - 0.2) / 0.1))
    upper_falloff = torch.cos((torch.pi / 2) * ((freqs[upper_idx] - 0.4) / 0.1))

    bp_filter = bandpass_filter(
        low=0.2,
        high=0.4,
        falloff=0.1,
        image_shape=(20, 1),
        rfft=False,
        fftshift=False,
        device=freqs.device,
    )

    assert torch.all(bp_filter[in_band_idx] == 1)
    assert torch.allclose(bp_filter[lower_idx], lower_falloff.view((-1, 1)), atol=1e-6)
    assert torch.allclose(bp_filter[upper_idx], upper_falloff.view((-1, 1)), atol=1e-6)


@pytest.mark.parametrize("low,high", [(0.3, 0.2), (0.2, 0.2)])
def test_bandpass_filter_rejects_an_empty_band(low, high):
    with pytest.raises(ValueError, match="band is empty"):
        bandpass_filter(
            low=low,
            high=high,
            falloff=0.0,
            image_shape=(20, 1),
            rfft=False,
            fftshift=False,
        )


def test_bandpass_filter_hyptan():
    image_shape = (20, 1)
    device = torch.device("cpu")
    hyp = bandpass_filter_hyptan(
        low=0.2,
        high=0.4,
        falloff=0.1,
        image_shape=image_shape,
        rfft=False,
        fftshift=False,
        device=device,
    )
    cos = bandpass_filter(
        low=0.2,
        high=0.4,
        falloff=0.1,
        image_shape=image_shape,
        rfft=False,
        fftshift=False,
        device=device,
    )
    assert hyp.shape == cos.shape
    assert torch.all(torch.isfinite(hyp))
    assert torch.all(hyp >= 0)
    assert torch.isclose(hyp.max(), torch.tensor(1.0))
    assert not torch.allclose(hyp, cos)
