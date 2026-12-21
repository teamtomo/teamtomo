import pytest
import torch

from torch_exposure import Exposure


def test_exposure_holds_frames_and_metadata():
    exposure = Exposure(
        frames=torch.zeros(10, 8, 6),
        pixel_spacing=1.07,
        dose_per_frame=0.43,
        pre_exposure=8.6,
    )
    assert exposure.n_frames == 10
    assert exposure.voltage == 300.0
    assert exposure.total_dose == pytest.approx(8.6 + 4.3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"frames": torch.zeros(8, 6)}, "frames must be"),
        ({"pixel_spacing": 0.0}, "pixel_spacing"),
        ({"dose_per_frame": -1.0}, "dose_per_frame"),
        ({"pre_exposure": -1.0}, "pre_exposure"),
        ({"voltage": 0.0}, "voltage"),
    ],
)
def test_exposure_rejects_invalid_metadata(kwargs, match):
    arguments = {"frames": torch.zeros(10, 8, 6), "pixel_spacing": 1.0}
    arguments |= {"dose_per_frame": 1.0} | kwargs
    with pytest.raises(ValueError, match=match):
        Exposure(**arguments)
