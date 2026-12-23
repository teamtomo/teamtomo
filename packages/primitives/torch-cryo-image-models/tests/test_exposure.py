import pytest
import torch

from torch_cryo_image_models import Exposure


@pytest.mark.parametrize(
    ("dose_per_frame", "total_dose"),
    [
        (0.43, 8.6 + 4.3),
        # an EER exposure whose last group holds 4 EER frames instead of 7
        (torch.tensor([0.7] * 9 + [0.4]), 8.6 + 6.3 + 0.4),
    ],
)
def test_exposure_holds_frames_and_metadata(dose_per_frame, total_dose):
    exposure = Exposure(
        frames=torch.zeros(10, 8, 6),
        pixel_spacing=1.07,
        dose_per_frame=dose_per_frame,
        pre_exposure=8.6,
    )
    assert exposure.n_frames == 10
    assert exposure.voltage == 300.0
    assert exposure.total_dose == pytest.approx(total_dose)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"frames": torch.zeros(8, 6)}, "frames must be"),
        ({"pixel_spacing": 0.0}, "pixel_spacing"),
        ({"dose_per_frame": -1.0}, "dose_per_frame"),
        ({"dose_per_frame": torch.ones(9)}, "dose_per_frame"),
        ({"dose_per_frame": -torch.ones(10)}, "dose_per_frame"),
        ({"pre_exposure": -1.0}, "pre_exposure"),
        ({"voltage": 0.0}, "voltage"),
    ],
)
def test_exposure_rejects_invalid_metadata(kwargs, match):
    arguments = {"frames": torch.zeros(10, 8, 6), "pixel_spacing": 1.0}
    arguments |= {"dose_per_frame": 1.0} | kwargs
    with pytest.raises(ValueError, match=match):
        Exposure(**arguments)
