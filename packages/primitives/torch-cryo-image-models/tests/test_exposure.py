from pathlib import Path

import pytest
import torch
from torch_ctf import CTF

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
        ({"n_frames": 9}, "numbers of frames disagree"),
        ({"pixel_spacing": 0.0}, "pixel_spacing"),
        ({"dose_per_frame": -1.0}, "dose_per_frame"),
        ({"dose_per_frame": torch.ones(9)}, "dose_per_frame"),
        ({"dose_per_frame": -torch.ones(10)}, "dose_per_frame"),
        ({"pre_exposure": -1.0}, "pre_exposure"),
        ({"voltage": 0.0}, "voltage"),
        ({"frame_shifts": torch.zeros(9, 2)}, "frame_shifts"),
        ({"ctf": CTF(torch.ones(10), 300.0, 2.7, 0.07, 0.0)}, "one value per field"),
    ],
)
def test_exposure_rejects_invalid_metadata(kwargs, match):
    arguments = {"frames": torch.zeros(10, 8, 6), "pixel_spacing": 1.0}
    arguments |= {"dose_per_frame": 1.0} | kwargs
    with pytest.raises(ValueError, match=match):
        Exposure(**arguments)


def _ctf():
    return CTF(
        defocus_um=1.5,
        voltage_kev=300.0,
        spherical_aberration_mm=2.7,
        amplitude_contrast_fraction=0.07,
        phase_shift_degrees=0.0,
    )


def test_exposure_holds_ctf_and_motion():
    shifts = [[0.5 * i, -0.25 * i] for i in range(10)]
    exposure = Exposure(
        frames=torch.zeros(10, 8, 6),
        pixel_spacing=1.0,
        dose_per_frame=1.0,
        ctf=_ctf(),
        frame_shifts=shifts,
    )
    assert exposure.ctf.defocus_um == pytest.approx(1.5)
    assert isinstance(exposure.frame_shifts, torch.Tensor)
    torch.testing.assert_close(exposure.frame_shifts, torch.tensor(shifts))


def test_frame_positions_add_frame_shifts_then_local_shifts():
    """As `TiltSeries.project_points`: the global shift first, then the local
    model evaluated at the shifted position."""
    frame_shifts = torch.stack([torch.arange(4.0), -torch.arange(4.0)], dim=-1)

    def local_shifts_2d(positions):
        return 0.1 * positions

    exposure = Exposure(
        frames=torch.zeros(4, 8, 6),
        pixel_spacing=1.0,
        dose_per_frame=1.0,
        frame_shifts=frame_shifts,
        local_shifts_2d=local_shifts_2d,
    )
    points = torch.tensor([[10.0, 20.0], [-5.0, 0.0]])
    positions = exposure.frame_positions(points)
    shifted = points[:, None, :] + frame_shifts
    assert positions.shape == (2, 4, 2)
    torch.testing.assert_close(positions, 1.1 * shifted)


def test_frame_positions_without_motion_are_the_points():
    exposure = Exposure(
        frames=torch.zeros(3, 8, 6), pixel_spacing=1.0, dose_per_frame=1.0
    )
    points = torch.tensor([[1.0, 2.0]])
    torch.testing.assert_close(
        exposure.frame_positions(points), points.expand(3, -1)[None]
    )


@pytest.mark.parametrize(
    ("kwargs", "n_frames", "total_dose"),
    [
        ({"n_frames": 10, "dose_per_frame": 0.4}, 10, 2.0 + 4.0),
        ({"dose_per_frame": torch.tensor([0.5, 0.5, 0.2])}, 3, 2.0 + 1.2),
        # a tilt of a tilt series, known only by its total dose: one frame
        ({"n_frames": 1, "dose_per_frame": 3.0}, 1, 2.0 + 3.0),
    ],
)
def test_exposure_without_frames(kwargs, n_frames, total_dose):
    exposure = Exposure(pixel_spacing=1.0, pre_exposure=2.0, ctf=_ctf(), **kwargs)
    assert exposure.frames is None
    assert exposure.n_frames == n_frames
    assert exposure.total_dose == pytest.approx(total_dose)


def test_exposure_keeps_the_path_of_its_movie():
    exposure = Exposure(
        frames_path="movies/TS_01_001.eer",
        n_frames=40,
        pixel_spacing=1.0,
        dose_per_frame=0.1,
    )
    assert exposure.frames_path == Path("movies/TS_01_001.eer")
    assert exposure.frames is None


def test_exposure_without_frames_needs_their_number():
    with pytest.raises(ValueError, match="number of frames is unknown"):
        Exposure(pixel_spacing=1.0, dose_per_frame=1.0)


def test_exposure_without_frames_holds_its_motion():
    exposure = Exposure(
        n_frames=3, pixel_spacing=1.0, dose_per_frame=1.0, frame_shifts=[[0, 0]] * 3
    )
    assert exposure.frame_shifts.shape == (3, 2)
    assert exposure.frame_shifts.dtype == torch.get_default_dtype()
    assert exposure.frame_positions(torch.zeros(1, 2)).shape == (1, 3, 2)
    with pytest.raises(ValueError, match="frame_shifts must be"):
        Exposure(
            n_frames=3, pixel_spacing=1.0, dose_per_frame=1.0, frame_shifts=[[0, 0]]
        )
