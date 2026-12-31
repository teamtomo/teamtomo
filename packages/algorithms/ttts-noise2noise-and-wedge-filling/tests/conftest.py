import pytest
import torch
from torch_cryo_image_models import TiltSeries
from torch_ctf import CTF


@pytest.fixture
def make_tilt_series():
    """Function which makes a tilt series with a CTF."""

    def make(lowest=-60.0, highest=60.0, defocus_um=4.5, stage2tomo=None, **kwargs):
        tilt_angles = torch.linspace(lowest, highest, 41)
        if stage2tomo is not None and stage2tomo.shape == (3, 3):
            stage2tomo = torch.block_diag(stage2tomo, torch.ones(1))
        return TiltSeries(
            tilt_angles=tilt_angles,
            tilt_axis_angle=torch.tensor(85.0),
            sample_translations=torch.zeros((len(tilt_angles), 2)),
            stage2tomo=stage2tomo,
            ctf=CTF(
                defocus_um=defocus_um,
                voltage_kev=300.0,
                spherical_aberration_mm=2.7,
                amplitude_contrast_fraction=0.07,
                phase_shift_degrees=0.0,
            ),
            **kwargs,
        )

    return make
