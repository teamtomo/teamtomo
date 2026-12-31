"""Level the sample of a cryo-ET tilt series.

`level_sample` finds the sample in a binned reconstruction and sets the tilt
series' `stage2tomo` so that the sample is flat and centred in z. It changes
nothing else in the tilt series.

The sample is found with the ``void`` network of easymode, the work of Mart G. F.
So-Last and colleagues (https://github.com/mgflast/easymode; So-Last et al. 2026,
bioRxiv 10.64898/2026.05.19.726344), run by torch-segment-tomogram.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ttts-level-sample")
except PackageNotFoundError:
    __version__ = "uninstalled"

from ttts_level_sample._level import (
    LevelledSample,
    level_sample,
    levelling_transform,
    segment_sample,
)
from ttts_level_sample._slab import SampleSlab, fit_sample_slab, refine_sample_slab

__all__ = [
    "LevelledSample",
    "SampleSlab",
    "fit_sample_slab",
    "level_sample",
    "levelling_transform",
    "refine_sample_slab",
    "segment_sample",
]
