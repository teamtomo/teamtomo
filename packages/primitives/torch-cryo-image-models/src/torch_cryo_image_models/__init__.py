"""Data models for cryo-EM/ET images, their metadata and preprocessing."""

from importlib.metadata import PackageNotFoundError, version

from torch_cryo_image_models.ctf import (
    calculate_ctf_at_defocus,
    calculate_ctf_at_points,
    calculate_defocus_at_points,
    calculate_defocus_gradient,
)
from torch_cryo_image_models.detector import (
    apply_gain,
    correct_defects,
    find_hot_pixels,
    find_reference_orientation,
    orient_reference,
    orientation_from_motioncor,
    remove_hot_pixels,
    subtract_dark,
)
from torch_cryo_image_models.exposure import Exposure
from torch_cryo_image_models.io import (
    from_aretomo_output,
    from_etomo_directory,
    from_warp_xml,
    load_tilt_series_images,
)
from torch_cryo_image_models.movement_grid import MovementGrid
from torch_cryo_image_models.particle_images import (
    ParticleImages,
    calculate_transfer_function,
    extract_particle_images,
)
from torch_cryo_image_models.preprocessing import preprocess_tilt_series_images
from torch_cryo_image_models.provenance import loader_provenance
from torch_cryo_image_models.tilt_series import TiltSeries
from torch_cryo_image_models.utils import normalize_on_central_crop, subtract_plane
from torch_cryo_image_models.whitening import whiten_tilt_images

try:
    __version__ = version("torch-cryo-image-models")
except PackageNotFoundError:
    __version__ = "uninstalled"

TiltSeries.from_aretomo_output = classmethod(  # type: ignore[attr-defined]
    lambda cls, *args, **kwargs: from_aretomo_output(*args, **kwargs)
)
TiltSeries.from_etomo_directory = classmethod(  # type: ignore[attr-defined]
    lambda cls, *args, **kwargs: from_etomo_directory(*args, **kwargs)
)
TiltSeries.from_warp_xml = classmethod(  # type: ignore[attr-defined]
    lambda cls, *args, **kwargs: from_warp_xml(*args, **kwargs)
)

__all__ = [
    "Exposure",
    "MovementGrid",
    "ParticleImages",
    "TiltSeries",
    "apply_gain",
    "calculate_ctf_at_defocus",
    "calculate_ctf_at_points",
    "calculate_defocus_at_points",
    "calculate_defocus_gradient",
    "calculate_transfer_function",
    "correct_defects",
    "extract_particle_images",
    "find_hot_pixels",
    "find_reference_orientation",
    "load_tilt_series_images",
    "loader_provenance",
    "normalize_on_central_crop",
    "orient_reference",
    "orientation_from_motioncor",
    "preprocess_tilt_series_images",
    "remove_hot_pixels",
    "subtract_dark",
    "subtract_plane",
    "whiten_tilt_images",
]
