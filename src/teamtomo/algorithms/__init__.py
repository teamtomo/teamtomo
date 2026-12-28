"""Algorithms packages for cryo-EM and cryo-ET operations."""

# Import all algorithm packages
try:
    import torch_2dtm
except ImportError:
    torch_2dtm = None  # type: ignore[assignment]

try:
    import torch_motion_correction
except ImportError:
    torch_motion_correction = None  # type: ignore[assignment]

try:
    import torch_cryoeraser
except ImportError:
    torch_cryoeraser = None  # type: ignore[assignment]

try:
    import torch_ctf_estimation
except ImportError:
    torch_ctf_estimation = None  # type: ignore[assignment]

try:
    import torch_estimate_tomogram_misalignment
except ImportError:
    torch_estimate_tomogram_misalignment = None  # type: ignore[assignment]

try:
    import torch_refine_tilt_axis_angle
except ImportError:
    torch_refine_tilt_axis_angle = None  # type: ignore[assignment]

try:
    import torch_segment_micrograph
except ImportError:
    torch_segment_micrograph = None  # type: ignore[assignment]

try:
    import torch_segment_tomogram
except ImportError:
    torch_segment_tomogram = None  # type: ignore[assignment]

try:
    import torch_tilt_selection
except ImportError:
    torch_tilt_selection = None  # type: ignore[assignment]

try:
    import torch_tiltxcorr
except ImportError:
    torch_tiltxcorr = None  # type: ignore[assignment]

try:
    import torch_local_resolution
except ImportError:
    torch_local_resolution = None  # type: ignore[assignment]

try:
    import torch_reconstruct_tomogram
except ImportError:
    torch_reconstruct_tomogram = None  # type: ignore[assignment]

try:
    import torch_tsa_fit_to_tracks
except ImportError:
    torch_tsa_fit_to_tracks = None  # type: ignore[assignment]

try:
    import torch_tsa_fiducial_tracking
except ImportError:
    torch_tsa_fiducial_tracking = None  # type: ignore[assignment]

try:
    import torch_tsa_minimize_learned_misalignment
except ImportError:
    torch_tsa_minimize_learned_misalignment = None  # type: ignore[assignment]

try:
    import torch_tsa_projection_matching
except ImportError:
    torch_tsa_projection_matching = None  # type: ignore[assignment]

try:
    import torch_noise2noise_denoising
except ImportError:
    torch_noise2noise_denoising = None  # type: ignore[assignment]

try:
    import ttts_noise2noise_and_wedge_filling
except ImportError:
    ttts_noise2noise_and_wedge_filling = None  # type: ignore[assignment]

__all__ = [
    "torch_2dtm",
    "torch_motion_correction",
    "torch_cryoeraser",
    "torch_ctf_estimation",
    "torch_estimate_tomogram_misalignment",
    "torch_refine_tilt_axis_angle",
    "torch_segment_micrograph",
    "torch_segment_tomogram",
    "torch_tilt_selection",
    "torch_tiltxcorr",
    "torch_local_resolution",
    "torch_reconstruct_tomogram",
    "torch_tsa_fit_to_tracks",
    "torch_tsa_fiducial_tracking",
    "torch_tsa_minimize_learned_misalignment",
    "torch_tsa_projection_matching",
    "torch_noise2noise_denoising",
    "ttts_noise2noise_and_wedge_filling",
]
