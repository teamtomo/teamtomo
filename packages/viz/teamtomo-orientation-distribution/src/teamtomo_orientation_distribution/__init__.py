"""Plot the distribution of viewing directions in a cryo-EM particle set.

Poses are zyx rotation matrices ``R``: the particle image is a projection along z
of the volume rotated by ``R``, so its viewing direction is ``R[0, :]`` (zyx).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("teamtomo-orientation-distribution")
except PackageNotFoundError:
    __version__ = "uninstalled"

from teamtomo_orientation_distribution._h3_grid import (
    MAX_RESOLUTION,
    bin_directions,
    cell_to_direction,
    counts_to_density,
    direction_to_cell,
)
from teamtomo_orientation_distribution._image import (
    hemisphere_directions,
    hemisphere_image,
    orientation_distribution_image,
)
from teamtomo_orientation_distribution._io import (
    read_cryosparc_poses,
    read_poses,
    read_relion_poses,
)
from teamtomo_orientation_distribution._plot import plot_orientation_distribution
from teamtomo_orientation_distribution._poses import (
    cryosparc_pose_to_rotation_matrix,
    relion_euler_to_rotation_matrix,
    relion_rot_tilt_to_viewing_direction,
    viewing_direction_to_relion_rot_tilt,
    viewing_directions,
)
from teamtomo_orientation_distribution._symmetry import (
    expand_symmetry,
    symmetry_operators,
)

__all__ = [
    "MAX_RESOLUTION",
    "__version__",
    "bin_directions",
    "cell_to_direction",
    "counts_to_density",
    "cryosparc_pose_to_rotation_matrix",
    "direction_to_cell",
    "expand_symmetry",
    "hemisphere_directions",
    "hemisphere_image",
    "orientation_distribution_image",
    "plot_orientation_distribution",
    "read_cryosparc_poses",
    "read_poses",
    "read_relion_poses",
    "relion_euler_to_rotation_matrix",
    "relion_rot_tilt_to_viewing_direction",
    "symmetry_operators",
    "viewing_direction_to_relion_rot_tilt",
    "viewing_directions",
]
