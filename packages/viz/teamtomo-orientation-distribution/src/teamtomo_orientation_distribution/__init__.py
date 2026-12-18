"""Plot the distribution of viewing directions of a set of poses.

One public function, :func:`plot_orientation_distribution`: zyx rotation
matrices in, a matplotlib figure and polar axes out.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("teamtomo-orientation-distribution")
except PackageNotFoundError:
    __version__ = "uninstalled"

from teamtomo_orientation_distribution._plot import plot_orientation_distribution

__all__ = ["__version__", "plot_orientation_distribution"]
