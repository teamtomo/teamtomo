"""Helper dataclasses for grouping related parameters in motion correction."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch_grid_utils.patch_grid import patch_grid_centers

from torch_motion_correction.patch_utils import ImagePatchIterator
from torch_motion_correction.utils import make_early_stopper


@dataclass
class FourierFilterConfig:
    """Configuration for Fourier-space filtering applied during motion estimation.

    Parameters
    ----------
    b_factor : float
        B-factor in Angstroms^2 used to downweight high-frequency content.
        Default is 500.
    frequency_range : tuple[float, float]
        Bandpass frequency range as (low_cutoff, high_cutoff) in Angstroms.
        Default is (300, 10).
    """

    b_factor: float = 500
    frequency_range: tuple[float, float] = (300, 10)


@dataclass
class PatchSamplingConfig:
    """Configuration for patch extraction from a movie.

    Groups patch shape and overlap fraction and provides a convenience method to
    construct an :class:`~torch_motion_correction.patch_utils.ImagePatchIterator`.

    Parameters
    ----------
    patch_shape : tuple[int, int]
        Patch dimensions as (height, width) in pixels.
    overlap : float
        Fraction of the patch size to use as overlap between adjacent patches.
        Must be in [0, 1). Default is 0.5 (50% overlap).
    distribute_patches : bool
        Whether to distribute patches evenly across the image. Default is True.
    """

    patch_shape: tuple[int, int]
    overlap: float = 0.5
    distribute_patches: bool = True

    @property
    def patch_step(self) -> tuple[int, int]:
        """Step size between patches derived from patch_shape and overlap."""
        ph, pw = self.patch_shape
        return (
            max(1, int(ph * (1 - self.overlap))),
            max(1, int(pw * (1 - self.overlap))),
        )

    def get_patch_iterator(
        self,
        image: torch.Tensor,
        device: torch.device | None = None,
    ) -> ImagePatchIterator:
        """Build an :class:`~torch_motion_correction.patch_utils.ImagePatchIterator`.

        Parameters
        ----------
        image : torch.Tensor
            Movie frames with shape (t, H, W).
        device : torch.device, optional
            Device on which to place the patch position tensors.

        Returns
        -------
        ImagePatchIterator
            Iterator that yields (patch_batch, patch_centers) mini-batches.
        """
        t, h, w = image.shape
        ph, pw = self.patch_shape
        step_h, step_w = self.patch_step
        patch_positions = patch_grid_centers(
            image_shape=(t, h, w),
            patch_shape=(1, ph, pw),
            patch_step=(1, step_h, step_w),
            distribute_patches=self.distribute_patches,
            device=device,
        )
        return ImagePatchIterator(
            image=image,
            patch_size=self.patch_shape,
            control_points=patch_positions,
        )


@dataclass
class OptimizationConfig:
    """Configuration for the gradient-based optimization in local motion estimation.

    Parameters
    ----------
    max_iterations : int
        Maximum number of optimization iterations. Default is 100. With "lbfgs"
        this bounds the iterations of a single LBFGS call, which stops once
        converged (its tolerances are settable through ``optimizer_kwargs``); the
        trajectory then records each loss evaluation, line-search trials
        included.
    optimizer_type : str
        Optimizer to use. One of "adam", "sgd", "rmsprop", "lbfgs".
        Default is "adam".
    loss_type : str
        Loss function to minimize. One of "mse", "ncc", "cc". Default is "mse".
    grid_type : str
        Cubic spline interpolation type for the deformation field being optimized.
        Either "catmull_rom" or "bspline". Default is "catmull_rom".
    optimizer_kwargs : dict, optional
        Additional keyword arguments forwarded to the optimizer constructor. For
        "lbfgs", ``lr`` is the L1 length in Angstrom of the first step (the loss
        is scaled to make it so) and is best left at its default of 1: larger
        values, such as an Adam learning rate, cost more loss evaluations.
    early_stopping : bool
        Whether to enable early stopping. Not used by "lbfgs", which stops on its
        own tolerances. Default is False.
    early_stopping_patience : int
        Number of steps without significant improvement before stopping. Default is 5.
    early_stopping_window_size : int
        Number of recent loss values to average for smoothing. Default is 3.
    early_stopping_tolerance : float
        Minimum relative improvement in the smoothed loss to reset the patience
        counter. Default is 1e-5.
    patch_batch_size : int | None
        Number of patches processed together when computing the loss. Every patch
        counts the same whatever the batch size, so this only trades speed for
        memory. None processes all patches in one batch. Default is 64.
    compile_loss : bool
        Whether to compile the per-batch loss with ``torch.compile``. Each iteration
        is faster but the first call in a process compiles for tens of seconds, so
        this pays off when aligning many movies of the same size in one process.
        Default is False.
    """

    max_iterations: int = 100
    optimizer_type: str = "adam"
    loss_type: str = "mse"
    grid_type: str = "catmull_rom"
    optimizer_kwargs: dict | None = None
    early_stopping_patience: int = 5
    early_stopping_window_size: int = 3
    early_stopping_tolerance: float = 1e-5
    early_stopping: bool = False
    patch_batch_size: int | None = 64
    compile_loss: bool = False

    def build_early_stopper(self) -> Callable[[float], bool] | None:
        """Return a stateful early-stopping callable, or None if disabled."""
        if not self.early_stopping:
            return None

        return make_early_stopper(
            patience=self.early_stopping_patience,
            window_size=self.early_stopping_window_size,
            tolerance=self.early_stopping_tolerance,
        )


@dataclass
class XCRefinementConfig:
    """Post-processing configuration for cross-correlation motion estimation.

    Cross-correlation peaks are always refined to sub-pixel precision.

    Parameters
    ----------
    temporal_smoothing : bool
        Whether to apply Savitzky-Golay temporal smoothing across frames for
        each patch position. Default is True.
    smoothing_window_size : int
        Window size for temporal smoothing (must be odd). Default is 5.
    outlier_rejection : bool
        Whether to replace outlier patch shifts with the mean of valid patches.
        Default is True.
    outlier_threshold : float
        Distance from the median, in robust standard deviations (1.4826 times the
        median absolute deviation), above which a patch shift is considered an
        outlier. Shifts within one pixel of the median are never outliers.
        Default is 3.0.
    spatial_control_points : tuple[int, int] or None
        (y, x) number of control points of the spline fitted by least squares to
        the patch shifts, evenly spaced from the first patch center to the last.
        Fewer control points average out more of the noise in the shifts, but
        also more of the motion that varies over short distances. From 2 to the
        number of patch centers along each axis, with which the spline passes
        through the shifts; numbers outside that range are clamped to it. Default
        is None: control points about a patch apart, since each shift is the
        motion averaged over its patch.
    """

    temporal_smoothing: bool = True
    smoothing_window_size: int = 5
    outlier_rejection: bool = True
    outlier_threshold: float = 3.0
    spatial_control_points: tuple[int, int] | None = None
