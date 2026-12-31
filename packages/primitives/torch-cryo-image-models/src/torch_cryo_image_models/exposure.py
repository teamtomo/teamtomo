"""An exposure: the dose-fractionated frames of one exposure and their metadata."""

import copy
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import cast

import torch
from torch_ctf import CTF

LocalShiftFn = Callable[[torch.Tensor], torch.Tensor]


def shifts_to_device(
    shifts: LocalShiftFn | None, device: torch.device | str
) -> LocalShiftFn | None:
    """`shifts.to(device)` for a shift model that has `to`, else `shifts` itself."""
    if shifts is not None and hasattr(shifts, "to"):
        return cast("LocalShiftFn", shifts.to(device))
    return shifts


@dataclass(kw_only=True)
class Exposure:
    """One dose-fractionated exposure: its metadata and, optionally, its frames.

    Motion correction turns an exposure into a micrograph, as reconstruction turns
    a tilt series into a tomogram. An exposure without frames describes one whose
    frames are not loaded, such as each image of a `TiltSeries`.

    Attributes
    ----------
    frames : torch.Tensor | None
        ``(t, h, w)`` frames, row 0 at the bottom (as IMOD displays them), or None
        when they are not loaded. Default None.
    frames_path : Path | str | None
        The movie file holding the frames (TIFF, EER, MRC, ...). Stored as a
        `Path` and never read here. Default None.
    n_frames : int
        Number of frames ``t``. Taken from `frames` or from a ``(t,)``
        `dose_per_frame` when either is given; otherwise required. An exposure
        known only by its total dose is one frame holding all of it.
    pixel_spacing : float
        Pixel spacing in Angstroms.
    dose_per_frame : float or torch.Tensor
        Electron dose per frame in electrons per square Angstrom: one value for
        every frame, or a ``(t,)`` tensor for frames of different dose (e.g. an
        EER exposure whose last group holds fewer EER frames).
    pre_exposure : float
        Dose the specimen received before this exposure, in electrons per square
        Angstrom (e.g. from earlier images of a tilt series). Default 0.
    voltage : float
        Acceleration voltage in kV. Default 300.
    ctf : torch_ctf.CTF | None
        The CTF fitted for this exposure, at the image centre: every field a
        scalar. Moved to the device of `frames`. Default None (not fitted).
    frame_shifts : torch.Tensor | None
        ``(t, 2)`` global motion, ``(y, x)`` in Angstroms: a point at position
        ``p`` in the aligned exposure is at ``p + frame_shifts[i]`` in frame
        ``i``, as `TiltSeries.sample_translations` place a projected point on
        its tilt image. Moved to the device of `frames`. Default None (not
        aligned, the same as all zeros).
    local_shifts_2d : Callable[[torch.Tensor], torch.Tensor] | None
        Optional local motion on top of `frame_shifts`, as
        `TiltSeries.local_shifts_2d`: called in `frame_positions` with the
        aligned positions ``(n_points, t, 2)`` (``(y, x)``, Angstroms) and
        returns an additive correction of the same shape. Moved by `to` if it
        has a `to` method itself. Default None.
    """

    frames: torch.Tensor | None = None
    frames_path: Path | str | None = None
    n_frames: int | None = None
    pixel_spacing: float
    dose_per_frame: float | torch.Tensor
    pre_exposure: float = 0.0
    voltage: float = 300.0
    ctf: CTF | None = None
    frame_shifts: torch.Tensor | None = None
    local_shifts_2d: LocalShiftFn | None = None

    def __post_init__(self) -> None:
        """Check the frames' shape and the metadata's ranges."""
        if self.frames_path is not None:
            self.frames_path = Path(self.frames_path)
        self.n_frames = self._resolve_n_frames()
        if self.pixel_spacing <= 0:
            raise ValueError(f"pixel_spacing must be > 0, got {self.pixel_spacing}")
        if isinstance(self.dose_per_frame, torch.Tensor):
            if (self.dose_per_frame < 0).any():
                raise ValueError("dose_per_frame must be >= 0")
        elif self.dose_per_frame < 0:
            raise ValueError("dose_per_frame must be >= 0")
        if self.pre_exposure < 0:
            raise ValueError("pre_exposure must be >= 0")
        if self.voltage <= 0:
            raise ValueError(f"voltage must be > 0, got {self.voltage}")
        if self.ctf is not None:
            for field in fields(self.ctf):
                value = getattr(self.ctf, field.name)
                if value is not None and value.ndim != 0:
                    raise ValueError(
                        f"ctf.{field.name} has shape {tuple(value.shape)}: an "
                        "exposure's CTF holds one value per field"
                    )
            if self.frames is not None:
                self.ctf = self.ctf.to(self.frames.device)
        if self.frame_shifts is not None:
            self.frame_shifts = torch.as_tensor(
                self.frame_shifts,
                dtype=torch.get_default_dtype(),
                device=None if self.frames is None else self.frames.device,
            )
            if self.frame_shifts.shape != (self.n_frames, 2):
                raise ValueError(
                    f"frame_shifts must be ({self.n_frames}, 2), got shape "
                    f"{tuple(self.frame_shifts.shape)}"
                )

    def _resolve_n_frames(self) -> int:
        counts = {}
        if self.frames is not None:
            if self.frames.ndim != 3:
                raise ValueError(
                    f"frames must be (t, h, w), got shape {tuple(self.frames.shape)}"
                )
            counts["frames"] = self.frames.shape[0]
        if isinstance(self.dose_per_frame, torch.Tensor):
            if self.dose_per_frame.ndim != 1:
                raise ValueError(
                    "dose_per_frame must be a float or a (t,) tensor, got shape "
                    f"{tuple(self.dose_per_frame.shape)}"
                )
            counts["dose_per_frame"] = self.dose_per_frame.shape[0]
        if self.n_frames is not None:
            counts["n_frames"] = self.n_frames
        if not counts:
            raise ValueError(
                "the number of frames is unknown: pass frames, a (t,) "
                "dose_per_frame or n_frames"
            )
        if len(set(counts.values())) > 1:
            raise ValueError(f"the numbers of frames disagree: {counts}")
        n_frames = next(iter(counts.values()))
        if n_frames < 1:
            raise ValueError(f"n_frames must be >= 1, got {n_frames}")
        return n_frames

    @property
    def total_dose(self) -> float:
        """Dose at the end of the exposure, pre-exposure included."""
        if isinstance(self.dose_per_frame, torch.Tensor):
            return self.pre_exposure + float(self.dose_per_frame.sum())
        n_frames = cast("int", self.n_frames)  # resolved in __post_init__
        return self.pre_exposure + n_frames * self.dose_per_frame

    def to(self, device: torch.device | str) -> "Exposure":
        """A new Exposure with every tensor on the device.

        Parameters
        ----------
        device : torch.device | str
            Device to move `frames`, a per-frame `dose_per_frame`, `ctf`,
            `frame_shifts` and `local_shifts_2d` to. A `local_shifts_2d` without
            a `to` method is kept as it is.

        Returns
        -------
        Exposure
            A copy of this exposure on `device`; this one is unchanged, except
            that a `torch.nn.Module` as `local_shifts_2d` moves in place.
        """
        moved = copy.copy(self)
        for name in ("frames", "dose_per_frame", "ctf", "frame_shifts"):
            value = getattr(self, name)
            if isinstance(value, torch.Tensor | CTF):
                setattr(moved, name, value.to(device))
        moved.local_shifts_2d = shifts_to_device(self.local_shifts_2d, device)
        return moved

    def frame_positions(self, points_yx: torch.Tensor) -> torch.Tensor:
        """Positions of points of the aligned exposure in every frame.

        Adds `frame_shifts`, then `local_shifts_2d` evaluated at the shifted
        positions, as `TiltSeries.project_points` adds `sample_translations`
        and then `local_shifts_2d`.

        Parameters
        ----------
        points_yx : torch.Tensor
            ``(n_points, 2)`` positions in the aligned exposure, ``(y, x)`` in
            Angstroms.

        Returns
        -------
        torch.Tensor
            ``(n_points, t, 2)`` positions in each frame, ``(y, x)`` in
            Angstroms.
        """
        positions = points_yx[:, None, :].expand(-1, self.n_frames, -1)
        if self.frame_shifts is not None:
            positions = positions + self.frame_shifts.to(positions.device)
        if self.local_shifts_2d is not None:
            positions = positions + self.local_shifts_2d(positions)
        return positions
