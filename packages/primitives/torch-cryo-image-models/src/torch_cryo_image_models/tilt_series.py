"""Tilt series geometry and point projection for cryo-ET."""

import copy
from collections.abc import Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import einops
import numpy as np
import torch
import torch.nn.functional as F
from torch_affine_utils import homogenise_coordinates
from torch_affine_utils.transforms_3d import Rx, Ry, Rz, S, T
from torch_ctf import CTF

from torch_cryo_image_models.exposure import (
    Exposure,
    LocalShiftFn,
    shifts_to_device,
)


def _writable(data):
    if isinstance(data, np.ndarray) and not data.flags.writeable:
        data = data.copy()
    return data


def _as_tensor(data, device: torch.device | str) -> torch.Tensor:
    # dtype and device in one call: MPS has no float64 to convert from
    return torch.as_tensor(_writable(data), dtype=torch.float32, device=device)


def _check_ctf(ctf: CTF, n_tilts: int) -> None:
    """Every CTF field must be a scalar or have one value per tilt."""
    for field in fields(ctf):
        value = getattr(ctf, field.name)
        if value is not None and value.shape not in ((), (n_tilts,)):
            raise ValueError(
                f"ctf.{field.name} has shape {tuple(value.shape)}: expected a "
                f"scalar or one value per tilt, ({n_tilts},)"
            )


def _ctf_tensors(ctf: CTF) -> list[torch.Tensor]:
    return [
        value
        for field in fields(ctf)
        if (value := getattr(ctf, field.name)) is not None
    ]


class TiltSeries:
    """Tilt series alignment geometry and 3D -> 2D point projection.

    Holds alignment parameters, all in Angstroms, plus metadata describing
    where matching raw tilt images live (`image_path`, `image_indices`,
    `pixel_spacing`) and what the series was built with (`provenance`). It
    never reads or holds image pixel data itself - see
    `torch_cryo_image_models.io.load_tilt_series_images` and
    `torch_cryo_image_models.preprocessing` for that. `project_points` maps 3D
    points (Angstroms) to 2D detector positions (Angstroms); converting
    to/from pixel coordinates happens in `torch_reconstruct_tomogram`.

    Each tilt is a rigid body (a rotation and a shift, plus a scale), and one
    per-series transform places the reconstruction relative to the specimen.

    Coordinate spaces (all zyx, Angstroms):

    - tomogram space: the reconstruction frame. Points passed to
      `project_points`, particle positions and reconstructed volumes live
      here. It is a choice (by a loader, the user, or a fit that levels the
      reconstruction to the specimen), set by `stage2tomo`.
    - stage space: the frame of the specimen on the stage. It equals
      microscope space at `tilt_angle = x_tilt = 0`, its y axis is the tilt
      axis and its origin a point on the tilt axis. The deformation model
      `local_shifts` lives here, so it stays valid when `stage2tomo` changes.
    - microscope space: fixed per tilt; y is the tilt axis and z the optical
      axis. The z coordinate of a point is its height.
    - detector space: 2D (y, x), aligned to the detector's row/col pixel axes,
      relative to the image centre.

    Transforms (zyxw, homogeneous 4x4)::

        tomo2stage       = inverse of stage2tomo              (per series)
        stage2scope_i    = Ry(tilt_angles_i) Rx(x_tilts_i)     (per tilt)
        scope2detector_i = T(sample_translations_i) S(scales_i) Rz(tilt_axis_angle_i)
        projection_matrices = scope2detector @ stage2scope     (stage -> detector)

    `project_points` applies `tomo2stage`, then `local_shifts` (stage space),
    then `projection_matrices`, then `local_shifts_2d` (detector space).

    Gauge freedoms, and which side of each the fitting code changes. Different
    parameter values can give exactly the same projections; each freedom is
    fixed by convention, so that a fit changes only its own side:

    - Common rotation: `R_i -> R_i @ G` with `tomo2stage -> G^-1 @ tomo2stage`
      changes nothing. The per-tilt angles (`tilt_angles`, `x_tilts`,
      `tilt_axis_angle`) hold what changes between exposures; the constant
      part goes in `stage2tomo`. Loaders move constant parts there (Warp's
      level angles, the mean IMOD x-tilt). Alignment fits
      (torch-tsa-fit-to-tracks, torch-tsa-projection-matching,
      torch-tsa-minimize-learned-misalignment, torch-refine-tilt-axis-angle,
      torch-tiltxcorr) change only the per-tilt parameters, never
      `stage2tomo`; `fit_tilt_series` pins this freedom by holding the angle
      of the tilt closest to 0. Fits of the reconstruction frame, such as a
      CTF fit of the specimen plane, change only `stage2tomo`, by composing a
      stage-space rotation onto it (`ts.tomo2stage = delta @ ts.tomo2stage`),
      and leave the per-tilt parameters, stage space and `local_shifts`
      alone.
    - Common translation: a translation in `stage2tomo` is the same, for
      detector positions, as a per-tilt change of `sample_translations` (and
      for heights, of defocus). Alignment fits shift `sample_translations`; a
      translation in `stage2tomo` is a choice of reconstruction centre.
      `image_shifts` gives the combined detector shift of each tilt.
    - Common scale: scaling every tilt's `scales` is the same as scaling the
      points. `fit_tilt_series` holds the scale of the tilt closest to 0.
    - Handedness: a z flip in `stage2tomo` gives the same detector positions
      as negating `tilt_angles` and `x_tilts`, with opposite heights; only
      the defocus of each point tells the two apart. Loaders keep the flip in
      `stage2tomo` (Warp's tomogram z points the other way).

    Parameters
    ----------
    tilt_angles : torch.Tensor
        `(n_tilts,)` stage tilt angles in degrees (rotation about the
        microscope y axis). Array-likes such as numpy arrays are accepted and
        converted to float32 tensors on `device`.
    tilt_axis_angle : torch.Tensor
        In-plane rotation of the tilt axis on the detector, in degrees
        (rotation about the optical/z axis). Either a scalar or `(n_tilts,)`,
        one value per tilt.
    sample_translations : torch.Tensor
        `(n_tilts, 2)` per-tilt 2D shifts in `(y, x)` order, in Angstroms,
        applied in detector space after rotation, scaling and projection. The
        name predates stage space: they are detector-plane shifts.
    x_tilts : torch.Tensor | float | None
        Per-tilt rotation of the specimen about the stage x axis, in degrees,
        applied before the stage tilt (IMOD's per-view x-tilt, same sign).
        Stored as `(n_tilts,)`; a scalar is broadcast. A constant x-tilt
        belongs in `stage2tomo` (see the gauge freedoms above). Default
        zeros.
    scales : torch.Tensor | float
        Scale of the projected y/x about the projection of the stage origin,
        e.g. dose-dependent specimen expansion. A scalar or `(n_tilts,)`.
        Default 1.0.
    stage2tomo : torch.Tensor | None
        `(4, 4)` homogeneous zyxw transform from stage space to tomogram
        space: a rotation, possibly with a reflection (a handedness flip),
        and a translation. Defaults to identity.
    local_shifts : Callable[[torch.Tensor], torch.Tensor] | None
        Optional stage-space deformation model. Called in `project_points`
        with stage-space points `(n_points, 3)` (zyx, Angstroms) and must
        return an additive correction of the same shape, in Angstroms.
    local_shifts_2d : Callable[[torch.Tensor], torch.Tensor] | None
        Optional per-tilt 2D correction. Called in `project_points` with the
        projected points `(n_points, n_tilts, 2)` (yx) in Angstroms, and must
        return an additive correction of the same shape. With
        `output_zyxw=True` it is applied to the y and x columns only.
    image_path : Path | str | None
        Path to the MRC stack holding the raw tilt images. Only used by
        `load_tilt_series_images`; no image data is read on construction.
    image_indices : torch.Tensor | np.ndarray | None
        `(n_tilts,)` 0-based indices into the stack at `image_path`, selecting
        and ordering the images that match `tilt_angles`. Stored as an int64
        tensor on the CPU. If None, all images in the stack are used in order.
    pixel_spacing : float | None
        Pixel size of the raw images at `image_path`, in Angstroms. Accessing
        the `pixel_spacing` property raises `ValueError` while it is unset.
    provenance : dict | None
        What the series was built with. The loaders fill it with
        `torch_cryo_image_models.provenance.loader_provenance`: the loader, the
        source file, the version of each installed teamtomo package and, when
        running from a git checkout, the commit. Kept by `copy()` and by
        pickling (`torch.save`). Default empty.
    ctf : torch_ctf.CTF | None
        CTF parameters, each a scalar or one value per tilt, `(n_tilts,)`, or
        None when unknown. `ctf.defocus_um` is the defocus of each tilt at
        microscope z = 0, the height of the stage origin (the tomogram centre,
        unless `stage2tomo` has a translation). Moved to `device`. Used by
        `calculate_defocus_at_points` and `calculate_ctf_at_points`; see
        docs/ctf_conventions.md. If None and the `exposures` have CTFs, `ctf`
        is built from them by `ctf_from_exposures` when it is read, so it
        follows changes to the geometry; setting `ctf` to None returns to that.
        The result is reused until a geometry tensor, the device or an
        exposure's CTF changes (in place or replaced); it is rebuilt on every
        read while `local_shifts` is set or gradients flow through it. A CTF
        built this way takes the specimen to lie at tomogram z = 0, so a z
        translation in `stage2tomo` changes it; see `ctf_from_exposures`.
    exposures : Sequence[torch_cryo_image_models.Exposure] | None
        The exposure of each tilt, in the order of `tilt_angles`, usually
        without frames. Shared, not copied, by `copy`; `to` replaces them with
        moved copies. Default None.
    device : torch.device | str
        Device on which the geometry tensors are stored. Default `"cpu"`.
    """

    def __init__(
        self,
        tilt_angles: torch.Tensor,
        tilt_axis_angle: torch.Tensor,
        sample_translations: torch.Tensor,
        x_tilts: torch.Tensor | float | None = None,
        scales: torch.Tensor | float = 1.0,
        stage2tomo: torch.Tensor | None = None,
        local_shifts: LocalShiftFn | None = None,
        local_shifts_2d: LocalShiftFn | None = None,
        image_path: Path | str | None = None,
        image_indices: torch.Tensor | np.ndarray | None = None,
        pixel_spacing: float | None = None,
        provenance: dict[str, Any] | None = None,
        ctf: CTF | None = None,
        exposures: Sequence[Exposure] | None = None,
        device: torch.device | str = "cpu",
    ):
        self.tilt_angles = _as_tensor(tilt_angles, device)
        self.tilt_axis_angle = _as_tensor(tilt_axis_angle, device)
        # Per-tilt detector-plane shifts, in Angstroms, (y, x).
        self.sample_translations = _as_tensor(sample_translations, device)
        # Per-tilt x-tilt in degrees, always (n_tilts,).
        self.x_tilts = torch.broadcast_to(
            _as_tensor(x_tilts if x_tilts is not None else 0.0, device),
            self.tilt_angles.shape,
        ).clone()
        # Per-tilt scale of the specimen's projection about the stage origin
        # (e.g. specimen expansion); z is not scaled. Defaults to 1.
        self.scales = _as_tensor(scales, device)
        # stage -> tomogram: the one per-series transform. Defaults to identity.
        self.stage2tomo = _as_tensor(
            stage2tomo if stage2tomo is not None else torch.eye(4), device
        )
        # Stage-space deformation model: called with stage-space points
        # (n_points, 3) in Angstroms, must return an Angstrom-space
        # correction of the same shape.
        self.local_shifts = local_shifts
        self.local_shifts_2d = local_shifts_2d
        self.image_path = Path(image_path) if image_path is not None else None
        self.image_indices = (
            torch.as_tensor(_writable(image_indices)).long()
            if image_indices is not None
            else None
        )
        self._pixel_spacing = pixel_spacing
        self.provenance: dict[str, Any] = copy.deepcopy(provenance or {})
        self.device = device
        self._exposure_ctf_cache: (
            tuple[list[torch.Tensor], list[int], torch.device | str, CTF] | None
        ) = None
        if exposures is not None and len(exposures) != len(self.tilt_angles):
            raise ValueError(
                f"{len(exposures)} exposures for {len(self.tilt_angles)} tilts"
            )
        self.exposures = list(exposures) if exposures is not None else None
        self.ctf = ctf  # the setter checks the shapes and moves it to the device
        if ctf is None and self.exposures:
            self._check_exposure_ctfs()

    @property
    def ctf(self) -> CTF | None:
        """CTF parameters, each a scalar or one value per tilt, or None.

        The CTF that was set, or else the one built from the exposures' CTFs,
        or None when neither exists.
        """
        if self._ctf is not None:
            return self._ctf
        if self.exposures and any(e.ctf is not None for e in self.exposures):
            return self._cached_ctf_from_exposures()
        return None

    @ctf.setter
    def ctf(self, value: CTF | None) -> None:
        if value is not None:
            _check_ctf(value, n_tilts=len(self.tilt_angles))
            value = value.to(self.device)
        self._ctf = value

    def _cached_ctf_from_exposures(self) -> CTF:
        """`ctf_from_exposures`, reused while none of its inputs has changed."""
        exposure_ctfs = [e.ctf for e in self.exposures or [] if e.ctf is not None]
        inputs = [
            self.tilt_angles,
            self.tilt_axis_angle,
            self.sample_translations,
            self.x_tilts,
            self.scales,
            self.stage2tomo,
        ] + [t for ctf in exposure_ctfs for t in _ctf_tensors(ctf)]
        # a local_shifts model can change without any tensor here changing, and
        # a cached graph could not be backpropagated twice
        tracks_gradients = torch.is_grad_enabled() and any(
            t.requires_grad for t in inputs
        )
        if self.local_shifts is not None or tracks_gradients:
            return self.ctf_from_exposures()
        # the cache holds the tensors themselves, so `is` cannot match a new
        # tensor that reuses a freed one's id; the returned CTF's own tensors
        # are watched too, since a caller may change them in place
        cache = self._exposure_ctf_cache
        if cache is not None and cache[2] == self.device:
            watched, versions, _, ctf = cache
            current = inputs + _ctf_tensors(ctf)
            if (
                len(watched) == len(current)
                and all(a is b for a, b in zip(watched, current, strict=True))
                and versions == [t._version for t in current]
            ):
                return ctf
        ctf = self.ctf_from_exposures()
        watched = inputs + _ctf_tensors(ctf)
        self._exposure_ctf_cache = (
            watched,
            [t._version for t in watched],
            self.device,
            ctf,
        )
        return ctf

    def __repr__(self) -> str:
        """Number of tilts, tilt range, image metadata and provenance."""
        n_tilts = len(self.tilt_angles)
        if n_tilts:
            low, high = float(self.tilt_angles.min()), float(self.tilt_angles.max())
            angles = f"{low:.1f}..{high:.1f}"
        else:
            angles = "none"
        built = {
            key: self.provenance[key]
            for key in ("loader", "source")
            if self.provenance.get(key) is not None
        }
        version = self.provenance.get("packages", {}).get("torch-cryo-image-models")
        if version is not None:
            built["torch-cryo-image-models"] = version
        if "git_commit" in self.provenance:
            dirty = "+dirty" if self.provenance.get("git_dirty") else ""
            built["git_commit"] = f"{self.provenance['git_commit'][:12]}{dirty}"
        return (
            f"TiltSeries(n_tilts={n_tilts}, tilt_angles={angles}, "
            f"pixel_spacing={self._pixel_spacing}, image_path={self.image_path}, "
            f"provenance={built})"
        )

    @property
    def pixel_spacing(self) -> float:
        """Pixel size of the raw images at image_path, in Angstroms."""
        if self._pixel_spacing is None:
            raise ValueError(
                "pixel_spacing is not set -> construct the TiltSeries via a "
                "torch_cryo_image_models loader (e.g. from_aretomo_output, "
                "from_etomo_directory), or set it yourself."
            )
        return self._pixel_spacing

    @pixel_spacing.setter
    def pixel_spacing(self, value: float | None) -> None:
        self._pixel_spacing = value

    def copy(self) -> "TiltSeries":
        """A new TiltSeries with detached, cloned tensors.

        Geometry tensors, image_indices, provenance and the CTF's tensors are
        copied, so changing the copy in place leaves this series untouched. The
        local_shifts and local_shifts_2d models are shared, not copied.
        """
        return TiltSeries(
            tilt_angles=self.tilt_angles.detach().clone(),
            tilt_axis_angle=self.tilt_axis_angle.detach().clone(),
            sample_translations=self.sample_translations.detach().clone(),
            x_tilts=self.x_tilts.detach().clone(),
            scales=self.scales.detach().clone(),
            stage2tomo=self.stage2tomo.detach().clone(),
            local_shifts=self.local_shifts,
            local_shifts_2d=self.local_shifts_2d,
            image_path=self.image_path,
            image_indices=(
                self.image_indices.clone() if self.image_indices is not None else None
            ),
            pixel_spacing=self._pixel_spacing,
            provenance=self.provenance,
            exposures=self.exposures,
            device=self.device,
            ctf=(
                replace(
                    self._ctf,
                    **{
                        field.name: value.detach().clone()
                        for field in fields(self._ctf)
                        if (value := getattr(self._ctf, field.name)) is not None
                    },
                )
                if self._ctf is not None
                else None
            ),
        )

    @property
    def tomo2stage(self) -> torch.Tensor:
        """Inverse of stage2tomo: tomogram space -> stage space.

        Setting it stores its inverse in `stage2tomo`.
        """
        return torch.linalg.inv(self.stage2tomo)

    @tomo2stage.setter
    def tomo2stage(self, value: torch.Tensor) -> None:
        self.stage2tomo = torch.linalg.inv(_as_tensor(value, self.device))

    @property
    def stage2scope(self) -> torch.Tensor:
        """Rotation from stage space to microscope space, per tilt.

        `Ry(tilt_angles) @ Rx(x_tilts)`: the x-tilt is applied to stage points
        first, then the stage tilt.
        """
        rx = Rx(self.x_tilts, device=self.device)
        r0 = Ry(self.tilt_angles, device=self.device)
        return r0 @ rx

    @property
    def scope2stage(self) -> torch.Tensor:
        """Inverse of stage2scope: microscope space -> stage space, per tilt."""
        return torch.linalg.inv(self.stage2scope)

    @property
    def scope2detector(self) -> torch.Tensor:
        """Transform from microscope space to detector space, per tilt.

        Aligns the microscope's fixed y/x axes to the detector's row/col
        pixel axes (in-plane rotation by tilt_axis_angle about the
        optical/Z axis), scales y/x by the per-view `scales` (about the
        projection of the stage origin, z untouched), then adds the per-view
        2D shift, in Angstroms.

        Kept as a (n_tilts, 4, 4) matrix, matching `stage2scope`, even
        though only the y/x output rows are physically meaningful once
        applied to a scope-space point (z is an identity passthrough here).
        Callers wanting genuine 2D coordinates take rows `[..., [1, 2], :]`,
        as `project_points` does.
        """
        shifts_3d = F.pad(self.sample_translations, (1, 0), value=0)
        r1 = Rz(self.tilt_axis_angle, device=self.device)
        scales = torch.broadcast_to(self.scales, self.tilt_angles.shape)
        ones = torch.ones_like(scales)
        s1 = S(torch.stack([ones, scales, scales], dim=-1), device=self.device)
        t2 = T(shifts_3d, device=self.device)
        return t2 @ s1 @ r1

    @property
    def detector2scope(self) -> torch.Tensor:
        """Inverse of scope2detector: detector space -> microscope space, per tilt.

        Caveat: this inverts the full affine map on a homogeneous zyxw point
        where z has NOT been dropped. Projecting scope space -> detector
        space discards the z (depth/optical-axis) coordinate, and that
        information is genuinely unrecoverable from a real 2D detector
        position alone. This property exists for API symmetry; it is not a
        way to reconstruct 3D scope-space points from actual 2D detector
        coordinates without an assumed/known z (e.g. a defocus plane).
        """
        return torch.linalg.inv(self.scope2detector)

    @property
    def projection_matrices(self) -> torch.Tensor:
        """Matrices that project points from stage space to detector space.

        projection_matrices = scope2detector @ stage2scope
        (T(shift) @ S(scale) @ Rz(tilt_axis_angle) @ Ry(tilt_angle) @ Rx(x_tilt))

        Does not include the tomo2stage step: project_points applies that
        separately, first.
        """
        return self.scope2detector @ self.stage2scope

    @property
    def image_shifts(self) -> torch.Tensor:
        """Detector position of the tomogram origin in each tilt, `(n_tilts, 2)`.

        In `(y, x)`, Angstroms, relative to the image centre, ignoring
        `local_shifts` and `local_shifts_2d`. It is `sample_translations` plus
        `t`, the translation of `tomo2stage` (the stage-space position of the
        tomogram origin), taken through each tilt's rotation and scale:
        `sample_translations_i + [S_i Rz_i Ry_i Rx_i t]_yx`. Equal to
        `sample_translations` when `stage2tomo` has no translation.
        """
        return (self.projection_matrices @ self.tomo2stage)[:, 1:3, 3]

    def to(self, device: torch.device | str) -> None:
        """Move the tilt series to `device`, in place.

        Moves `tilt_angles`, `tilt_axis_angle`, `sample_translations`,
        `x_tilts`, `scales`, `stage2tomo`, `ctf`, `local_shifts`,
        `local_shifts_2d` and the `exposures` (with their frames, if loaded),
        and updates `self.device`. `image_indices` stays on the CPU.

        `local_shifts` and `local_shifts_2d` are replaced by the result of their
        `to(device)`; a callable without a `to` method, such as a plain function,
        is kept as it is. A `MovementGrid` returns a moved copy, so a series
        sharing it (see `copy`) is unaffected, but a `torch.nn.Module` moves in
        place, for every series that shares it.

        Parameters
        ----------
        device : torch.device | str
            Target device.
        """
        self.device = device
        self.tilt_angles = self.tilt_angles.to(device)
        self.tilt_axis_angle = self.tilt_axis_angle.to(device)
        self.sample_translations = self.sample_translations.to(device)
        self.x_tilts = self.x_tilts.to(device)
        self.scales = self.scales.to(device)
        self.stage2tomo = self.stage2tomo.to(device)
        if self._ctf is not None:
            self._ctf = self._ctf.to(device)
        self.local_shifts = shifts_to_device(self.local_shifts, device)
        self.local_shifts_2d = shifts_to_device(self.local_shifts_2d, device)
        if self.exposures is not None:
            self.exposures = [exposure.to(device) for exposure in self.exposures]

    def tomo2stage_points(self, points_zyx: torch.Tensor) -> torch.Tensor:
        """Map tomogram-space points to (deformed) stage space, in Angstroms.

        Applies `tomo2stage`, then `local_shifts` if set: the first step of
        `project_points`.

        Parameters
        ----------
        points_zyx : torch.Tensor
            `(n_points, 3)` positions in tomogram space, in Angstroms relative to
            the tomogram centre.

        Returns
        -------
        torch.Tensor
            `(n_points, 3)` zyx positions in stage space, in Angstroms.
        """
        points_zyx = _as_tensor(points_zyx, self.device)

        # tomogram space -> stage space (identity by default: no-op)
        points_zyxw = homogenise_coordinates(points_zyx)  # (n_points, 4)
        points_zyxw = points_zyxw @ self.tomo2stage.T  # unbatched (4, 4), not per-tilt
        points_zyx = points_zyxw[..., :3]

        if self.local_shifts is not None:
            points_zyx = points_zyx + self.local_shifts(points_zyx)
        return points_zyx

    def scope_z(self, points_zyx: torch.Tensor) -> torch.Tensor:
        """Height of tomogram-space points along the microscope z axis, per tilt.

        The z coordinate of each point in microscope space, after `tomo2stage`,
        `local_shifts` and `stage2scope`. z = 0 is the height of the stage
        origin (the tomogram centre, unless `stage2tomo` has a translation); +z
        points towards the electron source, so the defocus of a point is
        `defocus - 1e-4 * z` micrometres (see `torch_cryo_image_models.ctf`).

        Parameters
        ----------
        points_zyx : torch.Tensor
            `(n_points, 3)` positions in tomogram space, in Angstroms relative to
            the tomogram centre.

        Returns
        -------
        torch.Tensor
            `(n_points, n_tilts)` heights in Angstroms.
        """
        points_zyx = self.tomo2stage_points(points_zyx)
        rotation_z = self.stage2scope[:, 0, :3]  # (n_tilts, 3): z row of each tilt
        return points_zyx @ rotation_z.T  # (n_points, n_tilts)

    def image_centre_points(self) -> torch.Tensor:
        """The point of the tomogram's central plane at each tilt's image centre.

        The point at tomogram z = 0 that projects to the centre of the detector
        in each tilt, ignoring `local_shifts` and `local_shifts_2d`. Its height
        relates the defocus fitted at an image centre to the defocus at
        microscope z = 0.

        Returns
        -------
        torch.Tensor
            `(n_tilts, 3)` zyx positions in tomogram space, in Angstroms
            relative to the tomogram centre.
        """
        tomo2detector = self.projection_matrices @ self.tomo2stage
        # detector yx = A @ (y, x) + b for a point (0, y, x) of the plane z = 0
        a = tomo2detector[:, 1:3, 1:3]
        b = tomo2detector[:, 1:3, 3]
        yx = torch.linalg.solve(a, -b)
        return F.pad(yx, (1, 0), value=0.0)

    def _check_exposure_ctfs(self) -> None:
        """Raise unless no exposure or every exposure has a combinable CTF."""
        if any(e.ctf is not None for e in self.exposures or []):
            self._cached_ctf_from_exposures()

    def ctf_from_exposures(self) -> CTF:
        """The per-tilt CTF built from the CTF of each exposure.

        Each exposure's CTF is fitted at its image centre, at the height of
        `image_centre_points` in that tilt, so its defocus is moved to
        microscope z = 0: `defocus_um + 1e-4 * z`, the inverse of the defocus of
        a point in `calculate_defocus_at_points`. The other fields are stacked
        as they are.

        The specimen is taken to lie at tomogram z = 0. To move the
        reconstruction centre off the specimen in z, fix the CTF first with
        `ts.ctf = ts.ctf_from_exposures()`.

        Returns
        -------
        torch_ctf.CTF
            Every field `(n_tilts,)` (or None where every exposure's is None),
            on `self.device`.
        """
        if not self.exposures or any(e.ctf is None for e in self.exposures):
            raise ValueError(
                "every exposure needs a CTF to build the tilt series' CTF; some "
                "or all of the exposures have none"
            )
        ctfs = [e.ctf for e in self.exposures if e.ctf is not None]
        stacked: dict[str, torch.Tensor | None] = {}
        for field in fields(CTF):
            values = [getattr(ctf, field.name) for ctf in ctfs]
            if all(value is None for value in values):
                stacked[field.name] = None
            elif any(value is None for value in values):
                raise ValueError(f"ctf.{field.name} is set on only some exposures")
            else:
                # stack where the exposures keep their CTFs, then move once: one
                # copy per field rather than one per exposure and field
                first = values[0].device
                stacked[field.name] = torch.stack(
                    [value.to(first) for value in values]
                ).to(self.device)
        heights = self.scope_z(self.image_centre_points()).diagonal()
        stacked["defocus_um"] = stacked["defocus_um"] + 1e-4 * heights
        return CTF(**stacked)

    def project_points(
        self,
        points_zyx: torch.Tensor,
        output_zyxw: bool = False,
    ) -> torch.Tensor:
        """Project 3D points to 2D detector coordinates, both in Angstroms.

        - points are 3D zyx coordinates, in Angstroms, positions relative to
          the center of tomogram space (see `stage2tomo`)
        - projected 2D points are in Angstroms, relative to the center of
          the detector
        - if `self.local_shifts` is set, it is called with the stage-space
          points (n_points, 3), in Angstroms, after tomo2stage:
          tilt-independent, applied once, before projection (e.g. for local
          specimen deformation/warping)
        - if `self.local_shifts_2d` is set, it is called with the projected
          yx points (n_points, n_tilts, 2), in Angstroms, after
          projection: per-tilt, applied once per tilt (e.g. for per-tilt
          image alignment refinement)
        - output_zyxw, if True, skips dropping the z row: returns
          (n_points, n_tilts, 4) zyxw instead of (n_points,
          n_tilts, 2) yx. z here is scope-space depth (Rz leaves it
          untouched), so this is enough to invert exactly back to stage
          space via `scope2stage @ detector2scope`.

        Parameters
        ----------
        points_zyx : torch.Tensor
            `(n_points, 3)` zyx coordinates in tomogram space, in Angstroms,
            relative to the tomogram centre. Converted to float32 on
            `self.device`.
        output_zyxw : bool
            If False (default), return only the detector yx coordinates. If
            True, return homogeneous zyxw coordinates including scope-space
            depth.

        Returns
        -------
        projected : torch.Tensor
            `(n_points, n_tilts, 2)` yx detector coordinates in Angstroms,
            relative to the detector centre, or `(n_points, n_tilts, 4)` zyxw
            if `output_zyxw` is True.
        """
        points_zyx = self.tomo2stage_points(points_zyx)

        # Apply projection matrices
        M = self.projection_matrices
        if not output_zyxw:
            M = M[..., [1, 2], :]
        points_zyxw = homogenise_coordinates(points_zyx)
        projected = M @ einops.rearrange(
            points_zyxw, "nparticles zyxw -> nparticles 1 zyxw 1"
        )
        projected = einops.rearrange(
            projected, "nparticles ntilts c 1 -> nparticles ntilts c"
        )
        if self.local_shifts_2d is not None:
            yx = projected[..., 1:3] if output_zyxw else projected
            shifts = self.local_shifts_2d(yx)
            if output_zyxw:
                shifts = F.pad(shifts, (1, 1), value=0.0)  # z and w stay put
            projected = projected + shifts
        return projected  # (points, tilts, yx) or (points, tilts, zyxw)
