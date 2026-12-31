"""Load TiltSeries instances and their raw tilt images.

Alignment metadata is loaded from external alignment formats (current
support: etomo, via etomofiles; aretomo, via alnfile; and Warp/M tilt-series
XML, via warpxmlfile); raw tilt image pixel data is loaded from the MRC stack a
TiltSeries points to, via mrcfile.
"""

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch_affine_utils.transforms_3d import Rx, Ry
from torch_ctf import CTF
from torch_cubic_spline_grids import CubicBSplineGrid2d, CubicBSplineGrid3d

from torch_cryo_image_models.provenance import loader_provenance
from torch_cryo_image_models.tilt_series import LocalShiftFn, TiltSeries, _writable

if TYPE_CHECKING:
    from alnfile.data_model import AlnData


def from_aretomo_output(
    aln_path: Path | str,
    pixel_spacing: float,
    image_path: Path | str | None = None,
    device: torch.device | str = "cpu",
) -> TiltSeries:
    """Initialize TiltSeries from an AreTomo .aln file.

    Tilt angles (`tilt` column) and per-tilt tilt axis angles (`rot` column)
    are taken as-is, in degrees. The `tx`, `ty` shifts (pixels) are reordered
    to yx and multiplied by `pixel_spacing` to give `sample_translations` in
    Angstroms. Only the images listed in the .aln file are kept, not the ones
    AreTomo rejected as dark. `image_indices` is their 0-based index in the raw
    stack, whichever way the AreTomo version that wrote the file numbered them in
    its `SEC` column.

    Parameters
    ----------
    aln_path : Path | str
        Path to the AreTomo `.aln` alignment file.
    pixel_spacing : float
        Pixel size of the raw tilt images, in Angstroms. Used to convert the
        alignment shifts from pixels to Angstroms and stored on the result.
    image_path : Path | str | None
        Path to the raw tilt stack. Defaults to `aln_path` with its suffix
        replaced by `.mrc`. The file is not opened here.
    device : torch.device | str
        Device on which the geometry tensors are stored. Default `"cpu"`.

    Returns
    -------
    tilt_series : TiltSeries
        Tilt series with identity `stage2tomo` and `x_tilts` of 0. Its
        `provenance` records the loader, the .aln file and the package
        versions.
    """
    import alnfile
    from alnfile.data_model import AlnData

    aln_path = Path(aln_path)
    df = alnfile.read(aln_path)

    if image_path is None:
        image_path = aln_path.with_suffix(".mrc")

    # Extract XY shifts and convert to YX convention
    corrected_shifts_xy = df[["tx", "ty"]].to_numpy()
    corrected_shifts_yx = corrected_shifts_xy[:, ::-1].copy()

    # Convert shifts from pixels to Angstroms
    corrected_shifts_yx_ang = corrected_shifts_yx * pixel_spacing

    return TiltSeries(
        tilt_angles=df["tilt"].to_numpy(),
        tilt_axis_angle=df["rot"].to_numpy(),
        sample_translations=corrected_shifts_yx_ang,
        image_path=image_path,
        image_indices=_raw_image_indices(AlnData.from_file(aln_path)),
        pixel_spacing=pixel_spacing,
        provenance=loader_provenance("from_aretomo_output", aln_path),
        device=device,
    )


def _raw_image_indices(aln: "AlnData") -> np.ndarray:
    """0-based index in the raw tilt stack of each image kept in an .aln file.

    What `SEC` counts depends on the AreTomo version: images of the raw stack, from
    0 (AreTomo2) or from 1 (AreTomo3 2.0.7 and later), or only the kept images
    (AreTomo3 1.0.10 to 2.0.6). The dark images are always listed by their number
    in the raw stack, counted from the same number as `SEC`.
    """
    sec = np.array([tilt.sec for tilt in aln.GlobalAlignments])
    dark_sec = np.array([dark.val2 for dark in aln.DarkFrames], dtype=int)
    first = 0 if 0 in sec or 0 in dark_sec else 1

    # A raw image is either kept or dark, so an overlap means SEC counts the kept
    # images. The versions that do this write the raw stack in tilt order, which is
    # the order of the dark images' `section_idx`.
    if np.isin(sec, dark_sec).any():
        dark_indices = [dark.section_idx for dark in aln.DarkFrames]
        kept_indices = np.setdiff1d(np.arange(aln.RawSize[2]), dark_indices)
        return kept_indices[sec - first]
    return sec - first


def from_etomo_directory(
    etomo_dir: Path | str,
    pixel_spacing: float,
    device: torch.device | str = "cpu",
) -> TiltSeries:
    """Initialize TiltSeries from an ETOMO directory.

    Reads the IMOD alignment files with `etomofiles` and drops excluded views.
    The IMOD `.xf` transforms (which map images back to the aligned frame) are
    inverted to this package's forward model. They give both the per-view
    `tilt_axis_angle` and the shifts, which are converted from pixels to
    Angstroms; the nominal tilt axis in the `.edf` is not used.

    X-axis tilt: IMOD's `tilt` subtracts the global `XAXISTILT` (tilt.com)
    from the per-view x-tilts (`.xtilt`, XTILTFILE), so each view's x-tilt is
    `xtilt_i - XAXISTILT`, with the same sign as this package's `Rx`. (Checked
    by reconstructing projections rendered by `project_points` with IMOD
    5.1's `tilt`: points come back sharp and in place with these signs.)
    Their mean is a rotation of the whole reconstruction, so it goes in
    `stage2tomo` (`tomo2stage = Rx(mean)`) and `x_tilts` keeps the per-view
    remainder; the projections are the same either way. tilt.com's `OFFSET`
    and `SHIFT` are not read. The raw stack path is resolved relative to
    `etomo_dir` unless absolute.

    Parameters
    ----------
    etomo_dir : Path | str
        Path to the ETOMO project directory.
    pixel_spacing : float
        Pixel size of the raw tilt images, in Angstroms. Used to convert the
        alignment shifts from pixels to Angstroms and stored on the result.
    device : torch.device | str
        Device on which the geometry tensors are stored. Default `"cpu"`.

    Returns
    -------
    tilt_series : TiltSeries
        Tilt series for the non-excluded views. Its `provenance` records the
        loader, `etomo_dir` and the package versions.

    Raises
    ------
    ValueError
        If a non-excluded view has no `.xf` transform, because the file is missing
        or has too few lines.
    """
    import etomofiles

    etomo_dir = Path(etomo_dir)
    df = etomofiles.read(etomo_dir)
    df = df.loc[~df["excluded"]].reset_index(drop=True)
    # Get IMOD xf components from dataframe
    # df_to_xf(df, yx=True) returns (n_tilts, 2, 3) array
    # Each matrix is [[A22, A21, DY], [A12, A11, DX]] (ready for torch-tomogram yz)
    xf = etomofiles.df_to_xf(df, yx=True)
    views_without_xf = df["idx_tilt"][np.isnan(xf).any(axis=(1, 2))] + 1
    if len(views_without_xf) > 0:
        raise ValueError(
            f"{etomo_dir} has no .xf transform for view(s) "
            f"{', '.join(map(str, views_without_xf))} -> finish the alignment in "
            "etomo, or exclude these views."
        )
    m, shifts = xf[:, :, :2], xf[:, :, 2]
    # Convert IMOD's backward projection model to this package's forward model
    # (scope2detector, see TiltSeries docstring).
    # IMOD: image -> scope (i.e. detector -> scope, the inverse direction).
    #   > the 2d matrix from the .xf file represents a 2d transform to align
    #   > the images so that they represent projections of a solid body
    #   > tilted around the Y axis
    # this package: scope -> image (scope2detector's forward direction)
    #   > the shifts are applied after rotation and projection and shift the
    #   > projected scope-space point to the image position
    #
    #  Rotation matrix are orthogonal, so inversion = transposition :
    #  np.einsum('nij,nj->ni', np.linalg.inv(m), shifts)
    #    = np.einsum('nji,nj->ni', m, shifts)
    #
    #  Negate shifts for forward projection model
    corrected_shifts = -np.einsum("nji,nj->ni", m, shifts)
    corrected_shifts = np.ascontiguousarray(corrected_shifts)

    # The .xf rotation takes the tilt axis to y: A11 = cos(angle), A12 = sin(angle)
    tilt_axis_angle = np.rad2deg(np.arctan2(m[:, 1, 0], m[:, 1, 1]))

    # Convert shifts from pixels to Angstroms
    corrected_shifts_ang = corrected_shifts * pixel_spacing

    # X-axis tilt of each view: xtilt_i - XAXISTILT (IMOD tilt's rule, same
    # sign as our Rx). The mean goes in the per-series transform.
    xaxistilt = df["xaxistilt"].iloc[0] or 0.0
    x_tilts = np.nan_to_num(df["xtilt"].to_numpy(), nan=0.0) - xaxistilt
    mean_x_tilt = float(x_tilts.mean())
    tomo2stage = Rx(torch.tensor(mean_x_tilt))

    # Resolve the raw tilt stack path and the tilt selection/order.
    tilt_stack_name = df["image_path"][0].split("[")[0]
    tilt_stack_path = Path(tilt_stack_name)
    if not tilt_stack_path.is_absolute():
        tilt_stack_path = etomo_dir / tilt_stack_path

    return TiltSeries(
        tilt_angles=df["tlt"].to_numpy(),
        tilt_axis_angle=tilt_axis_angle,
        sample_translations=corrected_shifts_ang,
        x_tilts=x_tilts - mean_x_tilt,
        stage2tomo=torch.linalg.inv(tomo2stage),
        image_path=tilt_stack_path,
        image_indices=df["idx_tilt"].to_numpy(),
        pixel_spacing=pixel_spacing,
        provenance=loader_provenance("from_etomo_directory", etomo_dir),
        device=device,
    )


def from_warp_xml(
    xml_path: Path | str,
    pixel_spacing: float | None = None,
    image_path: Path | str | None = None,
    apply_local_shifts: bool = True,
    local_shifts_2d: LocalShiftFn | None = None,
    device: torch.device | str = "cpu",
) -> TiltSeries:
    """Initialize TiltSeries from a Warp / M tilt-series XML file.

    Reads the global alignment: `Angles`, `AxisAngle`, `AxisOffsetX/Y`
    (Angstroms), `UseTilt` and the root attributes `LevelAngleX/Y` (Warp's
    levelling of the reconstruction, 0 when absent). Warp projects with
    `Ry(Angles + LevelAngleY) Rx(-LevelAngleX)`; the level angles are common
    to all tilts, so they go in the per-series transform, and `tilt_angles`
    are Warp's `Angles`. The alignment is
    in Angstroms and is used as is; `pixel_spacing` only describes the images
    at `image_path`. It defaults to the CTF `PixelSize` of the XML (the
    raw-frame pixel) - pass it explicitly when `image_path` is a binned tilt
    stack. Warp's tomogram z axis points the opposite way to this package's
    stage z axis, so `tomo2stage = Ry(LevelAngleY) Rx(-LevelAngleX) F` with
    `F` a z flip: points given in Warp tomogram coordinates (Angstroms,
    relative to the tomogram centre) project to Warp image coordinates
    (Angstroms, relative to the image centre). `provenance` records the
    loader, the XML file and the package versions.

    Warp's per-tilt local deformation grids (`GridMovementX/Y`, cubic
    B-splines through the node values) are applied by default: each tilt
    becomes a `CubicBSplineGrid2d` passing through its nodes, evaluated at the
    projected position and subtracted, as Warp does. The position is
    normalised by `ImageDimensionsAngstrom`, or, when the XML has none, by the
    image size in pixels from the header of `image_path` times
    `pixel_spacing`. Points whose projected position (before the shift) lies
    inside the image match Warp. Outside it the position is clamped to the
    image edge, whereas Warp extrapolates the spline's edge cell, and the
    difference grows with the distance from the edge: on a 31-tilt series
    with 4x4 grids, up to 14 Angstroms within 100 Angstroms of the edge and
    about 70 Angstroms at 800 Angstroms. Set `apply_local_shifts=False`
    to keep the global model only, or pass `local_shifts_2d` to supply your
    own callable instead. The 4-D `GridVolumeWarp` of M has no equivalent in
    `TiltSeries` and is ignored.

    The `TiltSeries`' `ctf` (a `torch_ctf.CTF` with per-tilt fields, see
    `torch_cryo_image_models.ctf`) is loaded when the XML has a `CTF` node with a
    `Defocus`, or a `GridCTF`: voltage, Cs and amplitude contrast from the
    node, and per-tilt defocus, astigmatism, its angle and the phase shift
    from `GridCTF`, `GridCTFDefocusDelta`, `GridCTFDefocusAngle` and
    `GridCTFPhase`, evaluated per tilt as Warp does (at the image centre), or
    from the `CTF` node when a grid is missing.
    Defocus stays in micrometres; Warp's full `DefocusDelta` becomes half of
    it and the phase shift goes from units of pi to degrees. Warp's B-factors,
    dose weights, odd Zernikes / beam tilt and `MagnificationCorrection` are
    not loaded.

    `AreAnglesInverted="True"` (Warp: the defocus gradient runs the other way
    to the tilt geometry) is absorbed into the geometry, with a warning: the
    tilt angles and the level angles are negated and the z flip is dropped, so
    `tomo2stage = Ry(-LevelAngleY) Rx(LevelAngleX)`.
    Points in Warp tomogram coordinates project to the same image positions,
    and their height `scope_z` changes sign, so the defocus of a point is
    Warp's. `tilt_angles` are then the negatives of Warp's `Angles`.
    """
    import warpxmlfile

    xml_path = Path(xml_path)
    xml = warpxmlfile.read(xml_path)

    level_x = float(xml.attributes.get("LevelAngleX", 0.0))
    level_y = float(xml.attributes.get("LevelAngleY", 0.0))
    tilt_angles = np.asarray(xml.angles)
    tilt_axis_angle = np.asarray(xml.axis_angle)
    offset_x = np.asarray(xml.axis_offset_x)
    offset_y = np.asarray(xml.axis_offset_y)
    use_tilt = np.asarray(xml.use_tilt)
    if pixel_spacing is None:
        if xml.ctf is None or "PixelSize" not in xml.ctf:
            raise ValueError(f"{xml_path} has no CTF PixelSize; pass pixel_spacing")
        pixel_spacing = float(xml.ctf["PixelSize"])

    # Offsets are added after the in-plane rotation, in Angstroms, as (y, x).
    sample_translations = np.stack([offset_y, offset_x], axis=-1)

    # Drop tilts Warp excluded, as the etomo loader does for excluded views.
    # Valid tilt indices into the raw (unfiltered) tilt stack, 0-indexed.
    idx_valid = np.flatnonzero(use_tilt)

    if local_shifts_2d is None and apply_local_shifts:
        grid_x, grid_y = xml.grids.get("GridMovementX"), xml.grids.get("GridMovementY")
        if grid_x is not None and grid_y is not None:
            if np.any(grid_x.values) or np.any(grid_y.values):
                local_shifts_2d = _warp_local_shifts_2d(
                    grid_x.values,
                    grid_y.values,
                    idx_valid,
                    _warp_image_dimensions_angstrom(
                        xml, xml_path, image_path, pixel_spacing
                    ),
                    device,
                )

    has_ctf = xml.ctf is not None and (
        "Defocus" in xml.ctf or xml.grids.get("GridCTF") is not None
    )
    ctf = _warp_ctf(xml, idx_valid) if has_ctf else None

    # Warp tomogram -> stage: z flip, then Warp's levelling (zyxw).
    z_flip = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0]))
    if str(xml.attributes.get("AreAnglesInverted", "False")) == "True":
        # Warp keeps the projection of R(tilt, levels) and takes the height
        # from R(-tilt, -levels) on a z-flipped point, which is minus the
        # height. A z flip F commutes with the in-plane Rz(axis) and negates
        # rotations about x and y, so R(-tilt, -levels) = F R(tilt, levels) F:
        # negating the angles and dropping the tomogram z flip gives the same
        # image positions and the negated height, a geometry of the right
        # hand with no flag needed.
        warnings.warn(
            f'{xml_path} has AreAnglesInverted="True": absorbing it into the '
            "geometry. tilt_angles and the level angles in stage2tomo are "
            "negated relative to Warp's Angles/LevelAngleX/LevelAngleY, and "
            "stage2tomo has no z flip. Points in Warp tomogram coordinates "
            "project to the same image positions as in Warp, and the defocus "
            "gradient matches Warp's inverted one.",
            UserWarning,
            stacklevel=2,
        )
        tilt_angles = -tilt_angles
        level_x, level_y = -level_x, -level_y
        z_flip = torch.eye(4)
    tomo2stage = Ry(torch.tensor(level_y)) @ Rx(torch.tensor(-level_x)) @ z_flip
    return TiltSeries(
        tilt_angles=tilt_angles[idx_valid],
        tilt_axis_angle=tilt_axis_angle[idx_valid],
        sample_translations=sample_translations[idx_valid],
        stage2tomo=torch.linalg.inv(tomo2stage),
        local_shifts_2d=local_shifts_2d,
        image_path=image_path,
        image_indices=idx_valid,
        pixel_spacing=pixel_spacing,
        provenance=loader_provenance("from_warp_xml", xml_path),
        device=device,
        ctf=ctf,
    )


def _warp_per_tilt_grid(values: np.ndarray, n_tilts: int) -> np.ndarray:
    """Evaluate a Warp `(depth, h, w)` CTF grid at each tilt, at the image centre.

    Warp reads its per-tilt CTF grids at `(0.5, 0.5, t / (n_tilts - 1))`. A
    `depth == n_tilts` grid with one node per tilt is that node's value;
    anything else is evaluated as an interpolating cubic B-spline.
    """
    values = np.asarray(values, dtype=np.float64)
    depth, height, width = values.shape
    if (height, width) == (1, 1) and depth == n_tilts:
        return values[:, 0, 0]
    if values.size == 1:
        return np.full(n_tilts, values.item())
    nodes = torch.as_tensor(values, dtype=torch.float32)
    # torch-cubic-spline-grids needs >= 2 nodes per axis: repeat singleton axes
    nodes = nodes.expand(*(max(n, 2) for n in nodes.shape))
    grid = CubicBSplineGrid3d.from_interpolants_at_control_points(nodes[None])
    t = torch.linspace(0, 1, n_tilts) if n_tilts > 1 else torch.zeros(1)
    coords = torch.stack([t, torch.full_like(t, 0.5), torch.full_like(t, 0.5)], -1)
    with torch.no_grad():
        return grid(coords)[:, 0].double().numpy()


def _warp_ctf(xml, tilt_indices: np.ndarray) -> CTF:  # type: ignore[no-untyped-def]
    """Warp/M `CTF` node + `GridCTF*` grids -> a CTF with per-tilt fields."""
    params = xml.ctf
    n_tilts = len(xml.angles)

    def per_tilt(grid_name: str, param_name: str, default: float) -> torch.Tensor:
        grid = xml.grids.get(grid_name)
        if grid is not None:
            values = _warp_per_tilt_grid(grid.values, n_tilts)[tilt_indices]
        else:
            values = np.full(len(tilt_indices), float(params.get(param_name, default)))
        return torch.as_tensor(values, dtype=torch.float32)

    def scalar(param_name: str, default: float) -> torch.Tensor:
        return torch.tensor(float(params.get(param_name, default)))

    return CTF(
        defocus_um=per_tilt("GridCTF", "Defocus", 0.0),
        voltage_kev=scalar("Voltage", 300.0),
        spherical_aberration_mm=scalar("Cs", 2.7),
        amplitude_contrast_fraction=scalar("Amplitude", 0.07),
        # Warp: units of pi; here degrees
        phase_shift_degrees=per_tilt("GridCTFPhase", "PhaseShift", 0.0) * 180.0,
        # Warp: defocus_u - defocus_v; here (defocus_u - defocus_v) / 2
        astigmatism_um=per_tilt("GridCTFDefocusDelta", "DefocusDelta", 0.0) / 2,
        astigmatism_angle_degrees=per_tilt("GridCTFDefocusAngle", "DefocusAngle", 0.0),
    )


def _warp_image_dimensions_angstrom(
    xml,  # type: ignore[no-untyped-def]
    xml_path: Path,
    image_path: Path | str | None,
    pixel_spacing: float,
) -> tuple[float, float]:
    """(width, height) of the tilt images in Angstroms, for the deformation grids.

    `ImageDimensionsAngstrom` from the XML when present, otherwise the image
    size in pixels from the header of `image_path` times `pixel_spacing`.
    """
    if xml.image_dimensions_angstrom is not None:
        width, height = xml.image_dimensions_angstrom[:2]
        return float(width), float(height)
    if image_path is None:
        raise ValueError(
            f"{xml_path} has no ImageDimensionsAngstrom, needed to place its local "
            "deformation grids: pass image_path (the image size is read from its "
            "header and multiplied by pixel_spacing) or apply_local_shifts=False"
        )
    import mrcfile

    with mrcfile.open(image_path, header_only=True, permissive=True) as mrc:
        width_px, height_px = int(mrc.header.nx), int(mrc.header.ny)
    return width_px * pixel_spacing, height_px * pixel_spacing


def _warp_local_shifts_2d(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    tilt_indices: np.ndarray,
    image_dimensions_angstrom: tuple[float, float],
    device: torch.device | str,
) -> LocalShiftFn:
    """Warp `GridMovementX/Y` node values -> a `local_shifts_2d` callable.

    `grid_x`/`grid_y` are `(n_tilts_in_file, h, w)` node values in Angstroms,
    one lattice per tilt over the image (x along `w`, y along `h`); Warp
    evaluates them as interpolating cubic B-splines at the projected position
    and subtracts the result. `tilt_indices` selects and orders the tilts kept
    in the `TiltSeries`. A grid of ones (`1x1`) is a constant per tilt.
    """
    width, height = image_dimensions_angstrom
    grids = []
    for t in tilt_indices:
        nodes = torch.as_tensor(np.stack([grid_x[t], grid_y[t]]), dtype=torch.float32)
        if nodes.shape[-2:] == (1, 1):  # a constant: no spline needed
            nodes = nodes.expand(2, 2, 2)
        grid = CubicBSplineGrid2d.from_interpolants_at_control_points(nodes).to(device)
        grid.requires_grad_(False)  # loaded data; call .requires_grad_(True) to refine
        grids.append(grid)

    def local_shifts_2d(projected_yx: torch.Tensor) -> torch.Tensor:
        # projected_yx: (n_points, n_tilts, 2) in Angstroms relative to the image centre
        u = ((projected_yx[..., 1] + width / 2) / width).clamp(0, 1)  # x -> [0, 1]
        v = ((projected_yx[..., 0] + height / 2) / height).clamp(0, 1)  # y -> [0, 1]
        shifts = torch.empty_like(projected_yx)
        for t, grid in enumerate(grids):
            movement_xy = grid(torch.stack([v[:, t], u[:, t]], dim=-1))  # (n_points, 2)
            shifts[:, t, 0] = -movement_xy[:, 1]
            shifts[:, t, 1] = -movement_xy[:, 0]
        return shifts

    local_shifts_2d.grids = grids  # type: ignore[attr-defined]  # one CubicBSplineGrid2d per tilt
    return local_shifts_2d


def load_tilt_series_images(
    tilt_series: TiltSeries,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Load the raw tilt images matching a TiltSeries' geometry.

    Reads `tilt_series.image_path` and selects/orders rows via
    `tilt_series.image_indices` so the result lines up 1:1 with
    `tilt_series.tilt_angles` etc. Returns unnormalized float32 pixel data at
    `tilt_series.pixel_spacing`; see `torch_cryo_image_models.utils` for the
    central-crop normalization and background subtraction used elsewhere in
    teamtomo, and `torch_cryo_image_models.preprocessing` for a full preprocessing
    pipeline built on top of those.

    Parameters
    ----------
    tilt_series : TiltSeries
        Tilt series whose `image_path` (and optionally `image_indices`)
        locate the images.
    device : torch.device | str | None
        Device for the returned tensor. Defaults to `tilt_series.device`.

    Returns
    -------
    images : torch.Tensor
        `(n_tilts, h, w)` float32 tilt images, ordered to match the tilt
        series (or the full stack if `image_indices` is None).

    Raises
    ------
    ValueError
        If `tilt_series.image_path` is not set.
    """
    import mrcfile

    if tilt_series.image_path is None:
        raise ValueError(
            "tilt_series.image_path is not set -> construct the TiltSeries "
            "via a torch_cryo_image_models loader (e.g. from_aretomo_output, "
            "from_etomo_directory) that resolves it, or load images yourself."
        )

    images = mrcfile.read(tilt_series.image_path)
    if tilt_series.image_indices is not None:
        images = images[tilt_series.image_indices.numpy()]

    if device is None:
        device = tilt_series.device
    return torch.as_tensor(_writable(images), device=device).float()
