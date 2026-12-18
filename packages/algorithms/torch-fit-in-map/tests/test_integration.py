"""Download EMD-39549 + 8YRQ, perturb, recover to 0.5 Angstroms / 0.5°.

Convention note
---------------
``apply_alignment(vol, AlignmentResult(R, t))`` uses a pull transform:
    output[q] = vol[R @ (q - centre - t) + centre]

So ``fit_map_in_map(apply_alignment(ref, (R_p, t_p)), ref)`` returns
    R_pred  ≈  R_p^T        (inverse rotation)
    t_pred  ≈  -R_p @ t_p  (inverse translation)
"""

from __future__ import annotations

import gzip
import http.client
import io
import math
import os
import shutil
import urllib.request
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

import mmdf
import mrcfile  # type: ignore[import]
import numpy as np
import pytest
import torch

from torch_fit_in_map import (
    AlignmentResult,
    ExhaustiveSearchConfig,
    GradientRefinementConfig,
    apply_alignment,
    crop_or_pad_to_shape,
    fit_map_in_map,
    fit_structure_in_map,
)

if TYPE_CHECKING:
    import pandas as pd

# ── download targets ──────────────────────────────────────────────────────────
# EBI first, then the wwPDB mirror of the same file (EBI's server is sometimes down)
_EMD_URLS = (
    "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-39549/map/emd_39549.map.gz",
    "https://files.wwpdb.org/pub/emdb/structures/EMD-39549/map/emd_39549.map.gz",
)
_PDB_URLS = ("https://files.rcsb.org/download/8YRQ.pdb",)

# Cap box size for test speed (voxels per side)
_MAX_BOX = 64


# ── helpers ───────────────────────────────────────────────────────────────────


def _load_mrc(path: Path) -> tuple[torch.Tensor, float]:
    with mrcfile.open(str(path), mode="r") as mrc:
        data = torch.from_numpy(mrc.data.copy()).float()
        px = float(mrc.voxel_size.x) or 1.0
    return data, px


def _rotation_z_zyx(angle_deg: float) -> torch.Tensor:
    """Rotation around the Z axis expressed in ZYX matrix convention.

    In ZYX coordinates [z, y, x], a rotation by *angle_deg* around Z leaves
    the z-component unchanged and rotates y and x:

        [[1,   0,    0],
         [0,   cos,  sin],
         [0,  -sin,  cos]]
    """
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]],
        dtype=torch.float32,
    )


def _rotation_error_deg(R_a: torch.Tensor, R_b: torch.Tensor) -> float:
    """Geodesic angle in degrees between two rotation matrices."""
    cos_val = ((R_a.T @ R_b).trace() - 1.0) / 2.0
    return math.degrees(math.acos(cos_val.clamp(-1.0, 1.0).item()))


class _GaussianCaSimulator:
    """CA-atom Gaussian density simulator (not physically accurate; for tests only)."""

    sigma_A: float = 4.0  # Gaussian width in Angstroms

    def simulate(
        self,
        atoms: pd.DataFrame,
        pixel_size: float,
        box_size: int,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        ca = atoms[atoms["atom"] == "CA"]
        ca_zyx = ca[["z", "y", "x"]].to_numpy(dtype=np.float32)
        if len(ca_zyx) == 0:
            raise ValueError("No CA atoms in the provided DataFrame")

        centroid = ca_zyx.mean(0)
        box_centre_A = (box_size - 1) / 2.0 * pixel_size
        # Atom positions in voxel coordinates, centred in the box
        vox = torch.tensor(
            (ca_zyx - centroid + box_centre_A) / pixel_size, dtype=torch.float32
        )  # (N_CA, 3)

        sigma_vox = self.sigma_A / pixel_size
        grid = torch.arange(box_size, dtype=torch.float32)
        zz, yy, xx = torch.meshgrid(grid, grid, grid, indexing="ij")
        coords = torch.stack([zz, yy, xx], dim=-1).reshape(-1, 3)  # (B³, 3)

        # Accumulate Gaussians in chunks to keep memory bounded
        density = torch.zeros(coords.shape[0])
        chunk = 16
        for i in range(0, len(vox), chunk):
            batch = vox[i : i + chunk]  # (c, 3)
            diff = coords.unsqueeze(0) - batch.unsqueeze(1)  # (c, B³, 3)
            d2 = diff.pow(2).sum(-1)  # (c, B³)
            density += torch.exp(-d2 / (2 * sigma_vox**2)).sum(0)

        density = density.reshape(box_size, box_size, box_size)
        return density.to(device or torch.device("cpu"))


# ── fixtures ──────────────────────────────────────────────────────────────────


_DOWNLOAD_PASSES = 3  # tries of each URL


def _check_gzip(path: Path) -> None:
    """Raise ``OSError`` unless ``path`` decompresses to the end of its stream."""
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 24):
                pass
    except (EOFError, zlib.error) as e:  # BadGzipFile is an OSError already
        raise OSError(f"truncated or corrupt gzip: {e}") from e


def _fetch(url: str, partial: Path, gzipped: bool) -> None:
    """Copy ``url`` to ``partial``; raise ``OSError`` if it arrives incomplete."""
    # a timeout, so a server that hangs moves on to the next URL
    with urllib.request.urlopen(url, timeout=30) as response:
        expected = response.headers.get("Content-Length")
        with open(partial, "wb") as f:
            shutil.copyfileobj(response, f)
    # urllib returns a short body without an error when the server closes early
    size = partial.stat().st_size
    if expected is not None and size != int(expected):
        raise OSError(f"got {size} of {expected} bytes")
    if gzipped:
        _check_gzip(partial)


def _download(name: str, urls: tuple[str, ...], tmp_path_factory) -> Path:
    """Download ``name`` from the first of ``urls`` that works, or reuse it.

    Reused from ``$TEAMTOMO_TEST_DATA`` (CI caches it) unless it is a ``.gz``
    that doesn't decompress. The file is stored as ``name`` whichever URL it
    came from; each URL is tried up to ``_DOWNLOAD_PASSES`` times.
    """
    data_dir = os.environ.get("TEAMTOMO_TEST_DATA")
    directory = Path(data_dir) if data_dir else tmp_path_factory.mktemp("downloads")
    path = directory / name
    gzipped = name.endswith(".gz")
    if path.exists() and gzipped:
        try:
            _check_gzip(path)
        except OSError:  # e.g. cached from a cut download before this check
            path.unlink()
    if path.exists():
        return path
    directory.mkdir(parents=True, exist_ok=True)
    # via a temporary name, so an interrupted download is never reused
    partial = path.with_name(name + ".part")
    errors = []
    for _ in range(_DOWNLOAD_PASSES):
        for url in urls:
            try:
                _fetch(url, partial, gzipped)
            # URLError, refused, timed-out or cut connections, incomplete files
            except (OSError, http.client.HTTPException) as e:
                partial.unlink(missing_ok=True)
                errors.append(f"{url}: {e!r}")
                continue
            partial.replace(path)
            return path
    raise OSError(f"could not download {name}:\n" + "\n".join(errors))


@pytest.fixture(scope="module")
def emdb_map(tmp_path_factory):
    """Download EMD-39549 once per test module, and decompress it into /tmp."""
    gz_path = _download("emd_39549.map.gz", _EMD_URLS, tmp_path_factory)
    map_path = tmp_path_factory.mktemp("emdb") / "emd_39549.map"
    with gzip.open(gz_path, "rb") as f_in, open(map_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    return map_path


@pytest.fixture(scope="module")
def pdb_8yrq(tmp_path_factory):
    """Download 8YRQ once per test module."""
    return _download("8yrq.pdb", _PDB_URLS, tmp_path_factory)


# ── tests ─────────────────────────────────────────────────────────────────────


def _run_map_alignment_recovery(
    emdb_map: Path,
    angle_deg: float,
    shift_A: float,
    angular_step_degrees: float = 5.0,
    n_iterations: int = 200,
) -> None:
    """Shared logic for map-to-map alignment recovery tests.

    Perturbs EMD-39549 with ``angle_deg`` (Z-axis rotation) and ``shift_A``
    (Angstroms along Z), runs ``fit_map_in_map``, and asserts recovery
    within 0.5 deg/0.5 Angstroms.

    Under the pull convention ``apply_alignment(ref, (R_p, t_p))`` produces
    a mobile whose true inverse is R_p^T / -R_p@t_p.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref, pixel_size = _load_mrc(emdb_map)

    if max(ref.shape) > _MAX_BOX:
        target = tuple(min(s, _MAX_BOX) for s in ref.shape[-3:])
        ref = crop_or_pad_to_shape(ref, target)  # type: ignore[arg-type]

    ref = ref.to(device)

    R_perturb = _rotation_z_zyx(angle_deg).to(device)
    t_px = shift_A / pixel_size
    t_perturb = torch.tensor([t_px, 0.0, 0.0], dtype=torch.float32, device=device)

    mobile = apply_alignment(ref, AlignmentResult(R_perturb, t_perturb, score=1.0))

    result = fit_map_in_map(
        mobile,
        ref,
        exhaustive_config=ExhaustiveSearchConfig(
            angular_step_degrees=angular_step_degrees,
            pixel_size_angstroms=pixel_size,
        ),
        gradient_config=GradientRefinementConfig(
            n_iterations=n_iterations,
            pixel_size_angstroms=pixel_size,
        ),
        pixel_size_angstroms=pixel_size,
        verbose=False,
    )

    R_expected = R_perturb.T
    t_expected = -(R_perturb @ t_perturb)

    R_pred = result.rotation_matrix.cpu()
    t_pred = result.translation_pixels.cpu()

    angle_err = _rotation_error_deg(R_pred, R_expected.cpu())
    t_err_A = (t_pred - t_expected.cpu()).norm().item() * pixel_size

    assert angle_err < 0.5, f"Rotation error {angle_err:.3f}° > 0.5°"
    assert t_err_A < 0.5, f"Translation error {t_err_A:.3f} Angstroms > 0.5 Angstroms"


def test_map_alignment_translation_only(emdb_map):
    """CI-fast: pure translation (4 Angstroms), 90° angular step (~24 orientations)."""
    _run_map_alignment_recovery(
        emdb_map,
        angle_deg=0.0,
        shift_A=4.0,
        angular_step_degrees=90.0,
        n_iterations=50,
    )


def test_map_alignment_90deg_rotation(emdb_map):
    """CI-fast: 90° Z-rotation + 2 Angstroms shift, 90° angular step (rot on grid)."""
    _run_map_alignment_recovery(
        emdb_map,
        angle_deg=90.0,
        shift_A=2.0,
        angular_step_degrees=90.0,
        n_iterations=50,
    )


@pytest.mark.slow
def test_map_alignment_recovery(emdb_map):
    """Perturb EMD-39549 with known rigid transform and recover wi 0.5 Angstroms / 0.5°.

    Perturbation: 5° rotation around Z, 2 Angstroms translation along Z.
    """
    _run_map_alignment_recovery(emdb_map, angle_deg=5.0, shift_A=2.0)


@pytest.mark.slow
def test_map_alignment_large_rotation(emdb_map):
    """Large rotation (25°) with a moderate shift (4 Angstroms) within 0.5°/0.5 A."""
    _run_map_alignment_recovery(emdb_map, angle_deg=25.0, shift_A=4.0)


@pytest.mark.slow
def test_map_alignment_large_shift(emdb_map):
    """Small rotation (8°) with a large shift (12 Angstroms) within 0.5°/0.5 A."""
    _run_map_alignment_recovery(emdb_map, angle_deg=8.0, shift_A=12.0)


@pytest.mark.slow
def test_structure_in_map_recovery(pdb_8yrq):
    """Simulate 8YRQ and recover placement within 0.5 Angstroms / 0.5°.

    Uses ``fit_structure_in_map`` with a custom Gaussian CA-atom simulator. The
    structure is re-simulated internally (as the mobile) and fitted into a
    pre-perturbed reference density.  Because the *reference* is perturbed
    (not the mobile), the expected result is the forward transform
    (R_perturb, t_perturb), not its inverse.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sim = _GaussianCaSimulator()
    # Angstroms — coarse enough for speed, fine enough for 0.5 Angstroms tolerance
    pixel_size = 2.0
    box_size = _MAX_BOX

    atoms = mmdf.read(str(pdb_8yrq))

    # Base density (unperturbed)
    ref_density = sim.simulate(atoms, pixel_size, box_size, device=device)

    # ── perturbation ──────────────────────────────────────────────────────────
    R_perturb = _rotation_z_zyx(5.0).to(device)
    t_px = 2.0 / pixel_size  # 2 Angstroms in voxels
    t_perturb = torch.tensor([t_px, 0.0, 0.0], dtype=torch.float32, device=device)

    # Perturb the reference density; fitting will re-simulate the structure
    # (≈ ref_density) and fit it into this perturbed map.
    perturbed_ref = apply_alignment(
        ref_density, AlignmentResult(R_perturb, t_perturb, score=1.0)
    )

    # ── alignment ─────────────────────────────────────────────────────────────
    result = fit_structure_in_map(
        mobile_atoms=atoms,
        reference_map=perturbed_ref,
        pixel_size_angstroms=pixel_size,
        box_size=box_size,
        simulator=sim,
        exhaustive_config=ExhaustiveSearchConfig(
            angular_step_degrees=5.0,
            pixel_size_angstroms=pixel_size,
        ),
        gradient_config=GradientRefinementConfig(
            n_iterations=200,
            pixel_size_angstroms=pixel_size,
        ),
        verbose=False,
    )

    # ── expected transform ───────────────────────────────────────────────────
    # Here the *reference* is perturbed (not the mobile), so we expect the
    # forward transform: the simulated PDB (mobile) must be rotated/shifted
    # by (R_perturb, t_perturb) to match the displaced density.
    R_expected = R_perturb
    t_expected = t_perturb

    # ── verify ────────────────────────────────────────────────────────────────
    R_pred = result.rotation_matrix.cpu()
    t_pred = result.translation_pixels.cpu()

    angle_err = _rotation_error_deg(R_pred, R_expected.cpu())
    t_err_A = (t_pred - t_expected.cpu()).norm().item() * pixel_size

    assert angle_err < 0.5, f"Rotation error {angle_err:.3f}° > 0.5°"
    assert t_err_A < 0.5, f"Translation error {t_err_A:.3f} Angstroms > 0.5 Angstroms"


# ── download checks (no network) ──────────────────────────────────────────────

_GZ = gzip.compress(b"stand-in for the EMDB map " * 4096, mtime=0)
_GZ_TRUNCATED = _GZ[: len(_GZ) // 2]
_GZ_BAD_CRC = _GZ[:-8] + bytes([_GZ[-8] ^ 0xFF]) + _GZ[-7:]
_URLS = ("https://a.example/x.map.gz", "https://b.example/x.map.gz")


class _Response(io.BytesIO):
    """What ``urlopen`` returns: ``body``, with a Content-Length if given."""

    def __init__(self, body: bytes, content_length: int | None) -> None:
        super().__init__(body)
        self.headers = (
            {} if content_length is None else {"Content-Length": str(content_length)}
        )


def _serve(monkeypatch, served: list) -> list[str]:
    """Patch ``urlopen`` to answer each request with the next of ``served``: a
    ``(body, content_length)`` pair, or an exception to raise. Returns the
    requested URLs."""
    requested: list[str] = []
    answers = iter(served)

    def urlopen(url: str, timeout: float) -> _Response:
        requested.append(url)
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return _Response(*answer)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return requested


@pytest.mark.parametrize(
    ("served", "cached"),
    [
        # the server closes the connection early: fewer bytes than Content-Length
        ([(_GZ_TRUNCATED, len(_GZ)), (_GZ, len(_GZ))], None),
        # ... without a Content-Length: the gzip stream ends early
        ([(_GZ_TRUNCATED, None), (_GZ, None)], None),
        # ... or a chunked response is cut, which urllib raises
        ([http.client.IncompleteRead(b""), (_GZ, len(_GZ))], None),
        # a corrupted file of the right length
        ([(_GZ_BAD_CRC, len(_GZ)), (_GZ, len(_GZ))], None),
        # both URLs fail, then both are tried again
        ([(_GZ_TRUNCATED, len(_GZ))] * 2 + [(_GZ, len(_GZ))], None),
        # a truncated file in $TEAMTOMO_TEST_DATA is fetched again
        ([(_GZ, len(_GZ))], _GZ_TRUNCATED),
    ],
    ids=["short", "short-no-length", "chunk-cut", "bad-crc", "retry", "cached"],
)
def test_download_rejects_incomplete_files(
    served, cached, monkeypatch, tmp_path, tmp_path_factory
):
    """Only a complete file reaches the fixtures."""
    requested = _serve(monkeypatch, served)
    monkeypatch.setenv("TEAMTOMO_TEST_DATA", str(tmp_path))
    if cached is not None:
        (tmp_path / "x.map.gz").write_bytes(cached)

    path = _download("x.map.gz", _URLS, tmp_path_factory)

    assert path.read_bytes() == _GZ
    assert requested == [_URLS[i % 2] for i in range(len(served))]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.map.gz"]


def test_download_gives_up(monkeypatch, tmp_path, tmp_path_factory):
    """When every try fails, the error names the file and no file is left."""
    _serve(monkeypatch, [(_GZ_TRUNCATED, len(_GZ))] * _DOWNLOAD_PASSES * len(_URLS))
    monkeypatch.setenv("TEAMTOMO_TEST_DATA", str(tmp_path))

    with pytest.raises(OSError, match=r"could not download x\.map\.gz"):
        _download("x.map.gz", _URLS, tmp_path_factory)
    assert list(tmp_path.iterdir()) == []
