"""Test data: synthetic EER movies (fast tests) and one public EER movie (slow).

A module of its own (not conftest), so tests import it by a unique name.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch

import eerfile
from eerfile.testing import random_events, write_eer


def render_groups(*args, **kwargs) -> torch.Tensor:
    """``eerfile.render_groups``, its groups stacked into one tensor."""
    return torch.stack(list(eerfile.render_groups(*args, **kwargs)))


def render_frame_groups(*args, **kwargs) -> torch.Tensor:
    """``eerfile.render_frame_groups``, its groups stacked into one tensor."""
    return torch.stack(list(eerfile.render_frame_groups(*args, **kwargs)))


# EMPIAR-10973 (apoferritin, Falcon 4, 371 frames, compression 65001), one movie
REAL_MOVIE = "FoilHole_2851198_Data_2816361_2816363_20210904_123726_EER.eer"
REAL_MOVIE_URL = (
    "https://ftp.ebi.ac.uk/empiar/world_availability/10973/data/Images-Disc1/"
    f"GridSquare_2811583/Data/{REAL_MOVIE}"
)
REAL_MOVIE_SHA256 = "fa2fef7f2747d5f0e3af8709c5d9116f7043455df9f51f6caa20cd0b0d7a4fde"

# the movie's header has no pixel size: render() needs total_fluence (e/A^2)
REAL_MOVIE_FLUENCE = 40.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _data_dir() -> Path:
    """Where the movie is cached: ``$TEAMTOMO_TEST_DATA/eerfile`` (CI caches
    it), else ``~/.cache/eerfile-test-data/empiar-10973`` -- never the repo."""
    if os.environ.get("TEAMTOMO_TEST_DATA"):
        return Path(os.environ["TEAMTOMO_TEST_DATA"]) / "eerfile"
    return Path.home() / ".cache" / "eerfile-test-data" / "empiar-10973"


@pytest.fixture(scope="session")
def real_movie() -> Path:
    """The public EMPIAR-10973 movie (138 MiB), downloaded once and verified."""
    directory = _data_dir()
    path = directory / REAL_MOVIE
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(REAL_MOVIE + ".part")
        with urllib.request.urlopen(REAL_MOVIE_URL, timeout=60) as response:
            with open(partial, "wb") as f:
                shutil.copyfileobj(response, f)
        partial.replace(path)
    digest = _sha256(path)
    if digest != REAL_MOVIE_SHA256:
        raise AssertionError(f"{path} has sha256 {digest}, not {REAL_MOVIE_SHA256}")
    return path


# compression -> encoder keywords (code lengths); 65002 with unusual ones too
VARIANTS = {
    "65000": {"compression": 65000},
    "65001": {"compression": 65001},
    "65002-7-2-2": {"compression": 65002, "skipbits": 7, "horzbits": 2, "vertbits": 2},
    "65002-6-1-3": {"compression": 65002, "skipbits": 6, "horzbits": 1, "vertbits": 3},
    "65002-9-3-3": {"compression": 65002, "skipbits": 9, "horzbits": 3, "vertbits": 3},
}

# doses per pixel per frame: empty frames, sparse (long continuation runs),
# typical (~0.02), dense, and every pixel hit
DOSES = (0.0, 0.003, 0.02, 0.2, 1.0, 0.0005, 0.05, 0.01)


def make_movie(
    path: Path,
    variant: str,
    height: int = 24,
    width: int = 96,
    doses: tuple[float, ...] = DOSES,
    seed: int = 0,
    **kwargs: object,
) -> tuple[Path, list]:
    """Write a synthetic movie; returns (path, the frames' events)."""
    kw = dict(VARIANTS[variant]) | kwargs
    rng = np.random.default_rng(seed)
    frames = [
        random_events(
            rng,
            height,
            width,
            d,
            int(kw.get("horzbits", 2)),
            int(kw.get("vertbits", 2)),
        )
        for d in doses
    ]
    write_eer(path, frames, height, width, **kw)  # type: ignore[arg-type]
    return path, frames


@pytest.fixture(scope="session", params=list(VARIANTS))
def movie(request, tmp_path_factory) -> Path:
    """A small synthetic movie of each compression variant."""
    path = tmp_path_factory.mktemp("eer") / f"{request.param}.eer"
    return make_movie(path, request.param)[0]
