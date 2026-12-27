"""Test data: synthetic EER movies (fast tests) and one public EER movie (slow).

A module of its own (not conftest), so tests import it by a unique name.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import time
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


def assert_same_values(got: torch.Tensor, expected: np.ndarray) -> None:
    """Shapes and values are equal, whatever the dtype.

    ``torch.equal`` is ~100x faster than ``assert_array_equal`` on large arrays,
    which then only reports where they differ.
    """
    got = got.cpu().to(torch.int64)
    if not torch.equal(got, torch.from_numpy(expected)):
        np.testing.assert_array_equal(got.numpy(), expected)
        raise AssertionError(f"shapes differ: {got.shape}, {expected.shape}")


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
    """Where the movie is cached: ``$TEAMTOMO_TEST_DATA/eerfile``, else
    ``~/.cache/eerfile-test-data/empiar-10973`` -- never the repo."""
    if os.environ.get("TEAMTOMO_TEST_DATA"):
        return Path(os.environ["TEAMTOMO_TEST_DATA"]) / "eerfile"
    return Path.home() / ".cache" / "eerfile-test-data" / "empiar-10973"


DOWNLOAD_TRIES = 3
# between tries, so a server that refuses connections for a while can recover
RETRY_DELAY_SECONDS = 30.0


def download_verified(url: str, path: Path, sha256: str) -> Path:
    """``path``, downloaded from ``url`` unless already there, with ``sha256``.

    A file that fails the check, cached or new, is deleted and fetched again,
    up to ``DOWNLOAD_TRIES`` times, ``RETRY_DELAY_SECONDS`` apart.
    """
    if path.exists() and _sha256(path) != sha256:
        path.unlink()  # e.g. cached from a cut download before this check
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # via a temporary name of this process's own, so an interrupted download is
    # never reused and two processes never write the same file
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    errors = []
    for attempt in range(DOWNLOAD_TRIES):
        if attempt:
            time.sleep(RETRY_DELAY_SECONDS)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                with open(partial, "wb") as f:
                    shutil.copyfileobj(response, f)
            digest = _sha256(partial)
            if digest != sha256:
                raise OSError(f"sha256 {digest}, not {sha256}")
        # URLError, refused, timed-out or cut connections, incomplete files
        except (OSError, http.client.HTTPException) as e:
            partial.unlink(missing_ok=True)
            errors.append(repr(e))
            continue
        partial.replace(path)
        return path
    raise OSError(f"could not download {url}:\n" + "\n".join(errors))


@pytest.fixture(scope="session")
def real_movie() -> Path:
    """The public EMPIAR-10973 movie (138 MiB), downloaded once and verified.

    Skips, rather than errors, when it can't be downloaded: an outage at EMPIAR
    is no failure of eerfile.
    """
    try:
        return download_verified(
            REAL_MOVIE_URL, _data_dir() / REAL_MOVIE, REAL_MOVIE_SHA256
        )
    except OSError as e:
        pytest.skip(f"EMPIAR-10973 movie unavailable: {e}")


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
