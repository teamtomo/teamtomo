"""What a TiltSeries was built with: loader, source file, package versions."""

import functools
import importlib.metadata
import subprocess
from pathlib import Path
from typing import Any


@functools.cache
def _teamtomo_package_versions() -> dict[str, str]:
    """Versions of the installed teamtomo packages, by distribution name.

    A distribution is a teamtomo package when one of its project URLs points to
    github.com/teamtomo.
    """
    versions = {}
    for dist in importlib.metadata.distributions():
        urls = dist.metadata.get_all("Project-URL") or []
        urls += dist.metadata.get_all("Home-page") or []
        if any("github.com/teamtomo" in url for url in urls):
            versions[dist.metadata["Name"]] = dist.version
    return dict(sorted(versions.items()))


@functools.cache
def _source_checkout_commit() -> tuple[str, bool] | None:
    """`(commit, dirty)` of the git checkout torch_cryo_image_models runs from.

    None when it is installed rather than run from a source checkout, i.e. when
    the package's pyproject.toml (two levels above this module, in a checkout)
    is not tracked by a git repository, or git is not available.
    """
    package_dir = Path(__file__).resolve().parents[2]

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=package_dir,
            capture_output=True,
            text=True,
            timeout=10,
        )

    if not (package_dir / "pyproject.toml").is_file():
        return None
    try:
        if git("ls-files", "--error-unmatch", "pyproject.toml").returncode != 0:
            return None
        commit = git("rev-parse", "HEAD").stdout.strip()
        dirty = git("diff", "--quiet", "HEAD", "--").returncode != 0
    except (OSError, subprocess.SubprocessError):
        return None
    return (commit, dirty) if commit else None


def loader_provenance(loader: str, source: Path | str | None) -> dict[str, Any]:
    """Record of what a loader built a TiltSeries with.

    Parameters
    ----------
    loader : str
        Name of the loader, e.g. `"from_warp_xml"`.
    source : Path | str | None
        The file or directory the alignment was read from.

    Returns
    -------
    provenance : dict
        `loader`, `source` (absolute path, as a string), `packages` (version of
        each installed teamtomo package) and, when torch-cryo-image-models runs from
        a git checkout, `git_commit` and `git_dirty` (uncommitted changes to
        tracked files).
    """
    provenance: dict[str, Any] = {
        "loader": loader,
        "source": str(Path(source).resolve()) if source is not None else None,
        "packages": dict(_teamtomo_package_versions()),
    }
    checkout = _source_checkout_commit()
    if checkout is not None:
        provenance["git_commit"], provenance["git_dirty"] = checkout
    return provenance
