"""Build, cache and load a Mojo Python-extension module.

`load_extension` compiles a ``<name>.mojo`` root file to a shared library
with the ``mojo`` compiler the ``mojo`` / ``max`` wheels bring, caches it, and
loads it as a Python extension module. The root file may import Mojo modules
from extra include directories (``mojo build -I``), such as
`MOJO_INCLUDE_DIR`, the Mojo sources this package shares. It replaces
``mojo.importer`` (the import hook Mojo ships) for the TeamTomo packages,
because that hook:

* names a cached build after a hash of the sources only, although a build is
  specific to the CPU it was made on (``--target-cpu`` and its features), to
  the GPU (``--target-accelerator``), to the Mojo toolchain and to the Python
  environment it was built in (the library path of the Mojo runtime is baked
  in). A cache shared between machines, e.g. an environment on a cluster file
  system, then serves a build to a machine that can't run it;
* writes the shared library in place under its final name, so a second process
  starting meanwhile can load a truncated file;
* deletes other processes' fresh builds before compiling;
* needs the Mojo source directory on ``sys.path`` and adds a meta-path finder.

Here the cache key covers all of the above, the sources of the include
directories included (see `build_key`), a build is
written to a temporary file and moved into place atomically, and nothing is
added to ``sys.path`` or ``sys.meta_path``.

Loading the Mojo runtime also overwrites ``PYTHONEXECUTABLE`` and
``PYTHONPATH`` in the process environment (it looks for a ``python3`` on
``PATH``), which every child Python process then inherits: one started from
another interpreter than that ``python3`` crashes or runs in the wrong
environment. `load_extension` puts both variables back.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import os
import pathlib
import subprocess
import sys
import threading
import time
import uuid
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from types import ModuleType

#: The Mojo sources shared by the TeamTomo packages, e.g. ``DeviceSession`` in
#: ``teamtomo_device_session.mojo``. Pass it in ``include_dirs`` to
#: `load_extension` to import them from a package's Mojo root file.
MOJO_INCLUDE_DIR = pathlib.Path(__file__).resolve().parent / "mojo"

#: Set to a directory to keep every compiled kernel there instead of next to
#: the Mojo sources (or the user cache when those are read-only).
CACHE_DIR_ENV = "TEAMTOMO_MOJO_CACHE_DIR"

_IN_TREE_CACHE_DIR_NAME = "__mojocache__"
_USER_CACHE_SUBDIR = "teamtomo-mojo"
# builds for other sources / toolchains / machines that nothing has loaded for
# this long are removed when a new build is written next to them
_PRUNE_AFTER_SECONDS = 30 * 24 * 3600
# environment variables the Mojo runtime overwrites when it is loaded
_CLOBBERED_ENV = ("PYTHONEXECUTABLE", "PYTHONPATH")

_lock = threading.Lock()
_loaded: dict[tuple[str, str, tuple[str, ...]], ModuleType] = {}


class MojoNotInstalledError(ImportError):
    """The ``mojo`` package (the compiler) is not installed.

    Expected on platforms without ``mojo`` / ``max`` wheels (Windows, Intel
    macOS, Linux with glibc older than 2.34).
    """


class MojoBuildError(ImportError):
    """The Mojo compiler is installed but could not build the kernels."""


class MojoCacheError(MojoBuildError):
    """There is no writable directory to cache the compiled kernels in."""


class MojoLoadError(ImportError):
    """The kernels were built but the shared library could not be loaded."""


# ---------------------------------------------------------------------------
# cache key
# ---------------------------------------------------------------------------


def _run_mojo(args: list[str]) -> subprocess.CompletedProcess[bytes]:
    """Run the bundled ``mojo`` compiler, capturing its output."""
    try:
        from mojo.run import subprocess_run_mojo
    except ImportError as exc:
        raise MojoNotInstalledError(
            "the Mojo kernels need the mojo and max packages, which are "
            "installed with this package on Linux (glibc >= 2.34) and Apple "
            "Silicon macOS"
        ) from exc
    try:
        result: subprocess.CompletedProcess[bytes] = subprocess_run_mojo(
            args, capture_output=True, check=True
        )
        return result
    except subprocess.CalledProcessError:
        raise
    except Exception as exc:  # the `mojo` executable is missing or can't start
        raise MojoBuildError(f"the mojo compiler could not be run: {exc}") from exc


def effective_target() -> str:
    """What the compiler builds for on this machine: CPU, features, GPU."""
    try:
        result = _run_mojo(["build", "--print-effective-target"])
    except subprocess.CalledProcessError as exc:
        raise MojoBuildError(
            "the mojo compiler could not report its build target:\n" + _tail(exc.stderr)
        ) from exc
    return result.stdout.decode(errors="replace")


def _distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "none"


def _toolchain_root() -> str:
    """Where the Mojo runtime libraries live: a build links them by this path."""
    try:
        from mojo._package_root import get_package_root

        return str(get_package_root())
    except Exception:
        return sys.prefix


def _hash_sources(hasher: hashlib._Hash, directory: pathlib.Path, tag: str) -> None:
    # os.walk, as rglob doesn't enter linked directories: a shared Mojo package is
    # a link to its own directory in a source checkout
    paths = [
        pathlib.Path(root, name)
        for root, _, names in os.walk(directory, followlinks=True)
        for name in names
        if name.endswith(".mojo")
    ]
    for path in sorted(paths):
        hasher.update(f"{tag}{path.relative_to(directory)}".encode())
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")


def build_key(
    source_dir: pathlib.Path,
    target: str,
    include_dirs: Iterable[pathlib.Path] = (),
) -> str:
    """Hash of everything a compiled build depends on.

    The Mojo sources in ``source_dir`` and in each of the ``include_dirs`` the
    build imports from, the Mojo and MAX versions, the Python version, the
    location of the Mojo runtime the build links against, and the compiler's
    build ``target`` (CPU model and features, GPU architecture).
    """
    hasher = hashlib.sha256()
    _hash_sources(hasher, source_dir, "")
    for index, include_dir in enumerate(include_dirs):
        _hash_sources(hasher, include_dir, f"-I{index}:")
    for item in (
        _distribution_version("mojo"),
        _distribution_version("max"),
        sys.implementation.cache_tag or "",
        _toolchain_root(),
        target,
    ):
        hasher.update(item.encode())
        hasher.update(b"\0")
    return hasher.hexdigest()[:16]


# ---------------------------------------------------------------------------
# cache location
# ---------------------------------------------------------------------------


def _user_cache_dir(name: str) -> pathlib.Path:
    root = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
    return pathlib.Path(root).expanduser() / _USER_CACHE_SUBDIR / name


def cache_dirs(name: str, source_dir: pathlib.Path) -> list[pathlib.Path]:
    """Where a build of ``name`` may be cached, in order of preference.

    ``$TEAMTOMO_MOJO_CACHE_DIR/<name>`` alone when that variable is set.
    Otherwise ``__mojocache__`` next to the Mojo sources, then the user cache
    (``$XDG_CACHE_HOME`` or ``~/.cache``, under ``teamtomo-mojo/<name>``) for
    when the sources are read-only, as in a system-wide ``site-packages``.
    """
    override = os.environ.get(CACHE_DIR_ENV)
    if override:
        return [pathlib.Path(override).expanduser() / name]
    return [source_dir / _IN_TREE_CACHE_DIR_NAME, _user_cache_dir(name)]


def _writable(directory: pathlib.Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    return os.access(directory, os.W_OK | os.X_OK)


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def _tail(output: bytes | None, lines: int = 40) -> str:
    text = (output or b"").decode(errors="replace").strip()
    return "\n".join(text.splitlines()[-lines:])


def _prune(directory: pathlib.Path, name: str, keep: pathlib.Path) -> None:
    """Remove builds of ``name`` that nothing has loaded for a month."""
    cutoff = time.time() - _PRUNE_AFTER_SECONDS
    for path in directory.glob(f"{name}.*.so"):
        with contextlib.suppress(OSError):
            if path != keep and path.stat().st_mtime < cutoff:
                path.unlink()


def _build(
    root_file: pathlib.Path,
    library: pathlib.Path,
    include_dirs: tuple[pathlib.Path, ...] = (),
) -> None:
    """Compile ``root_file`` to ``library``, which appears complete or not at all.

    The compiler writes to a temporary file in the same directory, which is
    then renamed: another process sees either no build or a whole one, never a
    partial file, and concurrent builders can't corrupt each other's output.
    """
    temporary = library.with_name(f".{library.stem}.{uuid.uuid4().hex}.tmp.so")
    try:
        includes = [arg for d in include_dirs for arg in ("-I", str(d))]
        _run_mojo(
            [
                "build",
                str(root_file),
                "--emit",
                "shared-lib",
                "-o",
                str(temporary),
                *includes,
            ]
        )
        os.replace(temporary, library)
    except subprocess.CalledProcessError as exc:
        raise MojoBuildError(
            f"compiling {root_file.name} with mojo failed:\n{_tail(exc.stderr)}"
        ) from exc
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink()


def _cached_or_built_library(
    name: str,
    source_dir: pathlib.Path,
    include_dirs: tuple[pathlib.Path, ...] = (),
) -> pathlib.Path:
    """The compiled library of ``name`` for this machine, building it if needed."""
    root_file = source_dir / f"{name}.mojo"
    if not root_file.is_file():
        raise MojoBuildError(f"Mojo source {root_file} not found")
    key = build_key(source_dir, effective_target(), include_dirs)
    filename = f"{name}.{key}.so"

    candidates = cache_dirs(name, source_dir)
    for directory in candidates:
        if (directory / filename).is_file():
            return directory / filename
    for directory in candidates:
        if _writable(directory):
            library = directory / filename
            _build(root_file, library, include_dirs)
            _prune(directory, name, keep=library)
            return library
    raise MojoCacheError(
        "no writable directory to cache the compiled Mojo kernels in (tried "
        + ", ".join(str(directory) for directory in candidates)
        + f"); set {CACHE_DIR_ENV} to one"
    )


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _preserved_environment() -> Iterator[None]:
    """Undo what loading the Mojo runtime does to the process environment.

    The runtime sets ``PYTHONEXECUTABLE`` (to the first ``python3`` on
    ``PATH``) and ``PYTHONPATH`` with the C ``setenv``. ``os.environ`` doesn't
    see that, but every child process inherits it. Afterwards the C environment
    is made to agree with ``os.environ`` again for those variables.
    """
    try:
        yield
    finally:
        for key in _CLOBBERED_ENV:
            value = os.environ.get(key)
            if value is None:
                os.unsetenv(key)
            else:
                os.putenv(key, value)


def _load_failure_hint(error: BaseException) -> str:
    message = str(error)
    if "GLIBCXX" in message or "CXXABI" in message or "libstdc++" in message:
        return (
            " The Mojo runtime needs a newer libstdc++ than the one already "
            "loaded in this process, typically the one of a conda environment "
            "that an earlier import (e.g. numpy) loaded. Import torch before "
            "numpy, or update the environment's libstdc++ (e.g. `conda install "
            "-c conda-forge 'libstdcxx-ng>=12'`)."
        )
    if "GLIBC_" in message:
        return " The Mojo runtime needs glibc 2.34 or newer."
    return ""


def _load(name: str, library: pathlib.Path) -> ModuleType:
    loader = importlib.machinery.ExtensionFileLoader(name, str(library))
    spec = importlib.util.spec_from_file_location(name, str(library), loader=loader)
    if spec is None:  # pragma: no cover  (only for an unknown file suffix)
        raise MojoLoadError(f"can't load {library} as an extension module")
    # Mojo's PythonModuleBuilder.add_type creates the bound type without a
    # __module__, which CPython >= 3.12 flags with a DeprecationWarning at load.
    # Ignore it here so that a warnings-as-errors filter can't abort the load.
    with warnings.catch_warnings(), _preserved_environment():
        warnings.filterwarnings(
            "ignore",
            message=".*has no __module__ attribute",
            category=DeprecationWarning,
        )
        try:
            module = importlib.util.module_from_spec(spec)
            loader.exec_module(module)
        except ImportError as exc:
            raise MojoLoadError(
                f"the compiled Mojo kernels ({library}) failed to load: {exc}."
                + _load_failure_hint(exc)
            ) from exc
    with contextlib.suppress(OSError):
        os.utime(library)  # mark as in use, for `_prune`
    return module


def load_extension(
    name: str,
    source_dir: pathlib.Path,
    include_dirs: Iterable[pathlib.Path] = (),
) -> ModuleType:
    """Return the extension module built from ``source_dir/<name>.mojo``.

    ``include_dirs`` are searched for the Mojo modules the sources import
    (``mojo build -I``), after ``source_dir``; their sources are part of the
    cache key, so editing one rebuilds. Builds first unless a build for these
    sources, this toolchain, this Python environment and this machine is
    cached. Loaded once per process.

    Parameters
    ----------
    name : str
        Root file of the extension, without ``.mojo``; also the module name.
    source_dir : pathlib.Path
        Directory holding ``<name>.mojo``.
    include_dirs : Iterable[pathlib.Path]
        Extra directories the sources import Mojo modules from.

    Returns
    -------
    ModuleType
        The loaded extension module.

    Raises
    ------
    ImportError
        A `MojoNotInstalledError`, `MojoBuildError` or `MojoLoadError`, each
        saying what went wrong.
    """
    source_dir = pathlib.Path(source_dir).resolve()
    includes = tuple(pathlib.Path(d).resolve() for d in include_dirs)
    key = (name, str(source_dir), tuple(str(d) for d in includes))
    with _lock:
        module = _loaded.get(key)
        if module is None:
            library = _cached_or_built_library(name, source_dir, includes)
            module = _load(name, library)
            _loaded[key] = module
    return module
