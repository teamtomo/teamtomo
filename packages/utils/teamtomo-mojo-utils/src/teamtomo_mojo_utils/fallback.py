"""Say loudly when a package runs without its Mojo kernels, why, and what fixes it.

A TeamTomo package with Mojo kernels falls back to its pure-torch backend when
the kernels can't be used: the default ``auto`` backend keeps every function
working. That costs a lot of speed and memory, so it must never happen
silently. `report_fallback` (one per package, per kind of kernels and per
process) classifies why the kernels are missing -- the platform, the
installation, the compiler, the GPU, the process -- and warns with a
`MojoFallbackWarning` that says what happened, why, and a fix that works
on this platform. `report_slow_call` does the same, more briefly, for a
single call the kernels can't serve (an unsupported dtype, a ``torch.func``
transform, ...), once per reason, with a `MojoSlowCallWarning`.

Two environment variables change what happens:

* ``TEAMTOMO_MOJO_QUIET=1`` -- no warnings;
* ``TEAMTOMO_MOJO_STRICT=1`` -- raise `MojoFallbackError` instead of
  falling back.

The platform facts quoted in the messages come from Modular's documentation
for Mojo 1.2 (https://mojolang.org/docs/requirements/) and MAX 26.7
(https://max.modular.com/stable/system-requirements/,
https://max.modular.com/stable/gpu/hardware-compatibility/).
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import re
import sys
import threading
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .build import MojoBuildError, MojoCacheError, MojoLoadError, MojoNotInstalledError

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Iterable

Kind = Literal["cpu", "gpu"]

#: Set to 1 to silence every `MojoFallbackWarning`.
QUIET_ENV = "TEAMTOMO_MOJO_QUIET"
#: Set to 1 to raise `MojoFallbackError` instead of falling back to torch.
STRICT_ENV = "TEAMTOMO_MOJO_STRICT"

ISSUES_URL = "https://github.com/teamtomo/teamtomo/issues"
#: The oldest glibc the mojo / max wheels run on.
MIN_GLIBC = (2, 34)
#: The oldest macOS the mojo / max wheels run on (Sequoia).
MIN_MACOS = 15
_GLIBC = f"{MIN_GLIBC[0]}.{MIN_GLIBC[1]}"
# the pins of the mojo / max requirements, if the metadata can't be read
_DEFAULT_REQUIREMENTS = ("mojo==1.2.0", "max>=26.7.0")

_RULE = "=" * 70

#: what runs in place of the kernels, in the warnings, unless a package says
TORCH_BACKEND = "its pure-torch backend"


class MojoFallbackWarning(RuntimeWarning):
    """A package is running on its pure-torch backend instead of its Mojo kernels."""


class MojoSlowCallWarning(MojoFallbackWarning):
    """One kind of call runs on the pure-torch backend: the kernels can't serve it.

    A `MojoFallbackWarning`, so that filtering that filters this too.
    """


class MojoFallbackError(RuntimeError):
    """The Mojo kernels can't be used and ``TEAMTOMO_MOJO_STRICT`` is set."""


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() not in ("", "0", "false", "no")


def quiet() -> bool:
    """Whether ``TEAMTOMO_MOJO_QUIET`` is set."""
    return _flag(QUIET_ENV)


def strict() -> bool:
    """Whether ``TEAMTOMO_MOJO_STRICT`` is set."""
    return _flag(STRICT_ENV)


# ---------------------------------------------------------------------------
# the platform
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Platform:
    """The facts about this machine that decide whether Mojo can run on it."""

    system: str  # "Linux", "Darwin", "Windows", ...
    machine: str  # "x86_64", "arm64", "aarch64", ...
    glibc: tuple[int, int] | None = None  # Linux only; None if not glibc
    macos: tuple[int, ...] | None = None  # Darwin only
    rosetta: bool = False  # an x86_64 Python translated on an Apple silicon Mac

    def describe(self) -> str:
        """E.g. ``Linux x86_64, glibc 2.28`` or ``macOS 15.6 arm64``."""
        if self.system == "Linux":
            libc = (
                f"glibc {self.glibc[0]}.{self.glibc[1]}"
                if self.glibc
                else "not glibc (e.g. musl)"
            )
            return f"Linux {self.machine}, {libc}"
        if self.system == "Darwin":
            version = ".".join(str(v) for v in self.macos or ()) or "?"
            return f"macOS {version} {self.machine}"
        return f"{self.system} {self.machine}"


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def _running_under_rosetta() -> bool:
    try:
        libc = ctypes.CDLL("/usr/lib/libc.dylib")
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        result = libc.sysctlbyname(
            b"sysctl.proc_translated", ctypes.byref(value), ctypes.byref(size), None, 0
        )
    except (OSError, AttributeError):
        return False
    return result == 0 and value.value == 1


def detect_platform() -> Platform:
    """The `Platform` this process runs on."""
    system = platform.system()
    machine = platform.machine().lower() or "unknown"
    if system == "Linux":
        name, version = platform.libc_ver()
        glibc = None
        if name == "glibc" and version:
            parts = _version_tuple(version)
            glibc = (parts[0], parts[1] if len(parts) > 1 else 0)
        return Platform(system, machine, glibc=glibc)
    if system == "Darwin":
        macos = _version_tuple(platform.mac_ver()[0]) or None
        rosetta = machine == "x86_64" and _running_under_rosetta()
        return Platform(system, machine, macos=macos, rosetta=rosetta)
    return Platform(system, machine)


# ---------------------------------------------------------------------------
# the GPU
# ---------------------------------------------------------------------------


def detect_gpu() -> str | None:
    """The name (and architecture) of the GPU torch sees, or None."""
    try:
        import torch

        if torch.cuda.is_available():
            index = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(index)
            if getattr(torch.version, "hip", None):
                arch = getattr(properties, "gcnArchName", "").split(":")[0]
            else:
                arch = f"sm_{properties.major}{properties.minor}"
            return f"{properties.name} ({arch})" if arch else str(properties.name)
        if torch.backends.mps.is_available():
            chip = platform.processor() or "Apple GPU"
            return f"Apple GPU (MPS, {chip})"
    except Exception:
        pass
    return None


#: The GPUs Mojo 1.2 can program, from Modular's GPU requirements
#: (https://mojolang.org/docs/requirements/).
SUPPORTED_GPUS = (
    "NVIDIA (driver 580 or newer): B200, B300, B100, DGX Spark, H200, H100, L4,\n"
    "    L40, A100, A10, A1000, T4, Jetson Thor / Orin / Orin Nano, and\n"
    "    GeForce RTX 20xx, 30xx, 40xx and 50xx\n"
    "  AMD (driver 6.3.3 or newer; ROCm 7.0+ for the MI355X): Instinct MI355X,\n"
    "    MI325X, MI300X, MI250X; Radeon RX 9070 / 9060, RX 7900 / 7800 / 7700 /\n"
    "    7600, RX 6900, 890M / 880M / 860M, 8060S, 780M, Steam Deck\n"
    "  Apple: the M1 to M5 chips (macOS 15 or newer, Xcode 16 or newer)"
)


# ---------------------------------------------------------------------------
# what is wrong, and what to do about it
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Diagnosis:
    """Why the kernels can't be used (``cause`` names the case) and the fix."""

    cause: str
    why: str
    fix: str


def _requirements(package: str) -> tuple[str, ...]:
    """The mojo / max pins ``package`` needs, as in its metadata and this one's.

    A package's own pin wins over this package's: the GPU packages require
    ``max`` themselves, while this package requires only ``mojo``.
    """
    pins: dict[str, str] = {}
    for name in (package, "teamtomo-mojo-utils"):
        try:
            requires = importlib.metadata.requires(name) or []
        except importlib.metadata.PackageNotFoundError:
            continue
        for requirement in requires:
            spec = requirement.split(";")[0].strip().replace(" ", "")
            match = re.match(r"^(mojo|max)\b", spec)
            if match:
                pins.setdefault(match.group(1), spec)
    return tuple(sorted(pins.values(), reverse=True)) or _DEFAULT_REQUIREMENTS


def _quoted(requirements: Iterable[str]) -> str:
    return " ".join(f"'{r}'" for r in requirements)


def _error_text(error: BaseException) -> str:
    """The error and every error it was raised from."""
    texts = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        texts.append(str(current))
        current = current.__cause__ or current.__context__
    return "\n".join(texts)


def _platform_diagnosis(package: str, here: Platform) -> Diagnosis | None:
    """Why Mojo can't run on this platform at all, or None if it can."""
    on = f"This machine ({here.describe()})"
    if here.system == "Windows":
        return Diagnosis(
            "windows",
            "Mojo doesn't run natively on Windows.\n"
            f"  {on} runs Windows, and Modular publishes\n"
            "  no mojo / max packages for it, so they were not installed.",
            "use WSL2 with Ubuntu 22.04 or newer, which is how Modular says to\n"
            "  run Mojo on Windows, and install the package there:\n"
            f"      pip install {package}\n"
            "  For an NVIDIA GPU inside WSL2, install the NVIDIA driver (580 or\n"
            "  newer) on Windows itself, not inside WSL; WSL passes it through.\n"
            "  (Modular documents this setup but lists no GPU as tested in WSL.)",
        )
    if here.system == "Darwin" and here.rosetta:
        return Diagnosis(
            "rosetta",
            "this Python is an Intel (x86_64) build running under Rosetta 2 on\n"
            "  an Apple silicon Mac. Modular publishes mojo / max only for\n"
            "  native arm64 macOS, so they were not installed.",
            "use a native arm64 Python (the python.org installer, Homebrew in\n"
            "  /opt/homebrew, or `uv python install`) and install the package\n"
            "  in it. Check with:\n"
            "      python -c 'import platform; print(platform.machine())'\n"
            "  which must print arm64.",
        )
    if here.system == "Darwin" and here.machine != "arm64":
        return Diagnosis(
            "intel-mac",
            "Mojo supports macOS only on Apple silicon (M1 to M5).\n"
            f"  {on} has an Intel CPU, and Modular\n"
            "  publishes no mojo / max packages for Intel Macs, so they were not\n"
            "  installed.",
            "there is no way to run the Mojo kernels natively on an Intel Mac;\n"
            f"  {package} keeps working on its torch backend. The only route to\n"
            "  the kernels is a Linux x86_64 container, e.g. with Docker Desktop:\n"
            "      docker run -it python:3.12-bookworm\n"
            f"      pip install {package}     (inside the container)\n"
            "  That gives the Mojo CPU kernels only, never the GPU ones: Docker\n"
            "  on macOS can't pass a GPU through, and Mojo doesn't support the\n"
            "  GPUs of Intel Macs. It needs a 2013 (Haswell) or newer CPU.",
        )
    if here.system == "Darwin" and here.macos and here.macos[0] < MIN_MACOS:
        return Diagnosis(
            "old-macos",
            f"Mojo needs macOS {MIN_MACOS} (Sequoia) or newer.\n"
            f"  {on} runs an older macOS, so the\n"
            "  mojo / max packages were not installed.",
            f"update macOS to {MIN_MACOS} or newer, then reinstall the package:\n"
            f"      pip install --force-reinstall {package}",
        )
    if here.system == "Linux" and here.glibc is not None and here.glibc < MIN_GLIBC:
        return Diagnosis(
            "old-glibc",
            f"Mojo needs glibc {_GLIBC} or newer on Linux.\n"
            f"  {on} has an older one, as\n"
            "  Rocky / RHEL / CentOS 8-era clusters do, and Modular publishes no\n"
            "  mojo / max packages for it, so they were not installed.",
            "run in a container with a newer glibc; it can still use the GPU.\n"
            "  Tested on a Rocky Linux 8 A100 cluster with Apptainer:\n"
            "      apptainer exec --nv docker://gcc:13 bash\n"
            "  or with Docker (needs the NVIDIA Container Toolkit for --gpus):\n"
            "      docker run --gpus all -it gcc:13\n"
            "  gcc:13 is Debian 12 (glibc 2.36) without Python; bring your own\n"
            "  (e.g. uv). python:3.12-bookworm is the same base with Python 3.12.\n"
            "  Any ubuntu:22.04 or newer image works too. Then, inside it:\n"
            f"      pip install {package}\n"
            "  The GPU kernels also need NVIDIA driver 580 or newer on the host.",
        )
    if here.system == "Linux" and here.glibc is None:
        return Diagnosis(
            "no-glibc",
            "Mojo needs a glibc-based Linux.\n"
            f"  {on} uses another C library\n"
            "  (e.g. musl on Alpine), so the mojo / max packages were not\n"
            "  installed.",
            "use a glibc-based Linux (2.34 or newer), e.g. a python:3.12-bookworm\n"
            "  or ubuntu:22.04 container instead of an Alpine one, and\n"
            f"      pip install {package}",
        )
    if here.system == "Linux" and here.machine not in ("x86_64", "amd64", "aarch64"):
        return Diagnosis(
            "unsupported-cpu",
            f"Mojo runs only on x86_64 and ARM64 CPUs.\n  {on} has neither.",
            f"there is no way to run the Mojo kernels here; {package} keeps\n"
            "  working on its torch backend.",
        )
    if here.system not in ("Linux", "Darwin"):
        return Diagnosis(
            "unsupported-os",
            f"Mojo runs only on Linux and Apple silicon macOS.\n  {on} runs neither.",
            f"there is no way to run the Mojo kernels here; {package} keeps\n"
            "  working on its torch backend.",
        )
    return None


def diagnose(
    package: str,
    kind: Kind,
    error: BaseException,
    *,
    cache_dirs: Iterable[pathlib.Path] = (),
    here: Platform | None = None,
    gpu: str | None = None,
) -> Diagnosis:
    """Classify why the ``kind`` kernels of ``package`` failed with ``error``.

    ``cache_dirs`` are where the package caches its builds; ``here`` and ``gpu``
    default to the detected platform and GPU.
    """
    from .loader import MojoForkedError

    here = detect_platform() if here is None else here
    text = _error_text(error)
    caches = [str(directory) for directory in cache_dirs]
    issue = f"open an issue at {ISSUES_URL} with this whole warning"

    if isinstance(error, MojoForkedError):
        return Diagnosis(
            "forked",
            "this process was forked after the Mojo kernels were loaded in its\n"
            "  parent, and the Mojo runtime's threads don't survive fork(): a\n"
            "  kernel call here would hang forever.",
            "start worker processes with 'spawn' or 'forkserver' instead of\n"
            "  'fork' (the default on Linux), e.g.\n"
            "      DataLoader(..., multiprocessing_context='spawn')\n"
            "      multiprocessing.set_start_method('spawn')",
        )
    if isinstance(error, MojoNotInstalledError):
        diagnosis = _platform_diagnosis(package, here)
        if diagnosis is not None:
            return diagnosis
        requirements = _quoted(_requirements(package))
        return Diagnosis(
            "not-installed",
            "the mojo and max packages (the Mojo compiler and runtime) are not\n"
            f"  installed in this environment, although this platform\n"
            f"  ({here.describe()}) supports them. They are installed with\n"
            f"  {package} normally; an install with --no-deps, or a lock file\n"
            "  made on another platform, leaves them out.",
            "install them into this environment:\n"
            f"      pip install {requirements}\n"
            f"  or, in a uv project:  uv add {requirements}",
        )
    if isinstance(error, MojoLoadError) and re.search(
        r"GLIBCXX|CXXABI|libstdc\+\+", text
    ):
        return Diagnosis(
            "libstdcxx",
            "the Mojo runtime needs a newer libstdc++ than the one already\n"
            "  loaded into this process, typically a conda environment's, loaded\n"
            "  by an earlier import (e.g. numpy).",
            "any one of:\n"
            "  - import torch before numpy (and anything else that loads\n"
            "    libstdc++) at the top of your script;\n"
            "  - update the environment's libstdc++:\n"
            "      conda install -c conda-forge 'libstdcxx-ng>=12'\n"
            "  - use a clean venv / uv environment, or a container, instead of\n"
            "    the conda environment.",
        )
    if isinstance(error, MojoLoadError) and "GLIBC_" in text:
        diagnosis = _platform_diagnosis(package, here)
        if diagnosis is not None:
            return diagnosis
    if isinstance(error, MojoCacheError):
        return Diagnosis(
            "cache-not-writable",
            "there is no writable directory to keep the compiled kernels in\n"
            f"  (tried: {', '.join(caches) or 'the default cache directories'}).",
            "point the cache at a directory you can write to, e.g.\n"
            '      export TEAMTOMO_MOJO_CACHE_DIR="$TMPDIR/teamtomo-mojo"\n'
            "  or a directory on your scratch file system.",
        )
    if kind == "gpu" and "Unknown GPU architecture" in text:
        gpu = detect_gpu() if gpu is None else gpu
        return Diagnosis(
            "no-gpu-target",
            "Mojo has no GPU code generation for this GPU:\n"
            f"  {gpu or 'not identified'}.\n"
            "  Modular lists these GPUs as supported by Mojo 1.2:\n"
            f"  {SUPPORTED_GPUS}",
            "run on one of the GPUs above (if yours is listed, check the\n"
            "  driver version), or keep the tensors on the CPU, where the Mojo\n"
            "  CPU kernels still run.",
        )
    if isinstance(error, MojoBuildError) and kind == "gpu":
        if here.system == "Darwin" and re.search(r"(?i)metal", text):
            return Diagnosis(
                "metal-toolchain",
                "the GPU kernels are compiled with Apple's Metal Toolchain, which\n"
                "  failed or is missing. Xcode 26 and newer download it separately.",
                "install it, then run again (the CPU kernels are unaffected):\n"
                "      xcodebuild -downloadComponent MetalToolchain",
            )
        if re.search(r"ptxas", text):
            return Diagnosis(
                "ptxas",
                "the Mojo compiler could not assemble the CUDA kernels (ptxas\n"
                "  failed or was not found), typically with an NVIDIA driver older\n"
                "  than the 580 that Mojo needs.",
                "update the NVIDIA driver to 580 or newer, or point Mojo at the\n"
                "  ptxas of your CUDA toolkit:\n"
                "      export MODULAR_NVPTX_COMPILER_PATH=$(command -v ptxas)",
            )
    if isinstance(error, MojoBuildError):
        requirements = _quoted(_requirements(package))
        clear = (
            "      rm -rf " + " ".join(f"'{c}'" for c in caches)
            if caches
            else "      (the __mojocache__ directories next to the .mojo files)"
        )
        return Diagnosis(
            "build-failed",
            f"the Mojo compiler failed to build the {kind.upper()} kernels.",
            f"1. check that mojo and max match the pins ({requirements}):\n"
            "      pip show mojo max\n"
            f"   and if not:  pip install {requirements}\n"
            "  2. clear the build cache and try again:\n"
            f"{clear}\n"
            f"  3. if it still fails, {issue}.",
        )
    return Diagnosis(
        "unknown",
        f"the Mojo {kind.upper()} kernels failed in an unexpected way:\n"
        f"  {type(error).__name__}: {_last_lines(str(error), 3)}",
        f"{issue}.",
    )


def _last_lines(text: str, lines: int) -> str:
    kept = text.strip().splitlines()[-lines:]
    return "\n  ".join(kept)


def fallback_message(
    package: str,
    kind: Kind,
    error: BaseException,
    *,
    cache_dirs: Iterable[pathlib.Path] = (),
    here: Platform | None = None,
    gpu: str | None = None,
    instead: str = TORCH_BACKEND,
) -> str:
    """The warning for ``package`` running without its ``kind`` kernels.

    ``instead`` names what runs in their place.
    """
    diagnosis = diagnose(
        package, kind, error, cache_dirs=cache_dirs, here=here, gpu=gpu
    )
    return "\n".join(
        [
            "",
            _RULE,
            f"teamtomo: {package} is running WITHOUT its Mojo kernels",
            _RULE,
            f"What: the Mojo {kind.upper()} kernels can't be used in this process, so",
            f"  {package} is using {instead} instead. Results are the",
            "  same, but it can be 10-100x slower and use much more memory.",
            "",
            f"Why: {diagnosis.why}",
            "",
            f"Fix: {diagnosis.fix}",
            "",
            f"Silence this warning:  export {QUIET_ENV}=1",
            f"Error instead of falling back:  export {STRICT_ENV}=1",
            "Underlying error: "
            f"{type(error).__name__}: {_last_lines(_error_text(error), 8)}",
            _RULE,
        ]
    )


# ---------------------------------------------------------------------------
# warning, once
# ---------------------------------------------------------------------------

_lock = threading.Lock()
# (package, kind or reason, process) that have been warned about
_warned: set[tuple[str, str, int]] = set()


def _user_stacklevel() -> int:
    """The ``stacklevel`` (for a ``warnings.warn`` here) of the user's code.

    That is the first frame outside this package and the package that called
    it (e.g. ``torch_fourier_slice``), however deep its call chain.
    """
    skip = {__name__.split(".")[0]}
    frame = sys._getframe(2)  # the caller of report_*
    level = 2
    while frame is not None:
        module = str(frame.f_globals.get("__name__", "")).split(".")[0]
        if module not in skip:
            if len(skip) == 2:
                return level
            skip.add(module)  # the package reporting the fallback
        frame = frame.f_back  # type: ignore[assignment]
        level += 1
    return 1


def _first_time(package: str, key: str) -> bool:
    entry = (package, key, os.getpid())
    with _lock:
        if entry in _warned:
            return False
        _warned.add(entry)
        return True


def report_fallback(
    package: str,
    kind: Kind,
    error: BaseException,
    *,
    cache_dirs: Iterable[pathlib.Path] = (),
    stacklevel: int | None = None,
    instead: str = TORCH_BACKEND,
) -> None:
    """Report that ``package`` falls back to torch because of ``error``.

    Warns a `MojoFallbackWarning` (see `fallback_message`) once
    per process, ``package`` and ``kind``; nothing with ``TEAMTOMO_MOJO_QUIET``
    set. With ``TEAMTOMO_MOJO_STRICT`` set raises `MojoFallbackError`
    instead, every time. ``stacklevel`` counts from the caller, as for
    `warnings.warn`; by default the warning points at the first frame
    outside teamtomo-mojo-utils and the calling package: the user's call.
    ``instead`` names what runs in place of the kernels.

    Parameters
    ----------
    package : str
        Distribution name of the package, e.g. ``"torch-fourier-slice"``.
    kind : {"cpu", "gpu"}
        Which kernels failed.
    error : BaseException
        Why they can't be used; the message names its cause and a fix.
    cache_dirs : Iterable[pathlib.Path]
        Build cache directories of the kernels, listed in the message so they
        can be cleared.
    stacklevel : int | None
        Frame the warning points at, counted from the caller; by default the
        user's call.
    instead : str
        What runs in place of the kernels.

    Raises
    ------
    MojoFallbackError
        With ``TEAMTOMO_MOJO_STRICT`` set.
    """
    if strict():
        raise MojoFallbackError(
            fallback_message(
                package, kind, error, cache_dirs=cache_dirs, instead=instead
            )
        ) from error
    if quiet() or not _first_time(package, f"kernels:{kind}"):
        return
    warnings.warn(
        fallback_message(package, kind, error, cache_dirs=cache_dirs, instead=instead),
        MojoFallbackWarning,
        stacklevel=_user_stacklevel() if stacklevel is None else stacklevel + 1,
    )


def slow_call_message(package: str, reason: str, fix: str) -> str:
    """The warning for one call of ``package`` that runs on torch."""
    return (
        f"teamtomo: {package} ran a call on its slower pure-torch backend, "
        f"because {reason}. {fix}\n"
        "This warning is shown once per process for this reason. Silence it: "
        f"export {QUIET_ENV}=1. Error instead: export {STRICT_ENV}=1."
    )


def report_slow_call(
    package: str, key: str, reason: str, fix: str, *, stacklevel: int | None = None
) -> None:
    """Report a call that the Mojo kernels can't serve, so torch runs it.

    For the real performance cliffs only: an input the kernels don't take but
    the caller could change (``fix`` says how), or a mode they don't support.
    Warns once per process, ``package`` and ``key`` (the kind of reason);
    nothing with ``TEAMTOMO_MOJO_QUIET`` set; raises `MojoFallbackError`
    with ``TEAMTOMO_MOJO_STRICT`` set. ``stacklevel`` as for
    `report_fallback`.

    Parameters
    ----------
    package : str
        Distribution name of the package, e.g. ``"torch-fourier-slice"``.
    key : str
        Kind of reason, so each is warned about once per process.
    reason : str
        Why the kernels can't serve the call, completing "because ...".
    fix : str
        How the caller can avoid the slow path.
    stacklevel : int | None
        Frame the warning points at, counted from the caller; by default the
        user's call.

    Raises
    ------
    MojoFallbackError
        With ``TEAMTOMO_MOJO_STRICT`` set.
    """
    if strict():
        raise MojoFallbackError(slow_call_message(package, reason, fix))
    if quiet() or not _first_time(package, f"call:{key}"):
        return
    warnings.warn(
        slow_call_message(package, reason, fix),
        MojoSlowCallWarning,
        stacklevel=_user_stacklevel() if stacklevel is None else stacklevel + 1,
    )


__all__ = [
    "QUIET_ENV",
    "STRICT_ENV",
    "SUPPORTED_GPUS",
    "Diagnosis",
    "MojoFallbackError",
    "MojoFallbackWarning",
    "MojoSlowCallWarning",
    "Platform",
    "detect_gpu",
    "detect_platform",
    "diagnose",
    "fallback_message",
    "report_fallback",
    "report_slow_call",
    "slow_call_message",
]
