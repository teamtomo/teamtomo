"""Tests for building, caching and loading the Mojo extension.

The compiler is faked, so these run on any machine, with or without Mojo.
"""

import ctypes
import os
import pathlib
import subprocess
import sys
import time

import pytest

from teamtomo_mojo_utils import build

TARGET = "--target-cpu znver4\n--target-accelerator nvidia:sm_89\n"


@pytest.fixture
def sources(tmp_path):
    """A Mojo source directory with a root file and a helper."""
    source_dir = tmp_path / "pkg" / "_mojo"
    source_dir.mkdir(parents=True)
    (source_dir / "kernels.mojo").write_text("def main(): pass\n")
    (source_dir / "_helper.mojo").write_text("def helper(): pass\n")
    return source_dir


@pytest.fixture
def fake_compiler(monkeypatch):
    """Replace the mojo compiler: record the builds, write a file per build."""
    builds = []

    def run_mojo(args):
        if args == ["build", "--print-effective-target"]:
            return subprocess.CompletedProcess(args, 0, stdout=TARGET.encode())
        assert args[0] == "build" and args[2:4] == ["--emit", "shared-lib"]
        output = pathlib.Path(args[args.index("-o") + 1])
        builds.append(output)
        output.write_bytes(b"compiled")
        return subprocess.CompletedProcess(args, 0, stdout=b"")

    monkeypatch.setattr(build, "_run_mojo", run_mojo)
    monkeypatch.delenv(build.CACHE_DIR_ENV, raising=False)
    return builds


# ---------------------------------------------------------------------------
# cache key
# ---------------------------------------------------------------------------


def test_key_changes_with_any_mojo_source(sources):
    key = build.build_key(sources, TARGET)
    assert key == build.build_key(sources, TARGET)

    (sources / "_helper.mojo").write_text("def helper(): return 1\n")
    assert build.build_key(sources, TARGET) != key


def test_key_changes_with_the_build_target(sources):
    """A build is for one CPU model and one GPU architecture: an environment
    shared between machines must not serve one machine's build to another."""
    other_cpu = TARGET.replace("znver4", "skylake")
    no_gpu = TARGET.replace("--target-accelerator nvidia:sm_89\n", "")

    keys = {build.build_key(sources, t) for t in (TARGET, other_cpu, no_gpu)}
    assert len(keys) == 3


def test_key_changes_with_toolchain_python_and_environment(sources, monkeypatch):
    key = build.build_key(sources, TARGET)

    with monkeypatch.context() as patch:
        patch.setattr(build, "_distribution_version", lambda name: "9.9.9")
        assert build.build_key(sources, TARGET) != key
    with monkeypatch.context() as patch:
        patch.setattr(sys.implementation, "cache_tag", "cpython-399")
        assert build.build_key(sources, TARGET) != key
    with monkeypatch.context() as patch:
        # a build links the Mojo runtime by its path in the environment
        patch.setattr(build, "_toolchain_root", lambda: "/other/venv/modular")
        assert build.build_key(sources, TARGET) != key
    assert build.build_key(sources, TARGET) == key


def test_key_changes_with_the_include_dirs_sources(sources, tmp_path):
    """A build compiles the Mojo modules it imports from an include directory
    (e.g. the shared DeviceSession) into itself: editing one must rebuild."""
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "shared.mojo").write_text("struct Shared: pass\n")
    key = build.build_key(sources, TARGET, [shared])
    assert key == build.build_key(sources, TARGET, [shared])
    assert key != build.build_key(sources, TARGET)

    (shared / "shared.mojo").write_text("struct Shared:\n    var x: Int\n")
    assert build.build_key(sources, TARGET, [shared]) != key


def test_key_changes_with_a_linked_package(sources, tmp_path):
    package = tmp_path / "elsewhere"
    package.mkdir()
    (package / "__init__.mojo").write_text("comptime X = 1\n")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "package").symlink_to(package, target_is_directory=True)
    key = build.build_key(sources, TARGET, [shared])
    (package / "__init__.mojo").write_text("comptime X = 2\n")
    assert build.build_key(sources, TARGET, [shared]) != key


def test_the_shared_mojo_sources_are_in_the_key(sources):
    key = build.build_key(sources, TARGET, [build.MOJO_INCLUDE_DIR])
    assert (build.MOJO_INCLUDE_DIR / "teamtomo_device_session.mojo").is_file()
    assert key != build.build_key(sources, TARGET)


# ---------------------------------------------------------------------------
# cache location and the build
# ---------------------------------------------------------------------------


def test_builds_next_to_the_sources_once(sources, fake_compiler):
    library = build._cached_or_built_library("kernels", sources)

    assert library.parent == sources / "__mojocache__"
    assert library.name == f"kernels.{build.build_key(sources, TARGET)}.so"
    assert library.read_bytes() == b"compiled"
    assert len(fake_compiler) == 1

    assert build._cached_or_built_library("kernels", sources) == library
    assert len(fake_compiler) == 1  # cached: not built again


def test_build_is_written_to_a_temporary_file_then_moved(sources, fake_compiler):
    """Another process must never see a partially written library."""
    library = build._cached_or_built_library("kernels", sources)

    (written,) = fake_compiler
    assert written != library
    assert written.parent == library.parent  # same file system: atomic rename
    assert not written.exists()
    assert sorted(path.name for path in library.parent.iterdir()) == [library.name]


def test_failed_build_leaves_nothing_behind(sources, fake_compiler, monkeypatch):
    def failing(args):
        if args == ["build", "--print-effective-target"]:
            return subprocess.CompletedProcess(args, 0, stdout=TARGET.encode())
        pathlib.Path(args[args.index("-o") + 1]).write_bytes(b"half a libr")
        raise subprocess.CalledProcessError(1, args, stderr=b"error: no such type\n")

    monkeypatch.setattr(build, "_run_mojo", failing)

    with pytest.raises(build.MojoBuildError, match="no such type"):
        build._cached_or_built_library("kernels", sources)
    assert list((sources / "__mojocache__").iterdir()) == []


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs permissions")
def test_read_only_sources_use_the_user_cache(
    sources, fake_compiler, monkeypatch, tmp_path
):
    """As in a system-wide site-packages."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    sources.chmod(0o555)
    try:
        library = build._cached_or_built_library("kernels", sources)
    finally:
        sources.chmod(0o755)

    assert library.parent == tmp_path / "xdg" / "teamtomo-mojo" / "kernels"
    assert library.read_bytes() == b"compiled"


def test_cache_directory_can_be_set(sources, fake_compiler, monkeypatch, tmp_path):
    monkeypatch.setenv(build.CACHE_DIR_ENV, str(tmp_path / "elsewhere"))

    library = build._cached_or_built_library("kernels", sources)

    assert library.parent == tmp_path / "elsewhere" / "kernels"
    assert not (sources / "__mojocache__").exists()


def test_other_builds_are_kept_until_unused_for_a_month(sources, fake_compiler):
    """Builds for other machines sharing the cache are not deleted, as the
    Mojo import hook did; ones nothing has loaded for a month are."""
    cache = sources / "__mojocache__"
    cache.mkdir()
    recent = cache / "kernels.0000000000000001.so"
    stale = cache / "kernels.0000000000000002.so"
    other_module = cache / "other.0000000000000003.so"
    for path in (recent, stale, other_module):
        path.write_bytes(b"x")
    long_ago = time.time() - 60 * 24 * 3600
    os.utime(stale, (long_ago, long_ago))
    os.utime(other_module, (long_ago, long_ago))

    library = build._cached_or_built_library("kernels", sources)

    assert sorted(path.name for path in cache.iterdir()) == sorted(
        [recent.name, other_module.name, library.name]
    )


def test_missing_mojo_package_is_its_own_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "mojo.run", None)  # the import fails

    with pytest.raises(build.MojoNotInstalledError, match="mojo and max"):
        build.effective_target()


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def _c_getenv(name):
    libc = ctypes.CDLL(None)
    libc.getenv.restype = ctypes.c_char_p
    value = libc.getenv(name.encode())
    return None if value is None else value.decode()


@pytest.mark.skipif(os.name == "nt", reason="POSIX setenv")
def test_environment_the_mojo_runtime_overwrites_is_put_back(monkeypatch):
    """The runtime sets these with the C setenv when it is loaded, and every
    child Python process would inherit them."""
    libc = ctypes.CDLL(None)
    monkeypatch.delenv("PYTHONEXECUTABLE", raising=False)
    monkeypatch.setenv("PYTHONPATH", "/the/users/own/path")

    with build._preserved_environment():
        # what loading the Mojo runtime does, behind os.environ's back
        libc.setenv(b"PYTHONEXECUTABLE", b"/some/other/bin/python3", 1)
        libc.setenv(b"PYTHONPATH", b":", 1)

    assert _c_getenv("PYTHONEXECUTABLE") is None
    assert _c_getenv("PYTHONPATH") == "/the/users/own/path"


def test_unloadable_library_names_the_library_and_the_cause(tmp_path):
    library = tmp_path / "kernels.0123456789abcdef.so"
    library.write_bytes(b"not a shared library")

    with pytest.raises(build.MojoLoadError) as raised:
        build._load("kernels", library)
    assert str(library) in str(raised.value)
    assert isinstance(raised.value.__cause__, ImportError)


def test_old_libstdcxx_failure_says_what_to_do():
    """What `import numpy` before the kernels gives on a conda Python whose
    libstdc++ is older than the Mojo runtime needs."""
    error = ImportError(
        "/opt/conda/lib/libstdc++.so.6: version `GLIBCXX_3.4.30' not found "
        "(required by .../modular/lib/libKGENCompilerRTShared.so)"
    )

    hint = build._load_failure_hint(error)

    assert "libstdc++" in hint and "torch before numpy" in hint
    assert build._load_failure_hint(ImportError("something else")) == ""


def test_include_dirs_are_passed_to_the_compiler(sources, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "shared.mojo").write_text("struct Shared: pass\n")
    commands = []

    def run_mojo(args):
        if args == ["build", "--print-effective-target"]:
            return subprocess.CompletedProcess(args, 0, stdout=TARGET.encode())
        commands.append(args)
        pathlib.Path(args[args.index("-o") + 1]).write_bytes(b"compiled")
        return subprocess.CompletedProcess(args, 0, stdout=b"")

    monkeypatch.setattr(build, "_run_mojo", run_mojo)
    monkeypatch.delenv(build.CACHE_DIR_ENV, raising=False)

    library = build._cached_or_built_library("kernels", sources, (shared,))

    ((*_, flag, path),) = commands
    assert (flag, path) == ("-I", str(shared))
    assert library.name == f"kernels.{build.build_key(sources, TARGET, [shared])}.so"
