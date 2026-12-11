"""The shared Mojo ``DeviceSession``, built into two extension modules.

Built with the real compiler, so these need ``mojo`` (and a few seconds per
module on the first run; the builds are cached). The modules are loaded in a
child process: when two modules bind the same Mojo type, the Mojo runtime
aborts the process that imports the second.
"""

import subprocess
import sys
import textwrap

import pytest

from teamtomo_mojo_utils import MojoNotInstalledError, build

ROOT_FILE = """
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from teamtomo_device_session import DeviceSession as _DeviceSession

comptime DeviceSession = _DeviceSession["{name}"]


def device_id(session_obj: PythonObject) raises -> PythonObject:
    return PythonObject(session_obj.downcast_value_ptr[DeviceSession]()[].device_id)


@export
def PyInit_{name}() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("{name}")
        _ = m.add_type[DeviceSession]("DeviceSession").def_py_init[
            DeviceSession.py_init
        ]()
        m.def_function[device_id]("device_id")
        return m.finalize()
    except e:
        abort(String("failed to create {name}: ", e))
"""


def _mojo_gpu_target():
    """Whether mojo is installed and targets a GPU on this machine.

    ``DeviceSession`` holds a ``DeviceContext``, and Mojo refuses to compile GPU
    code when the build machine has no accelerator ("Unknown GPU architecture
    detected"), e.g. on CPU-only CI runners.
    """
    try:
        return "--target-accelerator" in build.effective_target()
    except MojoNotInstalledError:
        return False


@pytest.mark.skipif(not _mojo_gpu_target(), reason="needs mojo and a GPU it can target")
def test_two_packages_bind_their_own_device_session_in_one_process(tmp_path):
    for name in ("pkg_a_gpu", "pkg_b_gpu"):
        source_dir = tmp_path / name
        source_dir.mkdir()
        (source_dir / f"{name}.mojo").write_text(ROOT_FILE.format(name=name))
    code = textwrap.dedent(
        f"""
        import pathlib
        from teamtomo_mojo_utils import MOJO_INCLUDE_DIR, load_extension

        root = pathlib.Path({str(tmp_path)!r})
        a = load_extension("pkg_a_gpu", root / "pkg_a_gpu", [MOJO_INCLUDE_DIR])
        b = load_extension("pkg_b_gpu", root / "pkg_b_gpu", [MOJO_INCLUDE_DIR])
        print(a.DeviceSession is not b.DeviceSession)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True"], result.stdout
