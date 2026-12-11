# teamtomo-mojo-utils

Support code shared by the TeamTomo packages with [Mojo](https://www.modular.com/mojo)
kernels: [torch-fourier-slice](../../primitives/torch-fourier-slice) and
[torch-image-interpolation](../../primitives/torch-image-interpolation).

It is installed with them on the platforms with `mojo` / `max` wheels (Linux
with glibc 2.34 or newer, Apple Silicon macOS). Elsewhere neither it nor Mojo is
installed, and those packages run their torch backend. Its API is internal to
them and may change between their releases.

## Contents

- `teamtomo_mojo_utils.build`: `load_extension(name, source_dir, include_dirs)`
  compiles `source_dir/<name>.mojo` to a Python extension module with
  `mojo build`, caches the build and loads it. It replaces `mojo.importer`:
  - **Cache key.** Everything a build depends on: the `.mojo` sources (those of
    the include directories too), the Mojo and MAX versions, the Python
    environment and the compiler's build target (the CPU model with its
    features and the GPU architecture). Editing any of those `.mojo` files
    rebuilds.
  - **Where.** `__mojocache__/` next to the sources, or the user cache
    (`$XDG_CACHE_HOME` or `~/.cache`, under `teamtomo-mojo/`) when they are
    read-only. `TEAMTOMO_MOJO_CACHE_DIR` replaces both.
  - **Atomic.** A build is written to a temporary file and renamed into place,
    so a concurrent process never loads a partial library.
  - **Environment.** The variables the Mojo runtime overwrites when it loads
    (`PYTHONEXECUTABLE`, `PYTHONPATH`) are put back, and a libstdc++ or glibc
    too old for it gets a hint in the error.
- `teamtomo_mojo_utils.loader`: `KernelLoader`, a package's CPU and GPU kernel
  modules. Each is built and loaded on first use; when it can't be, the reason
  is kept, so that the package falls back to torch. Kernels loaded before a
  `fork()` are reported unusable in the child (`MojoForkedError`). One
  `DeviceSession` per GPU, and a fallback warning issued once per process.
- `teamtomo_mojo_utils.gpu`: hands torch GPU tensors to the Mojo GPU kernels in
  place. Raw device addresses (CUDA, and Metal's `gpuAddress`), torch's current
  CUDA stream (the default stream as `CU_STREAM_LEGACY`), and keeping Metal heaps
  resident and torch's MPS queue flushed before a launch.
- `teamtomo_mojo_utils.testing`: `MojoDevices`, pytest skip marks for the kernel
  tests on each device.
- `mojo/teamtomo_device_session.mojo`: `DeviceSession`, the per-device
  `DeviceContext` (and cached CUDA stream) every GPU entry point launches
  through. A package builds its GPU module with this directory
  (`teamtomo_mojo_utils.MOJO_INCLUDE_DIR`) on the include path and imports it
  with `from teamtomo_device_session import DeviceSession`.

## Development

Run its tests from the repository root:

```bash
uv run pytest packages/utils/teamtomo-mojo-utils
```

Changes here affect both packages: run their test suites too.
