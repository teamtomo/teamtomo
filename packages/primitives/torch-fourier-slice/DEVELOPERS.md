# torch-fourier-slice: developer notes

How the Mojo kernels are built, cached, loaded and launched. For what the kernels
compute and how the code is laid out, see
[`src/torch_fourier_slice/README.md`](src/torch_fourier_slice/README.md). For
testing the kernels on a GPU, see the repository's
[CONTRIBUTING guide](../../../CONTRIBUTING.md).

## Building and caching the kernels

The kernels are two extension modules: `fourier_slice_cpu` and
`fourier_slice_gpu`. The build, the cache and the loading are shared with
torch-image-interpolation, in
[teamtomo-mojo-utils](../../utils/teamtomo-mojo-utils) (installed with this
package where `mojo` is): `teamtomo_mojo_utils.build` runs `mojo build --emit
shared-lib` on one the first time a function needs it, caches the shared library
and loads it as a Python extension module, and `_backend/_loader.py` holds this
package's `KernelLoader`. They are built separately, so that a broken GPU
compiler leaves the CPU kernels usable, and a machine that never puts a tensor on
a GPU never builds the GPU module.

The GPU module imports `DeviceSession` from teamtomo-mojo-utils' Mojo sources
(`teamtomo_device_session.mojo`), which the build puts on the include path
(`mojo build -I`). Editors and `mojo` commands run by hand need that directory
too: `-I $(python -c "import teamtomo_mojo_utils; print(teamtomo_mojo_utils.MOJO_INCLUDE_DIR)")`.

- **Where.** `_mojo/__mojocache__/` next to the sources (gitignored), or the user
  cache (`$XDG_CACHE_HOME` or `~/.cache`, under `teamtomo-mojo/`) when the
  package directory is read-only. `TEAMTOMO_MOJO_CACHE_DIR` replaces both.
- **Cache key.** Everything a build depends on: every `.mojo` source (the shared
  ones in teamtomo-mojo-utils too), the Mojo and
  MAX versions, the Python environment (a build links the Mojo runtime by its
  path there) and the compiler's build target, i.e. the CPU model with its
  features and the GPU architecture. Machines sharing one environment, e.g. on a
  cluster file system, each get their own build. Editing any `.mojo` file
  changes the key, so the next use rebuilds.
- **Concurrent first uses.** A build is written to a temporary file and renamed
  into place, so another process can't load a partial library.
- **Cleanup.** Builds nothing has loaded for a month are removed. The cache
  directory is always safe to delete.
- **CUDA.** If the build can't find the PTX assembler, point Mojo at one:
  `export MODULAR_NVPTX_COMPILER_PATH=$(command -v ptxas)`.
- **Metal.** Since Xcode 26 the Metal Toolchain is a separate download
  (`xcodebuild -downloadComponent MetalToolchain`). Without it every Metal build
  fails, and calls on `mps` fall back to the reference backend. The CPU kernels are
  a separate build and still run.

## What the Mojo runtime does to its host process

- Loading it sets `PYTHONEXECUTABLE` and `PYTHONPATH` in the C environment (to
  the first `python3` on `PATH`), which child processes inherit. The loader puts
  both back.
- Its worker threads don't survive `fork()`. A process forked after the kernels
  were loaded would hang in its first kernel call, so the loader reports the
  kernels as unavailable there and the reference backend runs. Loading on first use,
  not at import, keeps workers forked from a parent that only imported the
  package on the kernels.

## GPU launches

`teamtomo_mojo_utils.gpu` (re-exported by `_backend/_device.py`) prepares each
launch:

- **Metal heap residency.** macOS evicts idle GPU heaps after about a second,
  and Mojo doesn't declare foreign (torch-owned) buffers to its command
  encoder, so a kernel pointing at an evicted heap silently reads zeros.
  A Metal residency set holds the heaps of recent launches in place, and lets
  them go a few seconds after the last launch that used them. Before macOS 15,
  `revive_heaps()` touches each tensor with a tiny torch op right before
  dispatch instead, which does not cover a kernel that starts late.
- **One `DeviceContext` per device.** A cached `DeviceSession` per GPU index
  holds that device's `DeviceContext`, and a launch uses the one of the device
  its tensors are on: the raw addresses and the stream handle are only valid in
  that device's context. Constructing a context per call leaks the underlying
  Metal command queue and crashes long loops after ~1000 steps.
- **CUDA streams.** A launch is enqueued on torch's current stream, so it is
  ordered with the surrounding torch ops without any synchronisation and returns
  before the kernel has run. torch reports its default stream as 0, which is
  passed as the driver's `CU_STREAM_LEGACY` alias (`0x1`): the entry points
  read 0 as "Metal: use the context's own stream and synchronise".
- **AMD GPUs.** ROCm builds of torch report AMD GPUs as `cuda` devices, so they
  take the CUDA path. This is untested on AMD hardware, including whether HIP
  accepts the `0x1` default-stream alias.
- **Other device types** (`xpu`, `meta`, ...) never reach the kernels: `auto`
  runs the reference backend, and `mojo` raises.
