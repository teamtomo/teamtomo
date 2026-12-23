# teamtomo-mojo-utils

Support code shared by the TeamTomo packages with [Mojo](https://www.modular.com/mojo)
kernels: [torch-fourier-slice](../../primitives/torch-fourier-slice),
[torch-image-interpolation](../../primitives/torch-image-interpolation),
[eerfile](../../io/eerfile) and [starfile](../../io/starfile).

It is installed with them on every platform, and brings `mojo` only where it
has wheels (Linux with glibc 2.34 or newer, Apple Silicon macOS 15 or newer);
packages with GPU kernels depend on `max` and torch themselves. Elsewhere those
packages run their fallback, and say so. Its API is
internal to them and may change between their releases.

## When a package runs without its Mojo kernels

The `auto` backend of each package falls back to its pure-torch backend when
the Mojo kernels can't be used, so that every function keeps working. Because
that can be 10-100x slower, it warns a `MojoFallbackWarning` once per process,
package and kind of kernels (CPU / GPU), on every platform, Windows and Intel
macOS included. The warning names the root cause and a fix that works on the
platform, for example:

| Cause | Fix the warning gives |
| --- | --- |
| Linux with glibc older than 2.34 (Rocky / RHEL / CentOS 8) | a container: `apptainer exec --nv docker://gcc:13`, or `docker run --gpus all -it gcc:13` / `python:3.12-bookworm` |
| Windows | WSL2 with Ubuntu 22.04 or newer (NVIDIA driver on the Windows host) |
| Intel macOS | none natively; a Linux x86_64 container gives the CPU kernels only |
| x86_64 Python under Rosetta on Apple silicon | a native arm64 Python |
| macOS older than 15 | update macOS |
| supported platform, `mojo` / `max` missing | `pip install 'mojo==1.3.0' 'max>=26.8.0'` |
| no Metal Toolchain (Xcode 26+) | `xcodebuild -downloadComponent MetalToolchain` |
| `ptxas` failed (NVIDIA driver older than 580) | update the driver, or `MODULAR_NVPTX_COMPILER_PATH` |
| the compiler failed | check the versions, clear the build cache (the warning prints it), retry, then open an issue |
| no Mojo GPU target for the GPU ("Unknown GPU architecture") | a supported GPU (the warning lists them), or CPU tensors |
| libstdc++ / CXXABI too old (conda) | import torch before numpy, `conda install -c conda-forge 'libstdcxx-ng>=12'`, or a clean environment |
| a process forked after the kernels loaded | the `spawn` or `forkserver` start method |
| no writable build cache | `export TEAMTOMO_MOJO_CACHE_DIR=...` |

Single calls the kernels can't serve but the caller could change (a `float64`
input, a `torch.func` transform, `torch.use_deterministic_algorithms` on a GPU,
...) warn a `MojoSlowCallWarning` (a `MojoFallbackWarning`), once per process
and reason. Two environment variables change all of this:

```bash
export TEAMTOMO_MOJO_QUIET=1   # no fallback warnings
export TEAMTOMO_MOJO_STRICT=1  # raise MojoFallbackError instead of falling back
```

A package's `backend="mojo"` setting raises for that package alone; `"auto"`,
the default, always falls back.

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
  `DeviceSession` per GPU.
- `teamtomo_mojo_utils.fallback`: `report_fallback(package, kind, error)`
  classifies why a package's kernels can't be used (platform, glibc version,
  installation, compiler, GPU, process) and warns (or raises) as above;
  `report_slow_call(package, key, reason, fix)` does so for single calls.
  `KernelLoader.report_fallback` calls it with the package's build cache.
- `teamtomo_mojo_utils.gpu`: hands torch GPU tensors to the Mojo GPU kernels in
  place. Raw device addresses (CUDA, and Metal's `gpuAddress`), torch's current
  CUDA stream (the default stream as `CU_STREAM_LEGACY`), and keeping Metal heaps
  resident and torch's MPS queue flushed before a launch.
- `teamtomo_mojo_utils.strided`: `strided_arg(t)` describes a tensor as it lies
  in memory (address with the storage offset, shape, strides in scalars; complex
  as interleaved pairs with doubled strides) so that a kernel reads a
  transposed, sliced, stepped, expanded or channels-last input in place,
  without the `contiguous()` copy. `resolved(t)` applies lazy conjugate /
  negative bits, which a raw-memory reader can't see.
- `teamtomo_mojo_utils.testing`: `MojoDevices`, pytest skip marks for the kernel
  tests on each device.
- `mojo/teamtomo_device_session.mojo`: `DeviceSession`, the per-device
  `DeviceContext` (and cached CUDA stream) every GPU entry point launches
  through. A package builds its GPU module with this directory
  (`teamtomo_mojo_utils.MOJO_INCLUDE_DIR`) on the include path and imports it
  with `from teamtomo_device_session import DeviceSession`.
- `mojo/teamtomo_pointer.mojo`: `pointer_at`, the pointer to a buffer handed
  over from Python as a raw address. A tensor without elements has address
  0, which Mojo refuses to build a pointer from.
- `mojo/teamtomo_spline.mojo`: cubic spline grids with torch-cubic-spline-grids'
  semantics (the data are the control points, no prefilter, linear
  extrapolation past the ends), point by point. The B-spline and Catmull-Rom
  bases, per-axis tap weights with the edge padding folded in
  (`axis_weights`), the tensor-product contraction (`contract`), its adjoint
  (`scatter`), and the cubic of one knot interval (`interval_polynomial`) for
  points that share it. torch-image-interpolation's `apply_deformation_field`
  uses it.
- `mojo/teamtomo_cubic.mojo`: Keys cubic convolution weights, with the
  coefficient `a` a compile-time parameter: the kernel at an offset and its
  derivative (`keys_weight`, `keys_weight_derivative`), and the weights of the
  4 taps around a point as branch-free cubics (`keys_taps`,
  `keys_taps_derivative`). torch-fourier-slice uses `a = -0.5` (Catmull-Rom),
  torch-image-interpolation `a = -0.75` (torch's bicubic).
- `mojo/teamtomo_strided.mojo`: `StridedTensor[dtype, rank]`, the Mojo side of
  `strided_arg`: a pointer with runtime shape and strides, `DevicePassable` (a
  kernel argument on CPU, CUDA and Metal), with `offset(i0, i1, ...)`, `load` and
  `store`. Rebuilt in an entry point with `StridedTensor[...].from_python(arg)`, or
  from the address alone with `.contiguous(ptr, *extents)`, which a small launch
  should use for contiguous tensors: describing one costs host time.

## Development

Run its tests from the repository root:

```bash
uv run pytest packages/utils/teamtomo-mojo-utils
```

Changes here affect both packages: run their test suites too.
