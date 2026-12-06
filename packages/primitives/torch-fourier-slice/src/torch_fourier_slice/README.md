# `torch_fourier_slice` — the Mojo kernels

Fourier-space **extraction** (3D→2D central-slice) and **insertion** (2D→3D
adjoint) for cryo-EM/ET, with the compute kernels written in
[Mojo](https://www.modular.com/mojo) and called from PyTorch. Until 0.7.0 they
were `torch_fourier_slice.experimental`, beside a torch implementation that is now
kept as a test oracle (`tests/_classic`, "the classic functions" below).

This README is written for a **PyTorch/Python programmer with some interest in
HPC** who has not written GPU kernels before. It explains what the backend does,
how the CPU and GPU paths relate, how data crosses the Python↔Mojo boundary, and
why shipping *Mojo source that compiles on first use* beats shipping per-platform
CUDA/Metal binaries.

---

## 1. The one idea to take away

There is **one numeric core** — the Fourier-slice math — written once, in Mojo.
It runs in three places from that single source:

```
                         ┌───────────────────────────┐
                         │  per-pixel numeric core    │   _slice_3d / _gather /
                         │  (Mojo, written ONCE)      │   _scatter / _slice_3d_grad
                         └────────────┬──────────────┘
             ┌────────────────────────┼─
             ▼                        ▼            
   CPU: threads share the    GPU (CUDA/AMD/Apple Silicon): one thread
   poses (`parallelize`)     per rfft pixel        
             │                        │            
   reads host memory         reads torch DEVICE memory in place (zero-copy)
```

You do **not** maintain a `.cpp`, `.cu` file *and* a `.metal` file *and* a CPU fallback.
You maintain the math once; Mojo lowers it to CPU SIMD, NVIDIA PTX, and Apple
Metal from the same code. That is the whole pitch, and §8 explains why it matters
for distribution.

---

## 2. Quick start

The backend **follows the input tensor's device**. 
A CPU tensor runs the CPU kernel; an `mps`/`cuda` tensor runs the GPU
kernel; the output comes back on the input's device.

There are two layers. Reach for the **real-space** one unless you have a reason
not to — it handles padding, the FFTs and the gridding correction (§7) for you.
Like the classic `project_3d_to_2d`, it subtracts the volume's edge mean before
padding and adds that constant's projection back afterwards, so a non-zero
background doesn't ring against the padding:

```python
import torch
from torch_fourier_slice import (
    project_3d_to_2d, backproject_2d_to_3d, mojo_kernels_available,
)

assert mojo_kernels_available()          # False if the `mojo` package is missing

volume = ...                             # real (d, d, d), any side
rotations = ...                          # (bp, 3, 3) xyz rotations of the volume

images = project_3d_to_2d(volume, rotations)               # CPU  -> CPU kernel
images = project_3d_to_2d(volume.to("cuda"), rotations)    # CUDA -> GPU kernel
recon  = backproject_2d_to_3d(images, rotations)           # the adjoint, real out

# everything is differentiable (see §11):
volume.requires_grad_(True)
loss = (project_3d_to_2d(volume, rotations) - target).pow(2).sum()
loss.backward()                          # volume.grad populated
```

The **Fourier** layer is the same operators with the transforms left to you —
rfft in, rfft out, DC at the origin. Use it when you are already working in
Fourier space and don't want a round trip per call:

```python
from torch_fourier_slice import extract_central_slices_rfft_3d

volume_rfft = torch.fft.rfftn(torch.fft.ifftshift(volume, dim=(-3, -2, -1)),
                              dim=(-3, -2, -1))
# the rfft layer takes the passive rotation: transpose to match project_3d_to_2d
slices = extract_central_slices_rfft_3d(volume_rfft.contiguous(), rotations.mT)
```

The array sizes set the sampling. A slice or line and the volume or image it is
cut from or inserted into share a pixel size, so frequency index `k` of a side-`m`
slice sits at `k * n / m` in a side-`n` volume: a volume padded to twice the
slices' side is sampled twofold oversampled. Extraction takes the size of what it
cuts as `output_shape` (`output_length` for lines; the array's side by default).
Insertion takes the real-space shape of what it builds as `volume_shape`
(`image_shape` for 2D lines), as the classic `insert_central_slices_rfft_3d` did,
and always returns `(data, weights)`. Without `weights` every input sample
weighs one, so the weights are the sampling density:

```python
from torch_fourier_slice import insert_central_slices_rfft_3d

volume_rfft, density = insert_central_slices_rfft_3d(slices, (d, d, d), rotations.mT)
```

Sides can be even or odd, as in the classic functions; the real-space functions
take arrays centred on index `n // 2` either way. A line of length `2m` and one of
`2m + 1` have the same rfft width, so a line insertion takes the lines' length as
`line_length` (even by default, as `torch.fft.irfft` assumes).

Every function's frequency cutoff `fftfreq_max` (cycles/pixel of the slice or
line) defaults to `0.5`, the Nyquist circle. `None` keeps every frequency, a
slice's corners included, as the classic functions did by default. A line has
no corners, so `None` and `0.5` give the same lines.

An anisotropic magnification `A` (real space, 2 x 2, yx), passed as
`transform_matrix` to the slice functions and the real-space ones, is applied
inside the kernels: each slice pixel at frequency `k` samples `(A^-1)^T k` before
the Ewald offset and the rotation, its value scaled by `1 / |det A|`. That costs
no second interpolation, and the insertion and every gradient kernel apply the
same map. The extraction (and so `project_3d_to_2d`) is differentiable w.r.t. the
matrix (§11); the insertion and `backproject_2d_to_3d` are not, and raise for a
matrix that requires grad.

Interpolation: `interpolation="linear"` (trilinear, default) or `"cubic"`
(tricubic Catmull-Rom) — selected at **compile time** per call (§6). The
real-space layer's gridding correction follows this choice (§7).

---

## 3. What extraction and insertion mean here (30 seconds of theory)

By the **Fourier-slice theorem**, a 2D projection image of a 3D volume equals a
central planar slice through the volume's 3D Fourier transform, oriented by the
projection direction. So:

- **Extraction:** for each 2D output pixel, rotate its frequency
  coordinate into the volume, **sample+interpolate** the 3D rfft volume there,
  apply any shift phase. This is a **gather** (each output reads a few inputs).
- **Insertion:** for each 2D input pixel, rotate into the volume and
  **splat+accumulate** its value into the nearby voxels. This is a **scatter**
  (each input writes a few outputs, hence atomics).

Everything is done in **rfft layout with DC at the origin** (real volume →
`torch.fft.rfftn`, non-redundant half, complex stored as a trailing `2`
dimension via `torch.view_as_real`). See §10 and the sampling rules at the end.

The **central-line** ops apply the same theorem once more: a line through the
origin of a central slice is a line through the origin of the 3D transform, so a
1D central line is the degenerate central slice whose in-plane axis has collapsed
to its DC row. A line is therefore posed by a bare **direction** rather than a
rotation matrix — rotating about the line's own axis is a gauge its values are
blind to. Same gather/scatter kernels, one dimension lower.

---

## 4. Repository map

Python side (`src/torch_fourier_slice/`):

| file | role |
|------|------|
| `project.py`, `backproject.py` | **real-space API**: `project_3d_to_2d` / `backproject_2d_to_3d` and `project_2d_to_1d` (+ `_multichannel`) — edge mean, padding, FFTs, gridding correction |
| `extraction.py`, `insertion.py` | **Fourier API**: 3D volume ↔ 2D central slices (posed by a rotation matrix), 3D volume ↔ 1D central lines (posed by a direction), 2D image ↔ 1D central lines |
| `_gridding.py` | the de-apodization correction for each interpolation kernel (§7) |
| `_conventions.py` | translates the canonical pose / Ewald arguments into kernel conventions |
| `_backend/_slice_3d.py`, `_line_3d.py`, `_line_2d.py` | one module per operator family: the `run_*` ops (validate → build buffers + `KernelParams` → call a kernel) and the torch `autograd.Function`s built on them |
| `_backend/_common.py` | helpers shared by the families |
| `_backend/_validation.py` | shape checks, `prep_*`, `interp_code`, the **`KernelParams`** carrier |
| `_backend/_device.py` | device addresses (CUDA VA / Metal `gpuAddress`), Metal heap residency, launch prep |
| `_backend/_loader.py` | loads the Mojo module (once per process, on first use); `mojo_kernels_available()`; one GPU `DeviceSession` per device |
| `_backend/_mojo_build.py` | builds the module with `mojo build`, caches the build and loads it (§8). Shared by copy with torch-image-interpolation |
| `backend.py` | backend selection (`auto` / `mojo` / `torch`): decides per call whether the kernels or the torch reference run (§12) |
| `reference/` | the same operations in plain torch (`_rfft.py`, `_slice.py`, `_line.py`): the torch backend, and the reference the kernels are tested against (§12) |
| `_removed.py`, `slice_extraction.py`, `slice_insertion.py`, `experimental.py` | names removed in 0.7.0, which raise with what replaced them |

Mojo kernels (`_backend/_mojo/`) — one extension module split into grouped
files, all compiled together on first use:

| file | contents |
|------|----------|
| `_common.mojo` | shared types & constants: `Float32Ptr`, `SliceParams` / `LineParams` (and the `ScatterFlags` both pass to the shared scatter), the per-kernel **buffer structs**, `C2`/`C8` complex SIMD, `LINEAR`/`CUBIC`, geometry/complex helpers, `_ptr`/`_dptr` |
| `_gather.mojo` | **sample + interpolate** the rfft volume (extraction) — linear & cubic |
| `_gather_grad.mojo` | interpolate **+ analytical spatial gradient** (for pose grads) |
| `_scatter.mojo` | **atomic accumulate + splat** into the rfft volume (insertion) |
| `_slice_3d.mojo` | `_extract_slice_3d_pixel` / `_insert_slice_3d_pixel` — the **per-output-element op**, shared by CPU loops and GPU threads |
| `_slice_3d_grad.mojo` | per-pixel rotation/shift/magnification/weight gradient ops (shared CPU/GPU) |
| `_line_3d.mojo`, `_line_3d_grad.mojo` | the 3D↔1D central-line per-pixel ops and their direction/shift/weight gradients |
| `_line_2d.mojo`, `_line_2d_grad.mojo` | the same, one dimension lower (2D image ↔ 1D line) |
| `_device.mojo` | GPU kernels (one thread per pixel) + their launchers |
| `fourier_slice_kernels.mojo` | Python-facing entry points (CPU + GPU) + `PyInit_fourier_slice_kernels` + `DeviceSession` |

**The numeric core is `_gather` / `_scatter` / `_slice_3d` / `_slice_3d_grad` (plus the
`_line_3d*` / `_line_2d*` analogues).** Those files never mention CPU or GPU — they are just math
over pointers and indices. `fourier_slice_kernels.mojo` (CPU) and `_device.mojo`
(GPU) are the two *drivers* that call into that core.

---

## 5. CPU vs GPU: same math, different execution strategy

**What they share:** every per-pixel computation. Both paths ultimately call the
*same* `_extract_slice_3d_pixel[interp](...)` / `_insert_slice_3d_pixel[interp](...)`. If you fix a
bug in the interpolation, both devices get the fix — there is no second copy.

**What differs is the parallelism model and where memory lives:**

| | CPU (`fourier_slice_kernels.mojo`) | GPU (`_device.mojo`) |
|---|---|---|
| parallel unit | **a projection (pose)**: Mojo `parallelize` shares the poses among workers, each looping over a pose's pixels. A slice extraction with fewer poses than workers shares rows instead. At most `torch.get_num_threads()` workers, and fewer for little work (`_cpu_workers`): a small call runs on the calling thread | **one thread per rfft output pixel** via a `DeviceContext` kernel launch (`grid_dim × block_dim`) |
| memory | host tensors, pointer from `data_ptr()` (`_ptr`) | torch **device** tensors, read/written **in place** via raw device addresses (`_dptr`) — no host round-trip |
| scatter safety | atomic adds (poses write overlapping voxels) | atomic adds (adjacent pixels write overlapping voxels) |
| params on device | `SliceParams` / `LineParams` used directly | they aren't `DevicePassable`, so the kernel takes a fixed-width `DeviceSliceParams` / `DeviceLineParams` and **rebuilds** them on-device |

Why thread-per-pose on CPU but thread-per-pixel on GPU? A CPU has ~10s of fat
cores that like coarse, cache-friendly chunks of work (a whole pose); a GPU has
~1000s of thin lanes that want the finest independent unit (one pixel) to stay
occupied. Same math, mapped to the hardware's grain.

---

## 6. Compile-time interpolation (`comptime`)

`interpolation="linear"|"cubic"` is resolved **at compile time**, not per voxel.
The interpolation kind is a Mojo `comptime` parameter threaded through the core
(`_interp_3d[interp]`, `_extract_slice_3d_pixel[interp]`, the kernels). At the Python→Mojo
boundary the runtime code (`KernelParams.interp`, `0`/`1`) is read **once** and
dispatched to the specialized build:

```mojo
if p.interp == CUBIC: _launch_extract_slice_3d[CUBIC](...)   # a kernel with NO interp branch,
else:                 _launch_extract_slice_3d[LINEAR](...)  # cubic/linear baked in
```

So the hot loop over millions of voxels never asks "linear or cubic?" — that
decision was compiled away. This is a small taste of the bigger Mojo idea:
parameters you know at build time become *specializations*, not runtime branches.

---

## 7. Gridding correction (why the real-space layer divides by `K`)

Sampling the rfft volume at a non-integer coordinate is a **convolution with the
interpolation kernel** `k`. A convolution in Fourier space is a multiplication in
real space by `K`, the continuous Fourier transform of `k`. So an extracted
projection is really the projection of `volume × K`, and an inserted
reconstruction comes out as `reconstruction × K` — the volume is *apodized*,
progressively damped away from the origin.

The fix is to **divide by `K`**: the volume on the way in to an extraction, the
reconstruction on the way out of an insertion. Both directions divide; that is
what `_gridding.py` supplies and what `project.py` / `backproject.py` apply.

`K` depends on which kernel was used, so it has to follow `interpolation`:

| interpolation | kernel | `K(ν)` | `K(0.25)` |
|---|---|---|---|
| `"linear"` | tent | `sinc²(ν)` | 0.81 |
| `"cubic"` | Catmull-Rom (Keys, `a = −1/2`) | `sinc³(ν)·(3·sinc(ν) − 2cos(πν))` | 0.94 |

The cubic form is obtained by integrating the kernel directly; the test suite
re-derives it against numerical quadrature. It apodizes less than the tent, as
you'd expect of the more accurate interpolant — so applying `sinc²` to a cubic
projection *over*-corrects and throws away cubic's advantage entirely.

Both kernels are separable, so the 3D correction is the outer product of the
per-axis 1D transforms, not a function of the frequency magnitude `|ν|`.

Measured on an isotropic blob, whose analytic projection is the same at every
orientation and so is an exact ground truth (relative RMS error, 64³ box):

| | no correction | `sinc²` | matched `K` |
|---|---|---|---|
| linear | 7.8e-4 | — | **1.6e-4** |
| cubic  | 1.6e-5 | 7.9e-4 | **1.4e-5** |

Getting the direction wrong (multiplying rather than dividing) roughly doubles
the error instead of removing it.

---

## 8. Why Mojo-compiled-on-first-use beats shipping CUDA/Metal binaries

This is the part most relevant to a Python/torch author who has fought
`pip install`.

**The traditional way** to ship a GPU-accelerated Python package is to write the
kernels in CUDA C++ (`.cu`) — and, for Apple, again in Metal — plus C++/pybind
glue, then **precompile binaries** and publish wheels. The problem is the binary
matrix:

```
{CUDA 11.8, 12.1, 12.4, 12.6, 12.8, 13.0, …}   (must match the user's DRIVER)
        ×  {linux x86_64, aarch64, macOS arm64, win}   (manylinux, etc.)
        ×  {py3.9 … 3.13}   ×   ABI
```

That is why torch has a **CUDA-specific index URL** (`pip install torch
--index-url https://download.pytorch.org/whl/cu128`), and why picking the wrong
one silently fails: a wheel built for CUDA 13.0 won't initialize on a machine
whose driver only supports 12.8. (We hit exactly this during development — the
default wheel pulled `cu130`, the box driver capped at 12.8, and it reported
`cuda: False` until we forced the `cu128` build.) You, the package author, own
that whole build+test+publish matrix forever, and your users own the
index-URL-matching ritual.

**The Mojo way:** ship **source** (the `.mojo` text). The first time a function
needs the kernels, `_backend/_mojo_build.py` runs `mojo build --emit shared-lib`
and compiles them **for the exact machine they're on** — targeting whatever GPU
is present (NVIDIA PTX / AMD / Apple Metal) and whatever CUDA toolkit is
installed — then caches the `.so` under `_mojo/__mojocache__/` (gitignored; the
user cache when the package directory is read-only). The cache key covers
everything a build depends on: every `.mojo` source, the Mojo and MAX versions,
the Python environment (a build links the Mojo runtime by its path there) and
the compiler's build target, i.e. the CPU model with its features and the GPU
architecture. Machines sharing one environment each get their own build. The
build is written to a temporary file and renamed into place, so concurrent
first uses can't load a partial library. Concretely:

- **No binary matrix.** One text source, compiled locally to the actual target.
  No `cuXXX` wheels, no manylinux, no per-arch/per-Python builds to publish.
- **No driver/toolkit version roulette.** It compiles against the local toolchain,
  so it targets the CUDA that's actually there — no index-URL to match.
- **Portable from one codebase.** The *same* `.mojo` produces the CPU path, the
  Metal path, and the CUDA path. This package was developed on Apple Silicon and
  runs unchanged on an A100 — no `#ifdef __CUDACC__` fork.
- **Readable & hackable.** The "kernel" is Python-like Mojo you can open, read,
  and edit — not opaque `.cu`/PTX. A newcomer can change the interpolation or add
  an op and just re-import. (Contrast: patch a CUDA kernel → rebuild the wheel
  matrix → republish.)
- **One language across the host/device seam.** No Python↔C++↔CUDA FFI layers to
  keep in sync; host orchestration and device kernels are both Mojo.

**Costs, honestly:** the first use pays a one-time compile (about half a minute;
cached after); the `mojo` + `max` toolchain must be present -- a regular dependency
of torch-fourier-slice on Linux and Apple Silicon macOS, the platforms with
wheels (elsewhere the torch reference backend runs instead) -- GPU support
(Mojo's `DeviceContext`, `parallelize`, etc.) moved out of `mojo` into the
separate `max` package as of Mojo 1.0.0; Mojo is early/beta; and on some setups
the NVIDIA PTX assembler path must be pointed at `ptxas`
(`export MODULAR_NVPTX_COMPILER_PATH=$(command -v ptxas)`) before the CUDA build
succeeds. For a research backend that wants to run on a laptop *and* a cloud
A100 without a release-engineering department, the trade is very favorable.

```bash
pip install torch-fourier-slice    # brings mojo + max where wheels exist
python -c "from torch_fourier_slice import mojo_kernels_available as a; print(a())"
```

> Editing any `.mojo` file changes the cache key, so the next use rebuilds. Builds
> for other sources are removed once nothing has loaded them for a month;
> `_mojo/__mojocache__/` is always safe to delete.

Two things the Mojo runtime does to its host process shape the loader:

- Loading it sets `PYTHONEXECUTABLE` and `PYTHONPATH` in the C environment (to
  the first `python3` on `PATH`), which child processes inherit. The loader puts
  both back.
- Its worker threads don't survive `fork()`. A process forked after the kernels
  were loaded would hang in its first kernel call, so the loader reports the
  kernels as unavailable there and the torch backend runs (§12). Loading on
  first use, not at import, keeps workers forked from a parent that only
  imported the package on the kernels.

---

## 9. How data crosses the boundary (zero-copy)

All complex tensors are viewed as interleaved real (`torch.view_as_real`:
`complex64` → trailing dim `2`) and made contiguous, so the kernels see plain
`float32` buffers. **Shapes and scalars are read into Python once** and passed as
a named `KernelParams`, so the hot loops never call back into Python.

**CPU path** (`extract_central_slices_rfft_3d` / `insert_...`):

```
torch tensors ──(data_ptr, _ptr)──▶ Float32Ptr ──▶ parallelize workers ──▶ _extract_slice_3d_pixel[interp]
KernelParams  ──(read by name)────▶ SliceParams
```

**GPU path** — **no host round-trip**; the kernel reads/writes the memory backing
the torch device tensors directly:

```
place inputs + PRE-ZEROED outputs on device
        │
        ├─ device addresses:  CUDA → data_ptr() is already a device VA
        │                     Metal → data_ptr() is an MTLBuffer object ptr, so
        │                             recover the real VA = [MTLBuffer gpuAddress]
        │                             + storage_offset   (_device.py)
        ├─ stream address:    CUDA → torch's current stream (kernel enqueues on it,
        │                            so it's ordered with surrounding torch ops)
        │                     Metal → 0 (own DeviceContext stream; entry point syncs)
        ▼
Mojo entry point:  _dptr(addr) → build a per-kernel buffer struct (ExtractSlice3DBuffers …)
                   dispatch _launch_extract_slice_3d[LINEAR|CUBIC](ctx, buffers=…, params=…, stream=…)
                   → one GPU thread per rfft pixel → _extract_slice_3d_pixel[interp]
```

Two device-specific wrinkles handled in `_backend/_device.py`:

- **Metal heap residency.** macOS evicts idle GPU heaps after ~1–1.5 s, and Mojo
  doesn't declare foreign (torch-owned) buffers to its command encoder — a kernel
  pointing at an evicted heap silently reads zeros. `revive_heaps()` touches each
  tensor with a tiny torch op right before dispatch to keep it resident.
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

---

## 10. Naming conventions

Consistent across Python and Mojo:

| name | meaning |
|------|---------|
| `bv` | batch of **v**olumes |
| `bp` | batch of **p**rojections (poses) per volume |
| `bv_rot`, `bv_shift_2d`, `bv_shift_3d` | broadcast batch of rotations / 2D shift / 3D shift |
| `d, h, w` | volume axes (depth, height, width); cubic, so `d == h` |
| `sidelength` | cube edge (`= h = d`); `sidelength_half = w = h//2 + 1` (rfft width) |
| `z, y, x` | integer **voxel** indices into the volume |
| `kz, ky, kx` | the continuous **rotated sample coordinate** (a frequency) |
| `i_bv, i_bp` | batch indices; `i_h, i_w` projection pixel indices |
| rotations | `(bv_rot, bp, 3, 3)`, **zyx** convention (poses a central *slice*). The rfft layer takes the passive rotation (image → volume frame); the real-space layer takes its transpose, the active rotation of the volume. See "Rotation convention" in the package README |
| directions | `(bv_rot, bp, 3)` zyx (or `(…, 2)` yx in 2D) unit vectors — poses a central *line*, which has no in-plane gauge to fix |
| `Float32Ptr` | raw pointer into a contiguous float32 buffer (CPU or GPU); grouped into buffer structs where several travel together |
| `C2` / `C6` / `C8` | complex `(re, im)` SIMD / value + 2 spatial gradients (2D) / value + 3 spatial gradients (3D) |
| `KernelParams` (Python) ↔ `SliceParams` / `LineParams` (Mojo) | the scalar parameters, read by **name** across the boundary (no positional index conventions) |
| `ExtractSlice3DBuffers`, `InsertSlice3DBuffers`, `…GradBuffers` | per-kernel bundles naming exactly the buffers that kernel uses |
| `LINEAR` / `CUBIC` | the comptime interpolation kinds |

Complex volume/projection data is read/written through a per-volume 4D
`TileTensor` view `[d, h, w, 2]` over the zero-copy pointer (`_load_c2` /
`_store_c2`); atomic scatter accumulation stays on raw pointers.

---

## 11. Differentiability

Every op is **fully differentiable**: the extraction w.r.t. `reconstruction`,
`rotation_matrices` (or `directions`), `shifts` and (slices) `transform_matrix`;
the insertion w.r.t. `projections`, `weights`, `rotation_matrices` (or
`directions`), `shifts`.

The **data** gradients use the adjoint relationship — each extraction/insertion
pair are adjoints, so each one's data-backward is the *other* op's kernel
(`d/d(volume)` of an extraction is the scatter; `d/d(projections)` of an
insertion is the gather, with an exact correction for the Hermitian
double-insert and the per-sample input weights, see below). The pose / `shifts` /
`weights` gradients are dedicated backward kernels (`_slice_3d_grad.mojo`,
`_line_3d_grad.mojo`, `_line_2d_grad.mojo`): the pose grad chains the **analytical spatial gradient** of
the interpolated field (`_gather_grad.mojo`) through the rotated sample
coordinate; the shift grad differentiates the phase ramp; the weight grad is the
exact adjoint of the weight splat. The weight volume an insertion returns also
depends on the pose (the weights are splatted at the rotated sample positions), so
the pose grad adds the same kernel run on the weight-volume gradient, with the
weights as real pixel values and no shift phase. The slice extraction's
magnification gradient comes from the same pose-gradient pass: the pixel at
frequency `c` samples `k = R s(M c)`, so its part of `dL/dM` is the spatial
gradient taken back through the rotation (`R^T dL/dk`, plus the Ewald offset's
dependence on the in-plane coordinate) times the oversampling and `c`, and the
`1 / |det A|` scale adds `Re[cotangent conj(value)]`. Each pose sums its pixels'
parts (warp-reduced, as the rotation's), Python sums the poses and autograd
takes `M = (A^-1)^T` and the scale back to `A`. All are validated by finite
differences (CPU and GPU, both interpolations).

## 12. The torch reference

`reference/` implements the whole API in plain torch (central
slices, central lines and the real-space layer), with the same signatures,
layouts and results (to float32 rounding). It follows the kernels step by step:
the same slice and line coordinates, Friedel folding, periodic reads past the
stored grid, Nyquist box and Hermitian bookkeeping (see the sampling rules). Slices
and lines share one interpolation module (`reference/_rfft.py`) for 2D images and
3D volumes, as the kernels share `_gather.mojo` and `_scatter.mojo`. Every
gradient comes from autograd rather than the dedicated backward kernels.

It has two jobs:

- **The torch backend.** Every public function chooses, when it is called,
  between a kernel's `autograd.Function` and the reference op with the same
  call signature (`backend.use_mojo`). With the default `auto` backend the
  reference runs when the kernels can't: they are not installed, failed to
  build or load (a `MojoFallbackWarning` says why), the process was forked
  after they were loaded, or an input belongs to a `torch.func` transform or to
  forward-mode autodiff. `set_backend("torch")` selects it outright, and
  `torch_fourier_slice.reference` is every public function pinned to it.
- **Reference.** `tests/test_reference.py` checks that each reference
  function gives the same values and gradients as the Mojo kernels. It also checks the reference's pose and shift gradients against
  finite differences, which needs no Mojo. CI runs all of these with the Mojo
  CPU kernels. It has no GPU: the GPU kernels are tested by hand, as the
  repository's CONTRIBUTING guide describes. The Nyquist-edge and
  Hermitian-insertion tests (`test_nyquist_edge.py`,
  `test_hermitian_insertion.py`) run on the reference as well as on Mojo.

---

## Sampling rules

The Fourier ops take and return the **rfft with DC at the origin**
(`[..., 0, 0, 0]`, unshifted), and sample the DFT by these rules (the parity
tests check them against the classic functions, to float precision):

- an interpolation stencil that reaches past the stored rfft reads it periodically
  (the DFT of a sampled volume repeats every `n` samples), and negative kx as the
  conjugate at `-k`. For even `n` this fills in the Nyquist plane, which each layout
  stores on one side only (`+n/2` with DC at the origin, `-n/2` when fftshifted);
- sample points outside the Nyquist box (`|k_i| > n/2` on any axis) read as 0, or
  are dropped when backprojecting;
- for even `n` the slice's own Nyquist row samples frequency `-n/2`, as in
  `torch.fft.fftfreq`.

### Hermitian bookkeeping

A real volume's DFT is Hermitian, `V(-k) = conj V(k)`, and the rfft stores only the
kx >= 0 half. For a voxel with `0 < kx < n/2` the mirror `(-kz, -ky, -kx)` has
`-n/2 < -kx < 0`, and its periodic copy `n - kx` lies between `n/2` and `n`: neither
is stored, so the mirror is implied and nothing has to be kept consistent. That
fails on exactly two planes. `-0 = 0`, so the mirror of a kx = 0 voxel is on the
same plane. And because the DFT repeats every `n`, for even `n` the frequency
`-n/2` is the same as `+n/2`, so the mirror of a kx = n/2 voxel is on that plane
too. On these two planes both voxels of a conjugate pair are stored and must stay
conjugates. Odd `n` has no n/2 plane. The same holds for the kx = 0 and kx = n/2
columns of a 2D image, and for the DC and Nyquist samples of a line.

Backprojections (insertions) also share this bookkeeping, so both the data and the
weights agree everywhere:

- on the kx = 0 and, for even `n`, kx = n/2 planes each write also adds the
  conjugate at the mirror `(-z, -y)`. A voxel that is its own mirror gets
  `v + conj(v)`, which keeps the planes Hermitian;
- each conjugate pair of the input counts once. A stored input sample stands for a
  pair, itself and its implied mirror, except on the input's own kx = 0 and
  kx = n/2 columns, which store both members of each pair. So every input sample
  gets a weight, applied to its value and to its weight (`_input_pixel_scale`,
  `_input_line_scale`):
  - kx = 0 column: the mirror `(-ky, 0)` lands exactly on the volume's Friedel
    mirror of `(ky, 0)`, so the `ky < 0` half is skipped (0) and the `ky > 0` half
    counts for the pair (1);
  - kx = n/2 column, even `n`: `(ky, n/2)` and `(-ky, n/2)` are one pair, but once
    rotated they land at the `+n/2` and `-n/2` aliases of the frequency, which are
    different points of the volume. Both are inserted at half weight (0.5). This
    is the adjoint of the forward projection, whose `irfft2` averages the two;
  - samples that are their own mirror (`ky = 0` and, for even `n`, `ky = n/2` on
    these columns, and the DC and Nyquist samples of a line) are a single sample of
    the full spectrum, but the volume's mirror write inserts them as a pair, so
    they count 0.5 and the two writes add up to one sample.

With these rules an insertion is the stored half of an insertion of the full
(non-rfft) spectrum, data and weights alike. Each insertion is the exact adjoint of
its extraction as a map between real arrays (`tests/test_hermitian_insertion.py`),
and an untilted slice is inserted with weight 1 at every voxel.
