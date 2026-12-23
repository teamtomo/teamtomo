# Fast implementations of algorithms, checked against a plain-torch spec

Status: proposal + proof of concept on `packages/algorithms/torch-reconstruct-tomogram`.
Measured on an Apple M4 Pro (10 performance cores,
24 GB), torch 2.10.0, mojo 1.2.0, December 2026.

**Outcome (see section 6):** the restructured torch pipeline replaced the
reference in the package; there is no backend switch. The old
pipeline lives on as the slow test spec (`tests/_spec.py`) that the
parity tests and benchmarks compare against; "spec" rather than "reference",
which names the plain-torch backends. Sections 4-5 describe the PoC as it
was built (with `"reference"`/`"fused"` backends), and section 5 remains the
pattern for the first algorithm that needs a kernel.

## 1. The primitive pattern today (what we mirror)

Studied: torch-fourier-slice (#243, #246, #249, #285), torch-image-interpolation,
eerfile (#266), teamtomo-mojo-utils, #312 (shared cubic weights), CONTRIBUTING.md.

| Aspect | What the primitives do |
|---|---|
| **Selection API** | `backend.py` per package: `get_backend()`, `set_backend(name)` (process-wide), `use_backend(name)` (context manager, a `ContextVar`, so per thread/async task, and it wins over `set_backend`). Initial value from `<PACKAGE>_BACKEND` env var. Values `"auto" \| "torch" \| "mojo"` (eerfile: `"auto" \| "mojo" \| "reference"`, plus a per-call `backend=` argument via `resolve()`). |
| **Reference** | The plain-torch implementation is the definition. tfs exposes it as `torch_fourier_slice.reference`: every public function wrapped in `use_backend("torch")`, same signature. Fast kernels are tested against it. |
| **Dispatch** | One public function per operation; it resolves the op with `use_mojo(*tensors)` and calls either the `torch.autograd.Function` around the kernel or the reference function, with an identical call signature. |
| **Fallback rules** | `"torch"`: never Mojo. `"mojo"`: raise `RuntimeError` if it can't serve the call. `"auto"`: Mojo unless (a) kernels not installed / failed to build or load / process forked after load, (b) a `torch.func` transform or forward-mode AD tangent, (c) an unsupported device type; then fall back with a `MojoFallbackWarning` (once per reason per process; `TEAMTOMO_MOJO_QUIET=1` silences, `TEAMTOMO_MOJO_STRICT=1` raises). Perf cliffs use `report_slow_call`. |
| **Autograd** | Mojo ops are `torch.autograd.Function`s with dedicated first-order backward kernels (`@first_order_backward`): higher orders and `torch.func` route to the torch reference. Kernels read raw addresses, so lazy conj/neg are resolved first (`complex_buffer`, `real_buffer`). |
| **Parity tests** | `tests/test_reference_agreement.py`: one shared case matrix (`_fourier_cases.py`) × implementations (`mojo-cpu`, `mojo-cuda`, `mojo-mps`, `reference-cuda`, `reference-mps`) vs the reference on CPU, values and gradients. Unavailable implementations are skipped with a reason; pytest config turns warnings into errors so a silent fallback fails the run. |
| **Build/packaging** | `.mojo` sources ship in the wheel (`_backend/_mojo/`, `__mojocache__` excluded); built on first use by `teamtomo_mojo_utils.KernelLoader` (separate CPU and GPU modules, so a broken GPU toolchain keeps CPU kernels), cached keyed on sources + Mojo/MAX versions + env + target. `mojo`/`max` are platform-marked dependencies (Linux, arm64 macOS). One cached `DeviceSession` per GPU; Metal heap revival; CUDA launches on torch's current stream. |
| **CI** | Builds and tests the CPU kernels only (kernel cache keyed on `hashFiles('packages/**/*.mojo')`); GPU tests skip. A change to Mojo sources or launch code needs a manual run on CUDA and MPS, stated in the PR (CONTRIBUTING). |
| **Benchmarks** | `benchmarks/bench_matrix.py` (CSV, forward and forward+backward, matched CPU threads), not run in CI. |

## 2. Where reconstruction spends time and memory

Realistic case: 41 tilts of 1024 x 1024 at 10 A, `reconstruct_tomogram(volume_shape=(512, 1024, 1024), sidelength=64)`:
2048 patches of 96^3 (64 + 2 x 16 blend margin), each reconstructed in a **192^3** padded box.
So every tomogram reconstructs ~27x its own voxel count in Fourier space; the
per-patch pipeline is what matters.

Per-patch stage profile of the reference (a stage profiler written for the PoC,
not kept; 32 patches/chunk; single run, machine possibly already shared):

| stage | CPU (ms/patch) | MPS (ms/patch) |
|---|---:|---:|
| crop + rfft2 + sub-pixel phase ramp | 6.7 (12%) | 9.5 (26%) |
| fftshift / rescale (identity here) / ifftshift | 0.9 (2%) | 0.7 (2%) |
| Fourier insertion (data + per-patch weights), Mojo | 7.7 (14%) | 6.8 (19%) |
| weight threshold + divide | 3.7 (7%) | 4.5 (12%) |
| `irfftn` 192^3 | 35.2 (64%) | 13.5 (37%) |
| crop + gridding correction | 0.8 (2%) | 1.8 (5%) |

(Absolute numbers from the synchronised stage profile are inflated vs end to end,
but the shares hold: **the 3D inverse FFT dominates, then insertion, then
memory-bound elementwise passes**.)

Memory: per patch in a chunk the reference holds the complex volume (8 B/voxel of
the 192^3 rfft), a weight volume *per patch* (4 B), the thresholded copy of the
weights (4 B) and the full 192^3 real `irfftn` output (~8 B/rfft voxel): ~85 MB
per 96^3 patch. `reconstruct_tomogram(batch_size=None)` (the default) runs **all
2048 patches at once (~170 GB)**, and `reconstruct_subvolume` has no batching at
all: 128 subvolumes of 96^3 need ~11 GB.

**What the primitives' fast backends already win** (tfs Mojo vs tfs torch, same
reference pipeline): see the table in section 4. Insertion is the one primitive
on the hot path with a Mojo backend; it is 3.7x faster on CPU and ~12x on MPS
(29 -> 7.9 and 64 -> 5.2 ms/patch). End to end (reference pipeline, tfs torch -> tfs
Mojo): tomogram 159 -> 101 s on CPU (1.6x), 52 -> 18 s on MPS (2.9x); 128
subvolumes 58 -> 15 s on CPU (4x). **The primitives' backends are the largest
single win so far**; the algorithm-level restructuring below comes on top.

## 3. Options at the algorithm level

| option | what | measured | verdict |
|---|---|---|---|
| **(a) compose better in torch** | restructure the pipeline, no new kernels | idle-machine A/B medians: tomogram 1.5x CPU, 1.8x MPS; subvolumes 1.45x CPU, 1.8x MPS and 3.8x less memory; on MPS 128 subvolumes run in 0.5 s / 2.3 GB where the reference runs out of memory | **do it**: biggest win, keeps autograd, all devices, zero build |
| **(b) `torch.compile`** | compile the per-chunk function | no gain on either implementation, slower in most rows (table below), 4-150 s compile; inductor's fake FFT kernel has wrong strides for a non-last-axis c2c (torch 2.10), so the pruned FFT must run eagerly | **no**: FFTs and the Mojo insertion are opaque to inductor; only a few elementwise passes are left to fuse |
| **(c) fused Mojo pipeline** | one kernel set for crop -> insert -> normalise -> irfft -> crop | not built. After (a), per patch: FFTs 54% CPU / 35% MPS, insertion (already Mojo) 26% / 25%; everything a kernel could fuse (crop, normalise, wrap-crops, multiply) is ~9% CPU / ~25% MPS | **not now**: ceiling ~1.1x CPU / ~1.3x MPS for kernels + backward kernels + GPU validation to maintain. A Mojo FFT won't beat vDSP / MPSGraph / cuFFT |
| **(d1) primitive variants** | add to the *primitive* what the algorithm needs: insertion with one shared weight volume when poses are shared | private-kernel experiment: insertion 5.2 -> 3.7 ms/patch on MPS, -4 B/voxel/patch | **yes, in torch-fourier-slice**, with its own reference + parity tests |
| **(d2) different algorithm** | smaller padding, one global insertion when there are no local shifts, real-space WBP | different output | a *new reference*, not a fast path: its own function and contract |

What (a) does, each step exact up to float32 rounding (the PoC's `_fused.py`,
now the package's `reconstruct.py`):

1. **Pruned inverse FFT.** Keep only the central 96 of 192 voxels per axis: run
   `ifft` over h, crop, `ifft` over d, crop, `irfft` over w, crop. 2/3 of the
   transform work and no full-size real intermediate (192^3 irfftn+crop: 21.6 -> 15.5
   ms/patch CPU, 7.6 -> 4.1 MPS).
2. **Sub-pixel shift moved into the insertion** (`shifts_2d`, negated since the
   insertion applies the adjoint ramp): drops a full pass + a complex `exp` per pixel.
3. **No fftshift / rescale / ifftshift** when the crop is already at output size.
4. **One weight volume.** Rotations are shared by every patch, so the weight
   volumes are identical: threshold + invert one, multiply in place (and free the
   rest before the FFT allocates).
5. **Integer crop as a block copy of `unfold` windows** of a once-zero-padded image
   stack (no per-pixel gather, no masks; 2.3x CPU, 1.5-2x MPS for that step).
6. **One real multiplier** = gridding correction x blending window.
7. **Chunking by a memory budget** (2 GB default) when `batch_size` is not given,
   also for `reconstruct_subvolume`. Results don't depend on the chunking.

## 4. Proof of concept: results

The PoC's `bench_reconstruct.py` and `bench_ab.py` are since merged into one
`benchmarks/bench.py` in the package.

`uv run python benchmarks/bench_reconstruct.py --devices cpu mps` (each row its own
process; tomogram at `batch_size=16` for both implementations so memory is
compared like for like; subvolumes: reference unbatched (its only mode), fused
budget-chunked).

**Caveat: the machine was shared.** Another user process held ~10 CPU cores
(load average ~13) through every run, and the GPU numbers swing up to 5x
between identical calls. Each row below is a single run; read the ratios in the
interleaved A/B table, not the absolute times. The idle-machine re-run is at
the end of this section; CUDA is still to do.

Interleaved A/B (`bench_ab.py`, 5 alternating pairs in one process,
median of per-pair ratios; tomogram = 128 x 1024 x 1024 slab, 512 patches, batch 16;
subvolumes = 48 x 96^3):

| case | device | reference (median s) | fused (median s) | speed-up (median, range) |
|---|---|---:|---:|---|
| tomogram slab | CPU | 27.6 | 17.3 | 1.55x (1.22-1.84) |
| tomogram slab | MPS | 5.79 | 1.98 | 2.98x (2.0-5.9) |
| 48 subvolumes | CPU | 5.12 | 1.97 | 1.64x (1.39-7.4) |
| 48 subvolumes | MPS | 17.5 | 14.8 | 1.13x (0.67-3.0), GPU heavily contended |

Full matrix (`bench_reconstruct.py`; realistic sizes; tomogram
512 x 1024 x 1024 from 41 x 1024^2 at `batch_size=16` for both; 128 subvolumes of
96^3, reference unbatched since it has no batching, fused budget-chunked; peak memory
above the loaded images, and the tomogram output alone is 2 GB):

| case | device | tfs backend | implementation | time (s) | first call (s) | peak mem (GB) |
|---|---|---|---|---:|---:|---:|
| tomogram | cpu | auto | reference | 100.98 | 85.14 | 3.49 |
| tomogram | cpu | auto | fused | 73.68 | 68.19 | 3.55 |
| tomogram | cpu | torch | reference | 159.23 | 166.39 | 3.51 |
| tomogram | cpu | torch | fused | 157.84 | 142.90 | 3.68 |
| tomogram | mps | auto | reference | 18.06 | 21.67 | 3.26 |
| tomogram | mps | auto | fused | 14.51 | 9.95 | 3.42 |
| tomogram | mps | torch | reference | 51.84 | 70.70 | 3.29 |
| tomogram | mps | torch | fused | 33.29 | 37.94 | 3.43 |
| subvolumes | cpu | auto | reference | 14.52 | 72.51 | 7.21 |
| subvolumes | cpu | auto | fused | 5.71 | 7.60 | 1.89 |
| subvolumes | cpu | torch | reference | 57.78 | 18.43 | 5.28 |
| subvolumes | cpu | torch | fused | 6.96 | 9.48 | 2.33 |
| subvolumes | mps | auto | reference | out of memory | | |
| subvolumes | mps | auto | fused | 0.53 | 4.26 | 2.34 |
| subvolumes | mps | torch | reference | out of memory | | |
| subvolumes | mps | torch | fused | 2.17 | 6.79 | 2.03 |
| tomogram | cpu | auto | compiled-reference | 143.36 | 231.14 | 3.24 |
| tomogram | cpu | auto | compiled-fused | 128.87 | 113.21 | 3.78 |
| tomogram | mps | auto | compiled-reference | 20.47 | 37.22 | 3.55 |
| tomogram | mps | auto | compiled-fused | 15.87 | 22.21 | 3.73 |
| subvolumes | cpu | auto | compiled-reference | 18.35 | 44.33 | 6.69 |
| subvolumes | cpu | auto | compiled-fused | 8.71 | 25.96 | 3.15 |
| subvolumes | mps | auto | compiled-reference | out of memory | | |
| subvolumes | mps | auto | compiled-fused | 1.70 | 7.57 | 3.31 |

Re-run on the idle machine (load average 2.2 at start), after the merge: the
package against the test spec, `bench_ab.py --pairs 5` (since merged into
the package's `benchmarks/bench.py`), same sizes:

| case | device | spec (median s) | package (median s) | speed-up (median, range) |
|---|---|---:|---:|---|
| tomogram slab | CPU | 17.98 | 11.77 | 1.52x (1.52-1.53) |
| tomogram slab | MPS | 3.12 | 1.77 | 1.76x (1.75-1.77) |
| 48 subvolumes | CPU | 1.68 | 1.16 | 1.45x (1.45-1.47) |
| 48 subvolumes | MPS | 0.43 | 0.24 | 1.79x (1.71-1.83) |

The shared-machine MPS ratios (3x, 1.13x) were contention artefacts; trust these.

Reading it:

- **Subvolumes are where (a) matters most.** The reference has no batching, so
  memory grows ~85 MB per 96^3 subvolume: 7.2 GB for 128 on CPU (the first call
  swapped: 72 s), and out of memory on MPS. The fused path does them in
  1.9-2.3 GB and 0.5 s on MPS.
- **Tomogram**: 1.4x CPU / 1.25x MPS in the single runs, 1.55x / 3x interleaved
  on the shared machine, 1.5x / 1.8x on the idle one.
  Peak memory is about the same at equal `batch_size` (the 2 GB output and
  the fused path's 0.3 GB zero-padded image copy dominate; per patch the fused path
  holds ~57 MB vs ~85 MB). The real memory win is that `batch_size=None` no longer
  means all 2048 patches at once (~170 GB).
- With tfs on torch the fused tomogram is no faster on CPU (158 vs 159 s): the
  torch insertion dominates, so the fast primitive and the fused pipeline
  compound rather than overlap.
- `torch.compile` (b) gives nothing.

## 5. The proposed general pattern for algorithms

**Layout** (per algorithm package):

```
src/<pkg>/
  reconstruct.py        # the reference: the readable pipeline of public primitives. The definition.
  _fused.py             # fast implementation(s), private, same inputs -> same outputs
  backend.py            # get_backend / set_backend / use_backend, <PKG>_BACKEND env var
  reference/__init__.py # public functions pinned to the reference (use_backend("reference"))
  _backend/_mojo/       # only if a kernel is proven to pay; same KernelLoader machinery as primitives
tests/
  test_<pkg>.py          # behaviour tests: run on EVERY implementation (autouse param fixture)
  test_backend_parity.py # case matrix x implementation x device x primitive backend vs the reference
benchmarks/
  bench_<op>.py, profile_stages.py, results/<machine>.md
```

**Selection API.** Same shape as the primitives: `get/set/use_backend`, contextvar,
env var, `auto` + explicit names, `reference` submodule. Names: `"auto" |
"reference" | "fused"` (and e.g. `"mojo"` if a kernel set is added). Algorithms
say `"reference"` rather than `"torch"` because the fast path is usually also
torch. The algorithm backend is **independent of the primitives' backends**:
the algorithm never reaches into a primitive's private kernels; if a fast path
needs something a primitive can't do, that becomes a primitive feature (option d1).
The all-torch expected values come from `reference` + every primitive on `"reference"`.

**Fallback rules.** Each fast implementation has `_unsupported_reason(...)`;
`auto` runs it when that's `None`, else the reference (warning once via
`teamtomo_mojo_utils.report_slow_call` when the cause is a perf cliff); an
explicit fast backend raises. A pure-torch fast path supports everything the
reference does (it uses the same autograd-capable ops), so it rarely needs a
fallback; Mojo kernels inherit the primitives' rules (no `torch.func`, no
forward AD, first-order only).

**Dispatch point.** Inside the public function, *after* shared argument handling
(loading, preprocessing, defaults), so the two implementations only differ in the
compute and can't drift in argument semantics.

**Reference contract** (what a fast path must match):

- same public signature; same output shape, dtype and device for every input the
  reference accepts (rank polymorphism, odd sizes, rescaling, local shifts, empty
  batches);
- values within `1e-4 x max|reference|` (observed ~5e-6: FFT/accumulation order);
- first-order gradients w.r.t. every input the reference is differentiable in that
  users rely on (here `images`) to the same tolerance; higher order only if the
  reference's users need it;
- *not* part of the contract: chunking, intermediate layout, peak memory, which
  primitive backend runs. Peak memory is tracked by the benchmark, not by tests.

**Parity tests.** Expected values = reference on CPU with primitives on `"reference"`.
One case matrix (dicts of arguments) shared by value, gradient and tomogram
tests, parametrised over implementation x device (skip with reason where
unavailable) x primitive backend. The existing behaviour suite is parametrised
over all implementations with an autouse fixture; tests that spy on the
reference's internals pin `use_backend("reference")` themselves.

**Stopping drift as the reference evolves.**

1. The test reference is the *live* reference, never a frozen copy: when the
   reference changes, the fast path's target changes with it and parity tests
   fail.
2. Behaviour/property tests (delta -> peak at the right voxel, odd-size centring,
   chunk invariance, preprocessed-identically) run on every implementation.
3. **Reference fingerprint tripwire** (`test_reference_unchanged_since_fused_was_checked`):
   a hash of the reference functions' AST (ignoring formatting, comments,
   docstrings). Any semantic edit of the reference fails CI with "mirror this in
   `_fused.py`, add a case, update the fingerprint". This catches new options/branches
   the case matrix doesn't reach yet.
4. Golden outputs (small stored volumes) only for the *reference itself*, to make
   intended changes of results explicit in review; not used to test fast paths.
5. When a fast path is plain torch and replaces the reference outright (as
   here), the previous pipeline moves to `tests/_spec.py`, the spec: the parity tests
   hold the package to it, and a change of behaviour goes into the spec
   first. No fingerprint is needed.

**The spec is readable, not ground truth.** It can be wrong like
any code; what it buys is that the behaviour is written down once in the
plainest form, so a fast path's restructuring can be checked against it case by
case. Behaviour tests (a point comes out at the right voxel, odd sizes centre
correctly, ...) stay the primary check of correctness. When a bug turns up, it
is fixed in the spec and the fast path in the same PR, with a behaviour
test that pins the fix; the parity tests then keep the two from drifting
apart again. The cost is a second copy of the pipeline under `tests/` (about
250 lines here) and about 2 s of CI.

**Benchmarks.** `benchmarks/` in the package: an end-to-end matrix (each
configuration in its own process, time + peak memory, primitives' backends
both ways) and a stage profiler. Results committed per machine under
`benchmarks/results/`. Not in CI; a PR touching a fast path pastes the table
(CPU + one GPU), like the GPU test runs in CONTRIBUTING.

**When to write Mojo at the algorithm level.** Only after (a), and only when the
stage profile of the fused-torch path shows the part a kernel would remove is
large (rule of thumb: >= 30% of time or the memory peak) *and* isn't a library
op (FFT, matmul). Then add it as a third backend (`"mojo"`) behind the same
switch, with the primitive machinery (KernelLoader, separate CPU/GPU modules,
backward kernels or a reference-backed backward). Check first whether it is
really a missing primitive variant.

## 6. Decisions (December 2026)

1. **The fused code replaces the reference** in torch-reconstruct-tomogram:
   every step is still readable torch over public primitives, so there is no
   backend switch, `reference/` submodule or fingerprint test. The previous
   pipeline is the test spec (`tests/_spec.py`), not called the reference
   because that word names the plain-torch backends. The two-implementation pattern of section 5
   waits for the first algorithm that needs a kernel.
2. **Backend names:** the primitives' `"torch"` backend becomes `"reference"`
   (with `"torch"` as a deprecated alias), matching eerfile, so one word means
   "the plain-torch definition" everywhere.
3. **tfs shared-weights insertion (d1): not now** (~7% end to end here).
4. The reference's autograd bug with the Mojo insertion (an in-place divide
   on a custom Function's output) goes away with the old code.
5. **Memory:** `batch_size` is replaced by `max_memory_gb` (default 2) on both
   `reconstruct_tomogram` and `reconstruct_subvolume`.
6. **Numbers:** re-run on an idle Mac (section 4): 1.5x CPU, 1.8x MPS; CUDA later.
