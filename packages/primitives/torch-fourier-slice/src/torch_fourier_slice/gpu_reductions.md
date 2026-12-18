# GPU atomic-contention reductions

The scatter (insertion) and pose-gradient kernels have many GPU threads
accumulating into a shared handful of memory locations via atomics. This
documents the reduction strategies for cutting that contention: how each
works, and whether it's actually used.

## Warp-level reduction — shipped, used for pose gradients

Every pixel of a pose-gradient kernel targets the same ~14-scalar
accumulator, so contention is severe (plain atomics measured 3-13x *slower*
on GPU than the CPU fallback). `_grad_add` (`_common.mojo`) sums each value
across a warp (`sum()` from `max.gpu.primitives.warp`) and has a single lane
issue one atomic per warp instead of one per pixel — a 32x (`WARP_SIZE`) cut
to the atomic count. `_warp_pose_uniform` detects whether a warp's threads
all share one pose (needed since a warp can straddle a pose boundary).

## Occupancy/ILP coarsening — shipped, used for the scatter kernels

The scatter kernels don't reduce atomics at all; contention there is spread
across the volume rather than concentrated on one accumulator, so instead
each thread handles several pixels via an unrolled loop
(`SCATTER_COARSEN_CUBIC`/`SCATTER_COARSEN_LINEAR`), giving more independent
in-flight atomics per thread to hide latency. Data-driven per interpolation
mode — see that constant's own comment.

## Block-level reduction — tried, reverted (slower)

One block per pose (`grid = (bp, bv)`) instead of the flat 1D grid the other
kernels use; each thread strides over that pose's pixels into a register (no
atomics needed, disjoint work), then a `barrier()` and a single thread sums
all per-thread partials via shared memory before one atomic per pose. This is
what torch-projectors' own backward CUDA kernel does for its pose gradients
(confirmed directly in its source — and confirmed it never combines this
with warp-level reduction).

Correct, but 10-25% *slower* than the warp-level kernel across every config
tested. Root cause: `(bp, bv)` only launches as many blocks as there are
poses (82-400 in the tested configs) versus the warp kernel's tens of
thousands of blocks — far worse GPU occupancy, which outweighs the saved
atomics. The final reduction was also serial (one thread summing all
per-thread partials), not a tree. Warp-level reduction is also simply less
code: a drop-in helper needing no grid-layout change, versus a new 2D grid,
a new launcher, and manual shared-memory sizing.

## `match_any` warp reduction for scatter atomics — tried, reverted (compile blowup)

`match_any` (`max.gpu.primitives.warp`, available since the mojo/max split
brought `mojo==1.0.0`) returns a bitmask of every warp lane whose value
matches the calling lane's — verified to behave exactly like CUDA's
`__match_any_sync`. The standard "warp-aggregated atomics" technique groups
lanes by their target address this way, sums within each group via
`shuffle_idx`, and has one leader lane per group issue a single atomic —
verified correct in isolation before touching real code.

Reverted because of compile time, not correctness: `_atomic_add_at`
(`_common.mojo`) is `@always_inline` and called once per splat corner per
component — tricubic 3D alone is 64 corners x 2, doubled again by
`SCATTER_COARSEN_CUBIC`. Every one of those 100+ call sites in a kernel got
the full leader-election-and-shuffle loop inlined into it instead of one
instruction, and the resulting kernel didn't finish compiling within 150s
even for the smallest possible test case. A viable version would need to
shrink what's inlined per call site — e.g. drop `@always_inline` so it
compiles once as a real function, or gather a pixel's corner contributions
and reduce once per pixel instead of once per corner. Not attempted.

## Block-local, warp-merged and separable scatter for insertion — tried on Apple M4 Pro (slower)

Issue #135. Three exact variants of the slice insertion, all matching the
per-pixel kernel to ~1e-6 relative (float32 reordering) and passing the test
suite on MPS (code in commit fe4edac on branch `insertion-block-reductions`,
since removed). Box 256, 512 random poses
(per-pixel: linear 20.9 ms, cubic 131.7 ms):

| variant | linear | cubic |
|---|---|---|
| `block`: 8x8 pixel tile per block, dense shared subgrid of its stencils' bounding box, one global atomic per touched cell | 0.31x | 0.63x |
| `warp`: pairs of adjacent lanes merge overlapping stencil corners via shuffles, one atomic per voxel | 0.75x | 0.63x |
| `sep`: per-pixel atomics, stored addresses computed once per axis | 1.05x | 1.06x |

Why reductions don't pay on Apple GPUs:

- Contention isn't the cost: 512 *identical* poses (every slice hits the same
  voxels) run as fast as 512 random ones (linear 19.9 vs 20.9 ms, cubic 123 vs
  132 ms). Apple's device atomics absorb same-address contention.
- The global writes are a bounded share: with every atomic removed
  (computing but not writing) linear drops only to 16.9 ms and cubic to
  69.8 ms, so the best any reduction could do is ~1.2x / ~1.9x. Plain racy
  stores instead of atomics: 1.05x / 1.37x.
- Metal has no float atomic add on threadgroup memory (Mojo's `fetch_add` on
  a shared pointer crashes Metal's compiler), only a weak compare-exchange, so
  shared accumulation is a CAS loop. Stage timings of `block` (linear):
  sample 2.1 ms, + bounding-box reduction and barrier 10.8 ms, + shared splat
  27.0 ms, + flush 55.4 ms.

Metal notes: `barrier` is `max.gpu.sync.barrier`; `ctx.stream()` and
`DeviceFunction.get_attribute` are unimplemented on Metal; declare a kernel's
block size with `MAX_THREADS_PER_BLOCK_METADATA` (Metal's
`max_total_threads_per_threadgroup`).

On CUDA, where shared float atomics are native and contended global atomics
serialise, `block` may well win; not measured.

## Insertion on Apple GPUs: what does pay — shipped as optimisation levels

Profiling the per-pixel insertion on an M4 Pro (`xctrace` Metal System Trace,
ablations, AIR dumps) found the time in index arithmetic and in the order the
atomics hit memory, not in contention. Three fixes ship as cumulative
compile-time levels of the insertion kernels (`OPT_*` in `_mojo/_device.mojo`),
the highest by default; the private `TORCH_FOURIER_SLICE_GPU_OPT` picks one for
`benchmarks/bench_insertion_opt_levels.py`, which times them interleaved:

1. **Fast divmod.** Apple GPUs have no integer divider; splitting the flat
   thread index into (image, pose, y, x) cost ~4.3 ms of a 19.4 ms kernel
   (32-bit `//` is no cheaper). `DeviceDivisors` precomputes magic multipliers
   on the host (multiply-high, add, shift; exact for indices < 2^31, larger
   launches fall back to level 0).
2. **2D tiles (slices).** A block takes an 8 x 32 pixel tile of one slice
   instead of 256 consecutive pixels of a row-major flat index, so a warp's
   atomics land in a compact patch of the volume. Tile width 4–16 is best;
   block size (64–512) doesn't matter.
3. **Separable addresses (linear).** For stencils off the Hermitian planes and
   the wrap (mirroring negative-x samples to their conjugate), stored
   indices are computed once per axis (`_scatter_gpu.mojo`). Doesn't help
   cubic, so cubic keeps the generic splat.

Speedup over level 0, box/poses, median of interleaved runs:

| case | L1 | L2 | L3 |
|---|---|---|---|
| slice linear 128/64 | 1.06x | 1.08x | 1.24x |
| slice linear 128/512 | 1.08x | 1.22x | 1.37x |
| slice linear 256/64 | 1.04x | 1.14x | 1.25x |
| slice linear 256/512 (20.8 → 15.0 ms) | 1.08x | 1.22x | 1.38x |
| slice cubic 128/64 | 1.04x | 1.27x | 1.27x |
| slice cubic 128/512 | 1.04x | 1.30x | 1.30x |
| slice cubic 256/64 | 1.03x | 1.27x | 1.27x |
| slice cubic 256/512 (131.6 → 103.3 ms) | 1.03x | 1.27x | 1.27x |
| lines 3D/2D, box 256, 512/4096 | 0.98–1.09x | | |

Lines are sub-millisecond and dominated by fixed costs; they don't change.
After level 3 both slice kernels run at ~30 G float atomics/s (cubic 3.2e9
atomics in 103 ms, linear 0.4e9 in 15 ms): they are now atomic-throughput
bound, so further gains need fewer atomics (a gather formulation), not cheaper
arithmetic. The runtime (not unrolled) z loop of the cubic stencil avoids
spills from 192 unrolled atomics.
