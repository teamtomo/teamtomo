# Interleaved A/B: package vs oracle (`tests/_oracle.py`)

Apple M4 Pro (10 performance cores, 24 GB), torch 2.10.0, idle machine (load
average 2.2 at start), December 2026. `benchmarks/bench_ab.py --pairs 5`, tfs
backend `auto` (Mojo insertion). Tomogram: 128 x 1024 x 1024 slab from 41 x
1024^2 images, `sidelength=64` (512 patches of 96^3), oracle 16 patches at a
time, package at the default `max_memory_gb`. Subvolumes: 48 of 96^3.

| case | device | oracle (median s) | package (median s) | speed-up (median, range) |
|---|---|---:|---:|---|
| tomogram slab | CPU | 17.98 | 11.77 | 1.52x (1.52-1.53) |
| tomogram slab | MPS | 3.12 | 1.77 | 1.76x (1.75-1.77) |
| 48 subvolumes | CPU | 1.68 | 1.16 | 1.45x (1.45-1.47) |
| 48 subvolumes | MPS | 0.43 | 0.24 | 1.79x (1.71-1.83) |
