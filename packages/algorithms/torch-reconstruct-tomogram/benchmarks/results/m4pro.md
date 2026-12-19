# Package vs reference, and the `max_memory_gb` sweep

Apple M4 Pro (10 performance cores, 24 GB), torch 2.10.0, torch-fourier-slice
backend `auto` (Mojo insertion), December 2026, no other user process above
50% CPU (macOS services aside):

    uv run python benchmarks/bench.py --devices cpu mps --max-memory-gb 0.5 1 2 4 8

Median of 3 calls after a warm-up. Tomogram: 128 x 1024 x 1024 slab from 41 x
1024^2 images, `sidelength=64` (512 patches in 192^3 boxes), reference 16
patches at a time. Subvolumes: 48 of 96^3, reference all at once. Peak memory
is above the loaded images and includes the output (0.5 GB for the slab).

| case | device | implementation | max_memory_gb | time (s, median) | range (s) | speed-up | peak memory (GB) |
|---|---|---|---:|---:|---:|---:|---:|
| tomogram | cpu | reference |  | 18.46 | 18.44-18.47 | 1.00x | 2.40 |
| tomogram | cpu | package | 0.5 | 12.97 | 12.97-13.02 | 1.42x | 1.46 |
| tomogram | cpu | package | 1 | 12.51 | 12.43-12.57 | 1.47x | 2.19 |
| tomogram | cpu | package | 2 | 12.13 | 12.03-12.15 | 1.52x | 3.45 |
| tomogram | cpu | package | 4 | 12.20 | 12.00-12.29 | 1.51x | 6.24 |
| tomogram | cpu | package | 8 | 12.11 | 12.07-12.21 | 1.52x | 11.36 |
| tomogram | mps | reference |  | 3.14 | 3.13-3.17 | 1.00x | 1.49 |
| tomogram | mps | package | 0.5 | 1.73 | 1.72-1.76 | 1.82x | 1.49 |
| tomogram | mps | package | 1 | 1.68 | 1.67-1.71 | 1.87x | 1.90 |
| tomogram | mps | package | 2 | 1.68 | 1.67-1.73 | 1.86x | 2.88 |
| tomogram | mps | package | 4 | 2.70 | 1.80-3.37 | 1.16x | 4.85 |
| tomogram | mps | package | 8 | 7.89 | 4.55-28.11 | 0.40x | 11.96 |
| subvolumes | cpu | reference |  | 1.69 | 1.65-1.69 | 1.00x | 5.58 |
| subvolumes | cpu | package | 0.5 | 1.27 | 1.26-1.27 | 1.33x | 0.95 |
| subvolumes | cpu | package | 1 | 1.24 | 1.24-1.25 | 1.36x | 1.67 |
| subvolumes | cpu | package | 2 | 1.21 | 1.21-1.22 | 1.40x | 2.93 |
| subvolumes | cpu | package | 4 | 1.16 | 1.16-1.18 | 1.46x | 3.66 |
| subvolumes | cpu | package | 8 | 1.17 | 1.17-1.17 | 1.45x | 3.67 |
| subvolumes | mps | reference |  | 0.30 | 0.30-1.04 | 1.00x | 2.76 |
| subvolumes | mps | package | 0.5 | 0.19 | 0.17-0.19 | 1.62x | 1.12 |
| subvolumes | mps | package | 1 | 0.18 | 0.18-0.20 | 1.64x | 1.40 |
| subvolumes | mps | package | 2 | 0.18 | 0.17-0.20 | 1.66x | 2.26 |
| subvolumes | mps | package | 4 | 0.17 | 0.17-0.22 | 1.79x | 2.81 |
| subvolumes | mps | package | 8 | 0.17 | 0.16-0.22 | 1.81x | 2.81 |

The CPU tomogram rows other than 8 GB come from a second run: another job
overlapped the first run's reference and 0.5-1 GB rows, and a third the second
run's 8 GB row. The 48 subvolumes fit in one chunk from 4 GB up.

Time plateaus by 1-2 GB: past it, chunks only cost memory. On MPS, 4 and 8 GB
are slower and erratic (the 24 GB of unified memory comes under pressure), so
the default stays at 2 GB.
