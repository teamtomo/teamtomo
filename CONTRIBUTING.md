# Contribution Guidelines for TeamTomo

Welcome to TeamTomo, and thanks for your interest in contributing!

The following document is a set of guidelines for contributing to TeamTomo and its packages which are hosted through the [TeamTomo Organization](https://github.com/teamtomo) on GitHub. TeamTomo is a open, volunteer-based consortium of scientists and researchers contributing core infrastructure for cryo-EM/ET computational methods development.

We aim to build up community, not barriers, so these are not strict rules. Please feel free to propose changes to this document through a pull request.

## Table of Contents

* [Scope of TeamTomo](#scope-of-teamtomo)
* [Join our Zulip chat for open discussions](#join-our-zulip-chat-for-open-discussions)
* [Migrating an existing package to TeamTomo](#migrating-an-existing-package-to-teamtomo)
* [Adding a new package to TeamTomo](#adding-a-new-package-to-teamtomo)
* [Pull requests and review processes](#pull-requests-and-review-processes)
* [Feature requests and additions](#feature-requests-and-additions)
* [Fourier conventions](#fourier-conventions)
* [Testing the Mojo kernels on a GPU](#testing-the-mojo-kernels-on-a-gpu)
* [Apple Silicon (MPS) pitfalls](#apple-silicon-mps-pitfalls)

🚧 More topics and guides to come! 🚧

### Scope of TeamTomo

TeamTomo is common cryo-EM/ET computational infrastructure built by developers, for developers. The scope of TeamTomo includes image processing routines specific to cryo-EM/ET (primitives), such as CTF calculations, as well as more complex data processing steps (algorithms), such as motion estimation from raw movies. TeamTomo also supports I/O package for handling data specific to cryo-EM/ET. Visualisation packages (viz), such as plots of particle orientation distributions, live alongside them.

Note that the scope of TeamTomo does not extend to fully-fledged programs like tomogram reconstruction program which takes in unaligned tilt frames, some metadata file, and outputs a volume. We want to enable scientists with the _individual computational pieces_ (primitives/algorithms/io) for building exciting tools and programs for cryo-EM/ET rather than re-inventing data processing pipelines.

If you've built something cool using TeamTomo, please let us know! We'd love to assemble a showcase of research that open science and common infrastructure enables. If you have some functionality to contribute to TeamTomo or an idea to add, please continue reading.

### Join our Zulip chat for open discussions

TeamTomo uses [Zulip](https://zulip.com) as a messaging service for code questions, open discussions, and project development planning. If you want to start contributing to TeamTomo, [our Zulip channel](https://imagesc.zulipchat.com/#narrow/channel/426493-TeamTomo) is the best place to start.

[imagesc.zulipchat.com/#narrow/channel/426493-TeamTomo](https://imagesc.zulipchat.com/#narrow/channel/426493-TeamTomo)

### Migrating an existing package to TeamTomo

If you've developed a package you think is in-scope for TeamTomo, please follow the [existing package migration](notes/migrate-existing-repo.md) guide and open a pull request to add a new package into the monorepo.

_Note: if this is an I/O package, please reach out on Zulip for creating a new repo under the organization._

### Adding a new package to TeamTomo

If you're looking to add a new package to TeamTomo, again the first place to start is the Zulip channel. Once there's a clear plan in place, follow the guide [creating a new TeamTomo package](notes/create-new-package.md) and open a new pull request

### Pull requests and review processes

Before opening a pull request, make sure it passes CI locally: run `pre-commit` (formatting, linting, type checks) and, if you changed a package's dependencies, regenerate `uv.lock`. See [_Before opening a pull request_](README.md#before-opening-a-pull-request) in the README for the exact commands.

🚧 More to come 🚧

### Feature requests and additions

🚧 Under construction 🚧

### Fourier conventions

`rfft` halves the last axis to `n // 2 + 1` columns, so widths `2k` and `2k + 1` give the same number of columns. The real space shape can't be recovered from an rfft tensor, and assuming an even width gives silently wrong frequencies for odd sizes. Code in TeamTomo follows these rules:

1. A function that takes a DFT or rfft tensor and needs its frequencies also takes `image_shape`, the real space shape before the transform, as in `torch_grid_utils.fftfreq_grid(image_shape, rfft, ...)`. A more specific name such as `patch_shape` is fine.
2. Never work out a real space width from an rfft as `2 * (w_rfft - 1)`.
3. Every `torch.fft.irfft`, `irfft2` and `irfftn` call passes `s=`.
4. Code that only supports even (or square/cubic) sizes checks its input and raises a `ValueError` instead of guessing.

The center of an axis of length `n` is index `n // 2` for either parity, which is where `fftshift` puts DC. To transform an array centered at `n // 2`, `ifftshift` it before the forward FFT and `fftshift` the result of the inverse FFT:

```python
dft = torch.fft.rfftn(torch.fft.ifftshift(image, dim=(-2, -1)), dim=(-2, -1))
...
image = torch.fft.irfftn(dft, s=image_shape, dim=(-2, -1))
image = torch.fft.fftshift(image, dim=(-2, -1))
```

For even `n` the two shifts are the same; for odd `n` they differ by one pixel. Test new Fourier code on both an even and an odd size.
### Testing the Mojo kernels on a GPU

`torch-fourier-slice` and `torch-image-interpolation` run on Mojo kernels, which
have separate GPU code paths for CUDA and for Metal. CI has no GPU: it builds
and tests the CPU kernels only, and every GPU test is skipped there (the `-rs`
summary of the test job lists them). A change to either package's `_mojo/`
sources, to the Python code that launches the kernels (`_backend/` and
`_mojo_backend/`), or to the pinned `mojo` / `max` versions therefore needs a
run on real hardware before it is merged. Say in the pull request which of the
runs below you did, and on what GPU.

Run each package from the repository root. The root pytest configuration turns
warnings into errors, so a fallback from the kernels to the plain-torch
`"reference"` backend fails the run:

```bash
uv run pytest -rs packages/primitives/torch-fourier-slice
uv run pytest -rs packages/primitives/torch-image-interpolation
```

* **One CUDA GPU.** Run the two commands as they are. No test should be skipped
  for "no CUDA device" or "needs the Mojo kernels".
* **Two or more CUDA GPUs.** Make at least two visible
  (`CUDA_VISIBLE_DEVICES=0,1`). The `test_multi_gpu.py` /
  `test_image_interpolation_multi_gpu.py` tests then run the kernels on
  `cuda:1`. They skip with "needs ... two CUDA devices" otherwise, so check
  the skip summary.
* **Apple Silicon (Metal).** Run the two commands on a Mac with an `mps`
  device. With Xcode 26 or newer, first install the Metal Toolchain
  (`xcodebuild -downloadComponent MetalToolchain`); without it every Metal
  build fails.
* **No GPU, no Mojo.** Windows, Intel macOS and older Linux systems run the
  plain-torch `"reference"` backends. To check that the dependent packages work on them:

  ```bash
  TORCH_FOURIER_SLICE_BACKEND=reference TORCH_IMAGE_INTERPOLATION_BACKEND=reference \
      uv run pytest packages/algorithms/torch-2dtm packages/algorithms/torch-fit-in-map
  ```

The first run after a change to a `.mojo` file recompiles the kernels (about
half a minute per package). If `mojo` cannot find the CUDA assembler, point it
at one: `export MODULAR_NVPTX_COMPILER_PATH=$(command -v ptxas)`.

Timing a kernel on a GPU needs some care: warm it up for a few hundred
milliseconds first (idle GPUs run at reduced clocks), call
`torch.cuda.synchronize()` before stopping the clock, and compare the torch
backend on the CPU with at most 12 intra-op threads, where
`torch.nn.functional.grid_sample` does not yet slow down for small inputs.

### Apple Silicon (MPS) pitfalls

PyTorch's `mps` backend is missing some operators and gets a few others wrong
without raising. The list below was rechecked in December 2026 on an Apple M4
Pro (macOS 15.6) with torch 2.10.0, the version in `uv.lock`. Re-run the check
before relying on an entry with a newer torch.

* **Run with `PYTORCH_ENABLE_MPS_FALLBACK=0`** (or leave it unset, which is the
  default). With the fallback on, an unsupported operator silently runs on the
  CPU, which hides it and can make a run 10-100x slower. With it off, the
  operator raises `NotImplementedError` and names itself.
* **Missing operators.** There is no float64 on MPS, and `torch.linalg.lstsq`,
  `torch.linalg.eigh`, `grid_sampler_3d_backward` (the gradient of a 3-D
  `grid_sample`) and `torch.gather` on complex tensors all raise. Solve small
  linear systems on the CPU (in float64 if needed) and move the result back;
  gather a complex tensor through its `torch.view_as_real` view.
* **Very large reductions can be silently wrong.** `a @ a.T` with `a` of shape
  `(17, 24_000_000)` in float32 had a maximum relative error of about 90%.
  Accumulate such products over chunks of the long dimension, in float64 on the
  CPU, and check against the CPU on a smaller case.
* **`einsum` / `bmm` with a conjugate view are wrong.** `torch.bmm(a.conj(), b)`
  and the matching `einsum` return wrong values when `a.conj()` is a lazy view
  (`is_conj()` is `True`). Call `.resolve_conj()` first, or use `@`.
* **The allocator keeps memory.** Freed tensors stay in PyTorch's cache; call
  `torch.mps.empty_cache()` between large evaluations, or run long sweeps as
  separate processes.

Two problems seen on torch 2.9.1 did not reproduce on 2.10.0: `topk` failing
for `k > 16`, and boolean-mask indexing of large tensors returning different
element counts for the same mask. If something looks wrong on MPS, compare
against the CPU before anything else.
