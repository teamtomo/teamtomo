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
* [Testing the Mojo kernels on a GPU](#testing-the-mojo-kernels-on-a-gpu)

🚧 More topics and guides to come! 🚧

### Scope of TeamTomo

TeamTomo is common cryo-EM/ET computational infrastructure built by developers, for developers. The scope of TeamTomo includes image processing routines specific to cryo-EM/ET (primitives), such as CTF calculations, as well as more complex data processing steps (algorithms), such as motion estimation from raw movies. TeamTomo also supports I/O package for handling data specific to cryo-EM/ET.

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

### Testing the Mojo kernels on a GPU

`torch-fourier-slice` and `torch-image-interpolation` run on Mojo kernels, which
have separate GPU code paths for CUDA and for Metal. CI has no GPU: it builds
and tests the CPU kernels only, and every GPU test is skipped there (the `-rs`
summary of the test job lists them). A change to either package's `_mojo/`
sources, to the Python code that launches the kernels (`_backend/` and
`_mojo_backend/`), or to the pinned `mojo` / `max` versions therefore needs a
run on real hardware before it is merged. Say in the pull request which of the
runs below you did, and on what GPU.

Run each package from the repository root with its own pytest configuration,
which turns warnings into errors, so a silent fallback to the torch backend
fails the run:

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
* **No GPU, no Mojo.** The torch backends are what Windows, Intel macOS and
  older Linux systems run. To check that the dependent packages work on them:

  ```bash
  TORCH_FOURIER_SLICE_BACKEND=torch TORCH_IMAGE_INTERPOLATION_BACKEND=torch \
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
