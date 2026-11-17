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
