# TeamTomo monorepo

`AGENTS.md` is a symlink to this file, so every agent reads the same
instructions.

A uv workspace of PyTorch packages for cryo-EM/ET. Read [README.md](README.md)
(setup) and [CONTRIBUTING.md](CONTRIBUTING.md) (scope, PRs, GPU testing) first;
guides for adding or migrating a package are in [notes/](notes/).

## Commands

```bash
uv sync --all-extras --all-packages                  # install every package + dev/test deps
uv run pytest packages/primitives/torch-ctf          # test one package (from the repo root)
uv run --group dev pre-commit run --files <files>    # ruff, ruff-format, mypy, typos, validate-pyproject
uv lock                                              # after changing any pyproject.toml dependency
```

CI runs `uv sync --locked`, so a stale `uv.lock` fails it.

## Layout

- `packages/primitives/`: single image-processing operations (CTF, Fourier
  slice, interpolation, filters, ...).
- `packages/algorithms/`: multi-step processing built on the primitives.
- `packages/utils/`: shared helpers (e.g. `teamtomo-basemodel`).
- `packages/io/`: file I/O packages, as they move in from their own repos.
- `packages/viz/`: plotting and visualisation (e.g.
  `teamtomo-orientation-distribution`).
- `packages/skel/`: the template for a new package
  ([notes/create-new-package.md](notes/create-new-package.md)).

Each package has its own `pyproject.toml`, `src/<name>/` and `tests/`.

## Conventions

- Coordinates and array axes are zyx. Rotations are 3x3 matrices that act on
  zyx column vectors (`R @ v`).
- Primitives run on the device of their input tensors and never choose a
  device themselves.
- Follow the package's existing style: numpy-style docstrings, type hints,
  `__all__`.
- Let names and small functions carry the meaning, so few inline comments are
  needed. A comment states the why, an invariant, or the idea behind hard math
  or indexing, and reads true to someone who never saw an earlier version of
  the code; the story of how the code got there goes in the commit message.
  Public functions keep full docstrings.
- `torch-fourier-slice` and `torch-image-interpolation` have Mojo kernels with
  torch fallbacks. CI has no GPU; how to test a kernel change on CUDA or Metal
  is in CONTRIBUTING, "Testing the Mojo kernels on a GPU".
- On Apple Silicon run with `PYTORCH_ENABLE_MPS_FALLBACK=0`, and read
  CONTRIBUTING, "Apple Silicon (MPS) pitfalls", before trusting an MPS result.

## Tests

Before adding a test, read the package's whole test module. Where the new case
fits what is there, fold it in: a case in an existing parametrization, a method
in the class that already tests that function, the module's fixtures and
synthetic-data helpers. Add a new test, helper or class when nothing fits.

- Put imports at the top of the module (lazy imports only for optional
  dependencies).
- Confirm each new test goes red without your change.

## Issues

Issues live on `teamtomo/teamtomo`. A clone usually has a fork as `origin`, so
pass `--repo teamtomo/teamtomo` to `gh`. Reading is fine; never create,
comment on, label, edit or close an issue without the user's consent.

## Pull requests

Branch from `main` on a fork and open the PR against `teamtomo/teamtomo`.
Run pre-commit and the affected packages' tests first. Keep the description
short: what changed, why, and anything a reviewer must know (for a kernel
change, which GPUs you tested on).

Write the title and description as in
[.claude/skills/pr-description/SKILL.md](.claude/skills/pr-description/SKILL.md),
and review a change as in
[.claude/skills/pr-review/SKILL.md](.claude/skills/pr-review/SKILL.md).
