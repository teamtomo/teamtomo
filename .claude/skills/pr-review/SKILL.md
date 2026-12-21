---
name: pr-review
description: Review a teamtomo change for correctness and for how it fits the library (reuse, package layer, sibling APIs, conventions). Use when reviewing a teamtomo PR, branch or diff.
---

# PR review

Review a change on two axes: is it **correct**, and is it **folded in** to the
library rather than **patched on** top of it. Agents reliably check the first
and forget the second, so give integration the same weight. A small patch that
fits the existing structure is good: it is easy to review. Flag a patch only
when it duplicates, works around or diverges from code the library already
has.

The target is a PR number (`gh pr view N`, `gh pr diff N`), a branch, or, with
no argument, the current branch against `main` of `teamtomo/teamtomo` (find
its remote with `git remote -v`, then `git diff <remote>/main...HEAD`).

## Steps

1. **Read the change in context.** Read the PR description, every changed
   file in full (not only the hunks), the package's `__init__.py` and the
   test modules for the changed code. Done when you can say, for each changed
   file, what the surrounding module already does.
2. **Find the neighbours.** Get an overview of the library from CLAUDE.md
   "Layout" and `grep -H '^description' packages/*/*/pyproject.toml`. For
   every new function, class, helper or parameter in the diff, use it to pick
   where an equivalent would live, then search there: those packages'
   `__all__`, the touched package's other modules, and a `grep` of the
   workspace for the concept (e.g. `fftfreq`, `dft_center`, `circle`,
   `_mask`). Done when each new definition has either an existing owner (a
   path) or "none found" with the search terms you used.
3. **Trace the changed code.** For every changed code path, run concrete
   inputs through it by hand: an even and an odd size, a batched input, the
   edge cases its docstring allows. If the change is checked out, run the
   touched packages' tests (`uv run pytest packages/<layer>/<package>`). Done
   when each path either holds or has a finding with the input that breaks it.
4. **Apply every rule below** to every changed file.
5. **Report.**

## Rules

### Correctness

- **Contract.** The code does what its docstring and the PR description
  claim, for every shape, dtype and batch size the signature accepts; inputs
  it cannot handle raise a `ValueError` rather than give a silently wrong
  result.
- **Axes and rotations.** zyx everywhere, rotations act on column vectors
  (CLAUDE.md "Conventions"). Watch for xyz order, transposed rotation
  matrices and swapped shape tuples.
- **Fourier.** CONTRIBUTING "Fourier conventions": `image_shape` passed
  alongside rfft tensors, `s=` on every inverse rfft, shifts around the
  `n // 2` center.
- **Device.** Primitives run on their input's device and never create tensors
  on a default device; check every `torch.zeros`, `arange`, `tensor` and
  `linspace` for `device=`.
- **Tests.** New behaviour has a test that would fail without the change, and
  Fourier code is tested on an even and an odd size.

### Integration

- **Reuse.** A helper that duplicates one in a primitive, a utils package or a
  sibling module should call that one, or extend it if it is missing a case.
- **Layer.** A generic image operation written inside an algorithm package
  belongs in a primitive; primitives depend only on other primitives and
  utils. Moving it can be a follow-up PR.
- **Extend the abstraction.** A special-case branch, a flag threaded through
  several layers, or a parallel copy of an existing function usually means the
  existing function should take the case.
- **Sibling consistency.** Argument names and order (`image_shape`, `rfft`,
  ...), batching, device handling and return shapes match the sibling
  functions in the package and in the primitives it builds on.
- **Tests folded in.** New tests join the existing test module, per CLAUDE.md
  "Tests".

### Housekeeping

- **Comments and docstrings** follow CLAUDE.md "Conventions": comments state
  the why, not the history; exported functions have numpy-style docstrings
  that document every parameter.
- **Dependencies.** A changed `pyproject.toml` dependency comes with an
  updated `uv.lock`.
- **Kernels.** A change to `_mojo/`, `_backend/`, `_mojo_backend/` or the
  pinned `mojo` / `max` versions says in the PR which GPUs it was tested on
  (CONTRIBUTING, "Testing the Mojo kernels on a GPU").

## Report

Findings ranked most severe first: wrong results, then structural
integration issues, then housekeeping. Each one gives the location, the
axis (correctness, integration, housekeeping), what is wrong, and a
suggested direction. For a correctness finding, give the input that breaks
it; for an integration finding, the existing code it should fold into (path
and name) and whether it belongs in this PR or a follow-up. Suggest; do not
edit code. Close with one line on what is solid, and say so plainly if
nothing needs to change.
