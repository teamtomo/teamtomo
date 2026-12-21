---
name: integration-review
description: Review how a change fits the teamtomo library (reuse, package layer, consistency with sibling code). Use when reviewing a teamtomo PR or branch.
---

# Integration review

Review whether a change is **folded in** to the library or **patched on** top of
it. A small patch that fits the existing structure is good: it is easy to
review. Flag a patch only when it duplicates, works around or diverges from
code the library already has. Correctness bugs are out of scope; leave them
out.

The target is a PR number (`gh pr view N`, `gh pr diff N`), a branch, or, with
no argument, the current branch against `main` of `teamtomo/teamtomo` (find
its remote with `git remote -v`, then `git diff <remote>/main...HEAD`).

## Steps

1. **Read the change in context.** Read every changed file in full, not only
   the hunks, and the package's `__init__.py`. Done when you can say, for each
   changed file, what the surrounding module already does.
2. **Find the neighbours.** Get an overview of the library from CLAUDE.md
   "Layout" and `grep -H '^description' packages/*/*/pyproject.toml`. For
   every new function, class, helper or parameter in the diff, use it to pick
   where an equivalent would live, then search there: those packages'
   `__all__`, the touched package's other modules, and a `grep` of the
   workspace for the concept (e.g. `fftfreq`, `dft_center`, `circle`,
   `_mask`). Done when each new
   definition has either an existing owner (a path) or "none found" with the
   search terms you used.
3. **Apply every rule below** to every changed file.
4. **Report.**

## Rules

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
- **Conventions.** CLAUDE.md "Conventions" (including its comment rule) and
  CONTRIBUTING "Fourier conventions".
- **Tests.** New tests are folded into the existing test module, per CLAUDE.md
  "Tests".

## Report

Findings ranked most structural first. Each one gives the location, what
diverges, the existing code it should fold into (path and name), a suggested
direction, and whether it belongs in this PR or a follow-up. Suggest; do not
edit code. Close with one line on what fits well, and say so plainly if
nothing needs to change.
