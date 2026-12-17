---
name: pr-description
description: House style for pull request descriptions in teamtomo. Use whenever writing or editing a PR title or body (gh pr create, gh pr edit, or drafting PR text), including draft PRs and PRs opened at the end of another task.
---

# PR descriptions: 2–3 sentences

A teamtomo PR description is **at most three sentences** of plain prose:

1. **What changed:** the change, in one sentence, naming the package.
2. **Why:** the motivation: the bug, issue, missing feature or cost it addresses.
3. **Results (only if relevant):** headline numbers with what they were measured on, e.g. "Insertion of 512 poses
   into 256³ goes from 41 ms to 12 ms on MPS (M4 Pro)." Include it for performance work, and leave it out when
   there is nothing measured.

The sentences can be merged when one says it all; never go past three.

## Also allowed, each on its own line after the prose

- `Closes #N` / `Part of #N` for linked issues.
- Any attribution footer that your harness or instructions require.

## Leave out

Headings, bullet lists, "Summary"/"Test plan"/"Changes" sections, file-by-file walkthroughs, restating the diff,
lists of tests run, and caveats that belong in review comments. Reviewers read the diff; the description says what
it is and why. If something needs more room (a benchmark table, a design discussion), post it as a PR comment or put
it in the linked issue, not in the description.

## Title

Use Conventional Commits with the package as scope, matching the repo's history, e.g.
`perf(torch-fourier-slice): block-local reductions for Mojo insertion`.

## Example (illustrative numbers)

> Replaces the `grid_sample`-based integer crop in `torch-subpixel-crop` with an indexing gather. The 3D nearest
> `grid_sample` is unsupported on MPS (#69) and dominated runtime on CPU. Cropping 20.5k 64² patches from 41×1024²
> images drops from 898 ms to 97 ms on CPU and now runs on MPS.
>
> Closes #69
