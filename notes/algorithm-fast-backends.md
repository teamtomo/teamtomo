# Testing fast implementations against a spec

A package with a Mojo backend has two implementations to keep in step: the
Mojo kernels, and the torch fallback that runs where a kernel can't. Both
change over time (the fallback is rewritten for speed too), and either can
drift from the behaviour the package promises. Testing one against the other
doesn't show which one drifted.

So keep a **spec**: the classic plain-torch implementation, written to be
read, and test each implementation against it.

## The spec

- Plain torch over public primitives, one step per pass: nothing fused,
  pruned or chunked.
- It lives in the package's tests (`tests/_spec.py`), not in the package.
- It stays frozen. A change of behaviour (a bug fix, a new option) goes into
  the spec in the same PR as into the implementations, with a behaviour test
  that pins it.
- It is not ground truth: it can be wrong like any code. Behaviour tests (a
  point comes out at the right voxel, odd sizes stay centred, ...) stay the
  main check of correctness; the spec catches drift.
- It is called the spec, not the reference, because "reference" already
  names the primitives' plain-torch backend.

## Parity tests

- Expected values: the spec on the CPU, with every primitive on its
  `"reference"` backend.
- Each implementation (Mojo on each device it supports, the torch fallback on
  each device) must match it to float32 rounding, e.g. within
  `1e-4 * max|spec|`, in values and in first-order gradients with respect to
  the inputs users differentiate.
- One case matrix (a dict of arguments per case) shared by all the checks.
  When an option is added, add a case, and the behaviour to the spec.
- An implementation that isn't available is skipped with a reason, and
  warnings are errors, so a silent fallback fails the run.

## Layout

```
src/<package>/            # public functions; Mojo kernels with a torch fallback
tests/
  _spec.py                # the spec
  test_<package>.py       # behaviour tests, run on every implementation
  test_spec_parity.py     # case matrix x implementation x device, against the spec
benchmarks/
  bench.py                # time and peak memory of each implementation and the spec
```

Benchmarks are not run in CI. Keep the script so they can be rerun: a PR that
changes an implementation pastes its numbers (CPU and one GPU). Stored results
are only a snapshot of one machine.

torch-reconstruct-tomogram has this layout (#334), with one implementation in
plain torch.
