# Release Instructions

## How releases work

A release is driven by one tag. Pushing `teamtomo@vX.Y.Z` starts the `Deploy` workflow, which:

1. Resolves the tag, checks it is on `main`, and waits for all three CI legs to pass.
2. Builds and tests **every** publishable package, verifying each artifact's version and metadata.
3. Stops at a gate. If any package failed, **nothing is published**.
4. Publishes every component package to PyPI, then the `teamtomo` meta-package.
5. Creates the per-package `<package>@vX.Y.Z` tags and GitHub Releases.

Per-package tags are records and only created after a successful upload, so a tag existing means that version really did ship.

## Coordinated release (all packages)

```bash
git checkout main
git pull upstream main

./scripts/coordinated_release.sh v0.6.0 --dry-run   # check without tagging
./scripts/coordinated_release.sh v0.6.0
```

The script refuses to tag unless the following conditions are met:

- Current working tree is clean,
- `HEAD` matches `upstream/main` (with remote `upstream` referencing teamtomo/teamtomo),
- All three CI legs are green,
- No tags for the desired version already exist,
- No package declares a direct URL dependency, and
- Every package exists on PyPI with the target version still free
  (see [Adding a new package](#adding-a-new-package) for first releases).

## Single package release

For an independent patch release (see `package-versioning-policy.md`), push that package's tag directly:

```bash
git tag -a torch-ctf@v0.6.1 -m "Release torch-ctf@v0.6.1"
git push upstream torch-ctf@v0.6.1
```

`Deploy` runs in single-package mode: it builds, tests and publishes only that package.

## Before a release

Run the preflight and fix anything it reports:

```bash
# On demand, from the Actions tab: "Release Check", with the target version.
# Or locally:
uv run --no-project --python ">=3.11" python .github/scripts/release_preflight.py 0.6.0
```

**Rehearse final releases with a release candidate first.**
Cut `vX.Y.Zrc1`, confirm every package landed, then cut `vX.Y.Z`.
A release candidate exercises the identical code path against real PyPI, and pre-releases are ignored by default `pip install`.

### Adding a new package

A package that has never been published needs a **pending publisher** registered on
PyPI *before* its first upload, otherwise the upload fails with
`400 Non-user identities cannot create new projects`, which `skip-existing` does not mask.
At <https://pypi.org/manage/account/publishing/>:

| Field | Value |
| --- | --- |
| Owner | `teamtomo` |
| Repository | `teamtomo` |
| Workflow | `deploy.yml` |
| Environment | *(leave blank)* |

The preflight lists every package that still needs this.

**Only one new package can be pending at a time.**
PyPI allows a single pending publisher per owner, repository, workflow and environment
([pypi/warehouse#16920](https://github.com/pypi/warehouse/issues/16920)), and every
TeamTomo package shares all four.
PyPI refuses a second registration until the first one has been used by an upload, which
turns it into a normal publisher and frees the slot.
With several new packages, bootstrap them during the release candidate:

1. Register a pending publisher for one new package.
   Copy the project name from its `pyproject.toml`: a pending publisher with a misspelled
   name is still used by the next upload, creates an empty project under the wrong name,
   and fails the upload with the same 400. Delete that project to undo it.
2. Cut the release candidate with `--new-packages-registered` (see below).
   That package publishes. The other new packages fail with the 400 above, so the
   `teamtomo` meta-package and the Record job are skipped.
3. For each remaining new package, register its pending publisher, then rerun its failed
   `Publish <package>` job (`gh run rerun --job <job-id>`).
   GitHub reruns the dependent jobs too, so once the last package publishes, the
   meta-package and Record run.

A pending publisher does not create the project, so a new package keeps returning 404
on PyPI until its first upload, and the preflight fails on it.
Pass `--new-packages-registered` to `coordinated_release.sh` or `release_preflight.py`
(or tick the matching box in "Release Check") to report these packages as warnings
instead of failures.

### Holding a package back

Set the following in that package's `pyproject.toml`.
It will still be tested, but will not be tagged or published:

```toml
[tool.teamtomo]
publish = false
```

Keep a held-back package in the root `dependencies` if an earlier version is on PyPI:
`pip install teamtomo` then resolves to that version.
Deploy tests the `teamtomo` meta-package by running every package's tests with only the
root dependencies installed, so removing it from there fails that step.
A package that has never been published cannot be in the root `dependencies` while held
back, because `pip install teamtomo` would not resolve.

## CITATION.cff

The author list is refreshed by the `Update CITATION authors` workflow, which runs monthly and opens a pull request.
It is deliberately **not** part of the release path: it used to run mid-release and could abort a release before any package was tagged.
