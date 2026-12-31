# Release Instructions

## How releases work

A release is driven by one tag. Pushing `teamtomo@vX.Y.Z` starts the `Deploy` workflow, which:

1. Resolves the tag, checks it is on `main`, and checks that every CI leg passed.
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
- Every CI leg is green,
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
| Environment | `pypi-<package>`, e.g. `pypi-torch-so3` |

The preflight lists every package that still needs this.

Copy the project name from the package's `pyproject.toml`.
A pending publisher with a misspelled name is still used by the next upload, creates an
empty project under the wrong name, and fails the upload with the same 400.
Delete that project to undo it.

**An account can have at most three pending publishers.**
Each one becomes a normal publisher on its first upload, which frees its place.
With more than three new packages, either share them between maintainers, or:

1. Register the first three, and cut the release candidate with
   `--new-packages-registered` (see below).
   Those publish. The other new packages fail with the 400 above, so the `teamtomo`
   meta-package and the Record job are skipped.
2. Register the next three, then choose "Re-run failed jobs" on the Deploy run.
   Once the last package publishes, the meta-package and Record run.

Whoever registers a pending publisher becomes the project's only owner on PyPI.
Add the other maintainers after the first upload.

The environment is what lets several packages be pending at once: PyPI allows one pending
publisher per owner, repository, workflow and environment
([pypi/warehouse#16920](https://github.com/pypi/warehouse/issues/16920)).
Packages released before this was added have publishers with a blank environment, which
accept any environment. Leave those as they are.

To move a package that is already on PyPI into the monorepo, one of its owners adds the
same values, with the environment left blank, under the project's Settings > Publishing.

A pending publisher does not create the project, so a new package keeps returning 404
on PyPI until its first upload, and the preflight fails on it.
Pass `--new-packages-registered` to `coordinated_release.sh` or `release_preflight.py`
(or tick the matching box in "Release Check") to report these packages as warnings
instead of failures.

### Holding a package back

Packages in `packages/wip` are never published.
To hold back any other package, set the following in its `pyproject.toml`.
It will still be tested, but will not be tagged or published:

```toml
[tool.teamtomo]
publish = false
```

Keep a held-back package in the root `dependencies` if an earlier version is on PyPI:
`pip install teamtomo` then resolves to that version.
Remove one that has never been published, because `pip install teamtomo` would not resolve.
Deploy skips the tests of held-back packages, since the `teamtomo` meta-package may not
install them; CI still runs them.

## Mojo packages

The packages in `packages/mojo/` are published to the conda channel
[mojo-forge](https://prefix.dev/channels/mojo-forge) by `mojo-packages.yml`, separately
from the Python packages. Set the version in the package's `conda.recipe/recipe.yaml`,
merge, then push a tag with the same version:

```bash
git tag -a mojo-eerfile-v0.1.0 -m "Release the Mojo package eerfile 0.1.0"
git push upstream mojo-eerfile-v0.1.0
```

Before the first release of a package, claim its name at
<https://prefix.dev/channels/mojo-forge/claim>, which also allows the workflow to publish it:

| Field | Value |
|---|---|
| Package name | `<package>` |
| Owner | `teamtomo` |
| Repository | `teamtomo` |
| Workflow file | `mojo-packages.yml` |
| Environment | `mojo-forge` |

## CITATION.cff

The author list is refreshed by the `Update CITATION authors` workflow, which runs monthly and opens a pull request.
It is deliberately **not** part of the release path: it used to run mid-release and could abort a release before any package was tagged.
