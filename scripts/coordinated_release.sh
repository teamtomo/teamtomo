#!/bin/bash
#
# Cut a coordinated release of every TeamTomo package.
#
# Pushes one tag, teamtomo@vX.Y.Z, which is the only trigger for the Deploy workflow.
# Deploy builds and tests every package and publishes them only if all of them pass.
# The per-package tags are created by CI afterwards, recording what actually shipped.
#
# Usage:
#   ./scripts/coordinated_release.sh v0.6.0
#   ./scripts/coordinated_release.sh v0.6.0 --dry-run
#   ./scripts/coordinated_release.sh v0.6.0 --new-packages-registered
#
# --new-packages-registered: every package not yet on PyPI has a pending publisher.
# The preflight cannot see pending publishers, so without this flag it fails on them.

set -euo pipefail

USAGE="Usage: $0 vX.Y.Z [--dry-run] [--new-packages-registered]"

VERSION=""
DRY_RUN=false
PREFLIGHT_ARGS=()

# --- Validate arguments -----------------------------------------------------------

for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=true ;;
        --new-packages-registered) PREFLIGHT_ARGS+=("$arg") ;;
        -*)
            echo "ERROR: unknown option '$arg'" >&2
            echo "$USAGE" >&2
            exit 1
            ;;
        *)
            if [[ -n "$VERSION" ]]; then
                echo "ERROR: unexpected argument '$arg'" >&2
                echo "$USAGE" >&2
                exit 1
            fi
            VERSION="$arg"
            ;;
    esac
done

if [[ -z "$VERSION" ]]; then
    echo "$USAGE" >&2
    exit 1
fi

# Validate the version string format to meet PEP 440 and release requirements.
if [[ ! "$VERSION" =~ ^v[0-9]+\.[0-9]+\.[0-9]+((a|b|rc)[0-9]+)?$ ]]; then
    echo "ERROR: version must look like v1.2.3, v1.2.3rc1, v1.2.3a1 or v1.2.3b1" >&2
    exit 1
fi

TAG="teamtomo@${VERSION}"

# --- Run the pre-flight checks ----------------------------------------------------

# The preflight needs Python 3.11+ (tomllib), newer than the system python3 on macOS.
# It uses only the standard library, so no project environment is needed.
if ! command -v uv >/dev/null; then
    echo "ERROR: uv is required to run the pre-flight checks (see README.md)" >&2
    exit 1
fi

if ! uv run --no-project --python ">=3.11" python .github/scripts/release_preflight.py "${VERSION#v}" ${PREFLIGHT_ARGS[@]+"${PREFLIGHT_ARGS[@]}"}; then
    echo
    echo "Nothing has been tagged. Fix the problems above and try again." >&2
    exit 1
fi

if [[ "$DRY_RUN" == true ]]; then
    echo
    echo "Dry run: stopping before tagging."
    exit 0
fi

# --- Confirm ----------------------------------------------------------------------

echo
read -rp "Create and push '$TAG'? (y/n) " -n 1
echo

if [[ ! "$REPLY" =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 1
fi

# --- Tag and push -----------------------------------------------------------------

git tag -a "$TAG" -m "Release $TAG"

if ! git push upstream "$TAG"; then
    # Leaving the local tag behind would make a retry fail on "tag already exists".
    git tag -d "$TAG"
    echo "ERROR: push failed; the local tag was removed so you can retry." >&2
    exit 1
fi

echo
echo "Pushed $TAG. Follow the release at:"
echo "  https://github.com/teamtomo/teamtomo/actions/workflows/deploy.yml"
