#!/usr/bin/env bash
# =============================================================================
# container/pin_versions.sh  —  pin every package to its version in a SynCARE image
#
#   bash container/pin_versions.sh syncare.sif              # an Apptainer / Singularity file
#   bash container/pin_versions.sh syncare:env-2026-12      # or a Docker image
#
# The image records the versions it was built with (/opt/syncare_env/syncare-freeze.txt and
# /opt/gen_env/syncare-freeze.txt).  This script writes them into container/constraints-main.txt
# and container/constraints-gen.txt, which container/Dockerfile, setup_main_env.sh,
# setup_gen_env.sh and macos/setup_mac.sh read as pip constraints, so a later build installs the
# same versions as the image that produced the published results.
#
# Local build tags (+cu126, +cpu) are dropped, so the files serve CUDA, CPU and macOS builds alike
# (each script sets its own torch build); direct references (name @ url) are left out, as pip
# does not accept them in a constraints file.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMG="${1:-}"
[[ -n "$IMG" ]] || { echo "usage: bash container/pin_versions.sh IMAGE.sif | DOCKER_IMAGE" >&2; exit 2; }

if [[ -f "$IMG" ]]; then
    RUNNER="$(command -v apptainer || command -v singularity || true)"
    [[ -n "$RUNNER" ]] || { echo "no apptainer or singularity command (on a cluster, load its module first)" >&2; exit 1; }
    read_in() { "$RUNNER" exec "$IMG" cat "$1"; }
else
    command -v docker >/dev/null 2>&1 || { echo "$IMG is not a file, and docker is not available" >&2; exit 1; }
    read_in() { docker run --rm "$IMG" cat "$1"; }
fi

pin() {                # pin FREEZE_FILE_IN_IMAGE OUT_FILE ENVIRONMENT
    local tmp n
    tmp="$(mktemp)"
    if ! read_in "$1" > "$tmp"; then
        rm -f "$tmp"; echo "cannot read $1 in $IMG" >&2; exit 1
    fi
    {
        echo "# Version pins of the $3 environment (pip constraints file): every package at its version in the"
        echo "# image that produced the published results, from $1 (container/pin_versions.sh)."
        echo "# Read by container/Dockerfile, setup_main_env.sh / setup_gen_env.sh and macos/setup_mac.sh."
        grep -E '^[A-Za-z0-9][A-Za-z0-9._-]*==' "$tmp" | grep -v ' @ ' \
            | sed -E 's/^([^=]+==[^+[:space:]]+)\+[^[:space:]]*/\1/' | grep -viE '^pkg[-_]resources==' || true
    } > "$2.tmp"
    mv "$2.tmp" "$2"
    rm -f "$tmp"
    n="$(grep -cvE '^[[:space:]]*(#|$)' "$2" || true)"
    echo "$(basename "$2"): $n packages pinned"
}

pin /opt/syncare_env/syncare-freeze.txt "$HERE/constraints-main.txt" main
pin /opt/gen_env/syncare-freeze.txt "$HERE/constraints-gen.txt" generator
echo "check the two files (git diff container/), then commit them with the code"
