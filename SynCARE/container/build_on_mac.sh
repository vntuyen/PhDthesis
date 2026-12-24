#!/bin/bash
# =============================================================================
# container/build_on_mac.sh  —  build SynCARE's environments with Docker (macOS or Linux) into ONE
# Apptainer / Singularity file for a cluster.
#
#   bash container/build_on_mac.sh      # -> container/syncare.sif + container/syncare.sif.sha256
#
# Why with Docker: building a .sif needs root, which cluster users usually do not have.  Inside
# Docker you are root, so Singularity can build the image on a laptop or workstation, and the
# finished file is copied to the cluster.
#
# Steps
#   1  docker build of container/Dockerfile for linux/amd64 (x86-64 cluster nodes; on Apple silicon
#      Docker emulates it, slower but it works)
#   2  docker save            -> container/syncare_image.tar
#   3  Singularity, run in Docker, turns the saved image into container/syncare.sif
#   4  checks of the .sif (amd64, complete, every environment imports), then its SHA-256 checksum
#      in container/syncare.sif.sha256
# Copy BOTH files to the cluster (the command is printed at the end) and check the copy there with
# sha256sum -c syncare.sif.sha256 before using it: a cut-off copy is found before any job starts.
#
# Needs: Docker Desktop (or colima) running, internet, ~25 GB free on this disk.
#   Docker Desktop > Settings > Resources: memory >= 8 GB, disk >= 64 GB.
#   Apple silicon: Settings > General > "Use Rosetta for x86_64/amd64 emulation" (faster).
# Time: 20-60 min the first time (most of it downloading torch and building the generator
#   environment); with Docker's cache from an earlier build, step 1 takes minutes.
#
# Settings (environment variables, all optional):
#   TAG          Docker image name                (default: syncare:env-2026-12)
#   SING_IMAGE   Docker image that has Singularity (default: quay.io/singularity/singularity:v3.11.4,
#                the series of the cluster that ran the published results).  Use the series your
#                cluster runs (singularity --version or apptainer --version): patch versions share
#                the SIF format; never 4.x with --oci, whose OCI-SIF files 3.11 cannot run.
#   SKIP_BUILD=1 reuse the Docker image TAG built before: steps 2-4 only
#   FROM_TAR=1   steps 3-4 only, from container/syncare_image.tar saved by an earlier run (it is kept
#                when step 3 or 4 fails, and with KEEP_TAR=1)
#   CHECK_ONLY=1 step 4 only: check an existing container/syncare.sif and write its checksum
#   SKIP_SIF=1   stop after step 2: make the .sif from container/syncare_image.tar on a Linux
#                machine where you have root (sudo singularity build syncare.sif
#                docker-archive://syncare_image.tar)
#   KEEP_TAR=1   keep container/syncare_image.tar once the .sif is made (default: deleted, ~10 GB)
#   BUILD_ARGS   extra docker build arguments, e.g. "--no-cache" or "--progress=plain"
# macOS runs this with bash 3.2: no bash-4 features below.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
TAG="${TAG:-syncare:env-2026-12}"
SING_IMAGE="${SING_IMAGE:-quay.io/singularity/singularity:v3.11.4}"
SIF="$HERE/syncare.sif"
TMP_SIF="$HERE/syncare.sif.tmp"
TAR="$HERE/syncare_image.tar"
SUM="$HERE/syncare.sif.sha256"

HINT=""                               # printed after an error, once the saved image exists
say()  { echo "[build_on_mac] $*"; }
die()  { echo "[build_on_mac] ERROR: $*" >&2; [[ -n "$HINT" ]] && echo "[build_on_mac] $HINT" >&2; exit 1; }
size_of() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1"; }      # GNU stat, else BSD (macOS)
gb() { echo "$(( ($1 + 500000000) / 1000000000 )) GB"; }
sha256_of() {                                                      # "<hash>  <name>", run in $HERE
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi
}
# a Singularity command in Docker, with this folder as /work
sing() { docker run --rm --privileged --platform linux/amd64 -v "$HERE":/work "$SING_IMAGE" "$@"; }
trap 'rm -f "$TMP_SIF"' EXIT          # a half-written .sif never stays behind

# ---- checks before anything is built -----------------------------------------------------------
command -v docker >/dev/null 2>&1 || die "docker not found: install Docker Desktop (or colima)"
docker info >/dev/null 2>&1 || die "Docker is not running: start Docker Desktop (or colima), then run again"
mem=$(docker info --format '{{.MemTotal}}' 2>/dev/null || echo 0)
case "$mem" in ''|*[!0-9]*) mem=0 ;; esac
if (( mem > 0 && mem < 7500000000 )); then
    say "WARNING: Docker has $(gb "$mem") of memory; the build may fail below 8 GB"
    say "         (Docker Desktop > Settings > Resources > Memory)"
fi
free_kb=$(df -Pk "$HERE" | awk 'NR == 2 {print $4}')
if [[ -n "$free_kb" ]] && (( free_kb < 25000000 )); then
    say "WARNING: $(( free_kb / 1000000 )) GB free on this disk; the saved image (~10 GB) and the .sif (~5 GB)"
    say "         need about 25 GB"
fi
if [[ "$(uname -m)" == "arm64" ]]; then
    say "Apple silicon: Docker emulates linux/amd64 (x86-64 nodes).  Turn on Docker Desktop > Settings >"
    say "General > 'Use Rosetta for x86_64/amd64 emulation' if the build is very slow."
fi

# ---- step 4: the checks of a .sif (also CHECK_ONLY=1) ---------------------------------------------
verify_sif() {                       # verify_sif FILE (in $HERE)
    local f="$1" name parts part end size
    name="$(basename "$f")"
    [[ -s "$f" ]] || die "no $f"
    say "== 4/4 checks of $name ($(gb "$(size_of "$f")"))"
    # partitions: the squashfs partition must be built for amd64 and end inside the file (a file
    # cut off during a copy does not, and a cluster then reports a 'bad superblock' for it)
    parts=$(sing sif list "/work/$name" 2>&1) || { echo "$parts"; die "$name is not a readable SIF file"; }
    part=$(printf '%s\n' "$parts" | grep -i 'squashfs' | head -n 1 || true)
    [[ -n "$part" ]] || { echo "$parts"; die "$name has no squashfs partition"; }
    case "$part" in
        *amd64*) ;;
        *) echo "$parts"; die "$name is not built for amd64 (x86-64): $part" ;;
    esac
    # the "start-end" column of that line
    end=$(printf '%s\n' "$part" | awk -F'|' '{for (i = 1; i <= NF; i++) if ($i ~ /^ *[0-9]+-[0-9]+ *$/) {
        split($i, a, "-"); gsub(/[^0-9]/, "", a[2]); print a[2]; exit}}')
    size=$(size_of "$f")
    if [[ -n "$end" ]] && (( end > size )); then
        die "$name is cut off: its squashfs partition ends at byte $end, the file has $size bytes"
    fi
    say "   partitions ok: $(printf '%s\n' "$part" | awk -F'|' '{print $NF}' | sed 's/^ *//')"
    # the environments start from the .sif, as on the cluster (read-only, as a normal user would)
    sing exec "/work/$name" /bin/bash -c '
        set -e
        /opt/syncare_env/bin/python - <<PY
import torch, tabpfn, numpy, pandas, scipy, sklearn, sksurv, lifelines, xgboost, econml, pyarrow, matplotlib
flags = getattr(torch._C, "_cuda_getArchFlags", lambda: "")() or ""   # CPU builds have no list
assert "sm_70" in flags.split(), "no V100 (sm_70) kernels in this torch build"
print(f"   main env      : torch {torch.__version__} (CUDA {torch.version.cuda}, kernels {flags}), tabpfn {tabpfn.__version__}")
PY
        /opt/gen_env/bin/python - <<PY
from importlib.metadata import version   # synthcity has no __version__ attribute
import torch, synthcity, sdv
v_synthcity, v_sdv = version("synthcity"), version("sdv")
print(f"   generator env : torch {torch.__version__}, synthcity {v_synthcity}, sdv {v_sdv}")
PY
        test -d /opt/CTAB-GAN-Plus/model && echo "   CTAB-GAN+     : /opt/CTAB-GAN-Plus"
    ' || die "the environments do not start from $name (above)"
}

write_checksum() {
    say "SHA-256 checksum -> $(basename "$SUM")"
    ( cd "$HERE" && sha256_of "$(basename "$SIF")" > "$(basename "$SUM")" )
    sed 's/^/   /' "$SUM"
}

print_next() {
    cat <<EOF

Done: $(basename "$SIF") ($(gb "$(size_of "$SIF")")) and $(basename "$SUM") in $HERE

Copy BOTH files to the cluster.  --partial-dir keeps a cut-off copy out of the way (run the same
command again to resume); never use -P / --partial for the .sif:
  rsync -av --partial-dir=.rsync-partial --progress \\
      "$SIF" "$SUM" \\
      <user>@<cluster>:<folder for the image>/
Then, on the cluster (load its apptainer or singularity module first, where it has one):
  cd <folder for the image> && sha256sum -c $(basename "$SUM")      # the copy is complete
  cd <SynCARE folder> && apptainer exec --nv --bind "\$PWD" <folder for the image>/$(basename "$SIF") \\
      bash run_experiment.sh check                                  # README.md, Running in the container
EOF
}

# ---- CHECK_ONLY=1: an existing .sif ------------------------------------------------------------
if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
    verify_sif "$SIF"
    write_checksum
    print_next
    exit 0
fi

# ---- steps 1-2 (or FROM_TAR=1: the image saved by an earlier run) -------------------------------
if [[ "${FROM_TAR:-0}" == "1" ]]; then
    [[ -s "$TAR" ]] || die "no $(basename "$TAR") to start from: run without FROM_TAR=1"
    say "== 1-2/4 skipped (FROM_TAR=1): $(basename "$TAR"), $(gb "$(size_of "$TAR")"), saved $(date -r "$TAR" '+%F %T')"
else
# ---- step 1: the Docker image ------------------------------------------------------------------
if [[ "${SKIP_BUILD:-0}" == "1" ]]; then
    say "== 1/4 skipped (SKIP_BUILD=1): image $TAG"
    docker image inspect "$TAG" >/dev/null 2>&1 || die "no Docker image $TAG: run without SKIP_BUILD=1"
else
    say "== 1/4 docker build ($TAG, linux/amd64)"
    # shellcheck disable=SC2086
    DOCKER_BUILDKIT=1 docker build --platform linux/amd64 -t "$TAG" -f "$HERE/Dockerfile" ${BUILD_ARGS:-} "$ROOT"
fi
arch=$(docker image inspect -f '{{.Architecture}}' "$TAG")
[[ "$arch" == "amd64" ]] || die "image $TAG is $arch, not amd64: it would not run on x86-64 cluster nodes"

# ---- step 2: save it -----------------------------------------------------------------------------
say "== 2/4 docker save -> $(basename "$TAR")"
rm -f "$TAR"
docker save "$TAG" -o "$TAR"
say "   $(gb "$(size_of "$TAR")")"
if [[ "${SKIP_SIF:-0}" == "1" ]]; then
    say "SKIP_SIF=1: make the .sif from $TAR on a Linux machine where you have root:"
    say "    sudo singularity build syncare.sif docker-archive://syncare_image.tar"
    trap - EXIT
    exit 0
fi
fi   # FROM_TAR
HINT="the saved image is kept: after fixing the error, FROM_TAR=1 bash container/build_on_mac.sh repeats steps 3-4 only"

# ---- step 3: the .sif ----------------------------------------------------------------------------
say "== 3/4 $(basename "$TAR") -> $(basename "$SIF")  (Singularity in Docker: $SING_IMAGE)"
rm -f "$TMP_SIF"
sing build --force "/work/$(basename "$TMP_SIF")" "docker-archive:///work/$(basename "$TAR")"

# ---- step 4: checks, before it replaces an earlier .sif ------------------------------------------
verify_sif "$TMP_SIF"
mv -f "$TMP_SIF" "$SIF"
write_checksum
if [[ "${KEEP_TAR:-0}" != "1" ]]; then rm -f "$TAR"; fi
print_next
