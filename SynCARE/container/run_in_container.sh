#!/usr/bin/env bash
# =============================================================================
# container/run_in_container.sh  —  run a command with SynCARE's environments from the image
#
#   bash container/run_in_container.sh syncare.sif bash run_experiment.sh check
#   bash container/run_in_container.sh syncare.sif bash run_experiment.sh          # the whole experiment
#   SIF=/path/to/syncare.sif bash container/run_in_container.sh python check_tabpfn.py
#
# Run it in the repository's folder (with the cohorts in input/ and the checkpoint in tabpfn/): that
# folder is bound into the container and the command runs there, so code, data, checkpoint and
# results stay outside the image.  The image (container/Dockerfile; container/build_on_mac.sh makes
# the .sif) holds the main environment, the generator environment and CTAB-GAN+.
#
#   - The host's environment is not passed in (--cleanenv): modules, virtual environments and CUDA
#     paths of the host cannot mix with the image's.  The settings of run_experiment.sh listed
#     below are passed in when they are set.
#   - The image is read-only: caches go to CACHE_ROOT (default: ./.cache_container).
#   - The GPU is used where nvidia-smi sees one (--nv; NV=0 leaves it out).
#
# Settings (environment variables, all optional):
#   SIF          the image, when it is not the first argument
#   CACHE_ROOT   writable folder for pip, torch, Hugging Face, matplotlib, numba and pycox caches
#   BIND_DIRS    more folders to bind, comma-separated (e.g. where input/ or tabpfn/ links point)
#   NV=0         no --nv, even on a node with a GPU
# =============================================================================
set -uo pipefail
die() { echo "run_in_container: $*" >&2; exit 1; }

if [[ $# -gt 0 && -f "$1" && "$1" == *.sif ]]; then SIF="$1"; shift; fi
SIF="${SIF:-}"
[[ -n "$SIF" ]] || die "usage: bash container/run_in_container.sh IMAGE.sif COMMAND [ARGS...]"
[[ -r "$SIF" ]] || die "cannot read the image $SIF"
[[ $# -gt 0 ]] || die "no command (e.g. bash run_experiment.sh check)"
RUNNER="$(command -v apptainer || command -v singularity || true)"
[[ -n "$RUNNER" ]] || die "no apptainer or singularity command (on a cluster, load its module first)"

CACHE_ROOT="${CACHE_ROOT:-$PWD/.cache_container}"
mkdir -p "$CACHE_ROOT" || die "cannot make $CACHE_ROOT"
binds="$PWD${BIND_DIRS:+,$BIND_DIRS}"
args=(--cleanenv --bind "$binds" --pwd "$PWD")
if [[ "${NV:-1}" != "0" ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    args+=(--nv)
fi

# the settings of run_experiment.sh (and the batch system's, which it reads), passed in when set
pass=()
for v in DATASETS N_SPLITS NCPUS GEN_JOBS QUICK OFFLINE STOP_ON_ERROR SYNCARE_FAKE_TABPFN SYNCARE_OUT_ROOT \
         SYNCARE_TABPFN_DEVICE TABPFN_CKPT PBS_NCPUS PBS_JOBID SLURM_CPUS_PER_TASK SLURM_JOB_ID; do
    [[ -n "${!v:-}" ]] && pass+=("$v=${!v}")
done

# the image has only the C.UTF-8 locale; PYTHON, GEN_PYTHON and CTABGANPLUS_DIR come from the image
exec "$RUNNER" exec "${args[@]}" "$SIF" \
    env LANG=C.UTF-8 LC_ALL=C.UTF-8 CACHE_ROOT="$CACHE_ROOT" ${pass[@]+"${pass[@]}"} "$@"
