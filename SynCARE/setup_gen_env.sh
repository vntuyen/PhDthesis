#!/bin/bash
# =============================================================================
# setup_gen_env.sh  —  one-off: the environment of the 8 baseline generators
#
#   bash setup_gen_env.sh
#
# Creates a separate Python environment for gen_baselines.py (SDV, synthcity) and clones
# the official CTAB-GAN+ code.  About 10 min and 6 GB.  Needs internet (on a cluster: a
# login node).  run_experiment.sh then finds both at their default places.
#
# Why a separate environment: synthcity 0.2.12 needs torch < 2.3, TabPFN v3.5 needs a newer
# torch.  Pins (requirements-generators.txt) tested on 20 Nov 2026, all 8 generators fit
# and sample with Python 3.10:
#   opacus==1.5.2   newer opacus imports torch.nn.RMSNorm (torch >= 2.4) and synthcity
#                   then fails at import ("module 'torch.nn' has no attribute 'RMSNorm'")
#   pyarrow<20      pyarrow 20+ needs numpy 2, synthcity needs numpy < 2
# container/constraints-gen.txt, when it pins anything, holds every other package at the version of
# the published run's image (container/pin_versions.sh writes it).
#
# Settings (environment variables, all optional):
#   GEN_VENV         where to create the environment     (default: ./.venv_gen)
#   CTABGANPLUS_DIR  where to clone CTAB-GAN+             (default: ./external/CTAB-GAN-Plus)
#   BASE_PYTHON      Python that creates the environment  (default: python3; 3.10 tested)
#   PYTHON_MODULE    environment module to load first, e.g. python3/3.10.0 (clusters)
#   CACHE_ROOT       pip / torch / ... caches here instead of ~/.cache (small home quotas)
#   SETUP_TMPDIR     pip's temporary build folder (default: the system's)
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEN_VENV="${GEN_VENV:-$HERE/.venv_gen}"
CTAB_DIR="${CTABGANPLUS_DIR:-$HERE/external/CTAB-GAN-Plus}"
BASE_PYTHON="${BASE_PYTHON:-python3}"

if [[ -n "${CACHE_ROOT:-}" ]]; then
    export XDG_CACHE_HOME="$CACHE_ROOT" PIP_CACHE_DIR="$CACHE_ROOT/pip" TORCH_HOME="$CACHE_ROOT/torch" \
           HF_HOME="$CACHE_ROOT/huggingface" MPLCONFIGDIR="$CACHE_ROOT/matplotlib" \
           NUMBA_CACHE_DIR="$CACHE_ROOT/numba" KEOPS_CACHE_FOLDER="$CACHE_ROOT/keops" \
           TABPFN_BASE_PATH="$CACHE_ROOT/tabpfn" XDG_DATA_HOME="$CACHE_ROOT/share"
    mkdir -p "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" \
             "$KEOPS_CACHE_FOLDER" "$TABPFN_BASE_PATH" "$XDG_DATA_HOME"
    echo "caches: $CACHE_ROOT"
fi
if [[ -n "${SETUP_TMPDIR:-}" ]]; then
    export TMPDIR="$SETUP_TMPDIR"
    mkdir -p "$TMPDIR"
    echo "pip temporary files: $TMPDIR"
fi
if [[ -n "${PYTHON_MODULE:-}" ]]; then
    type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh >/dev/null 2>&1 || true
    module purge
    module load "$PYTHON_MODULE"
fi

# never the main environment: synthcity would downgrade its torch below 2.3 and TabPFN (torch >= 2.5)
# would stop loading ("No module named 'torch.nn.attention'")
if [[ -x "$GEN_VENV/bin/python" ]] && "$GEN_VENV/bin/python" -c \
    "import importlib.util as u, sys; sys.exit(0 if u.find_spec('tabpfn') else 1)" 2>/dev/null; then
    echo "STOP: $GEN_VENV has tabpfn installed: it is the main environment (setup_main_env.sh)."
    echo "      synthcity would downgrade its torch below 2.3 and TabPFN would stop loading."
    echo "      Use a separate folder:  GEN_VENV=/path/to/gen_env bash setup_gen_env.sh"
    exit 1
fi
if [[ ! -x "$GEN_VENV/bin/python" ]]; then
    "$BASE_PYTHON" -m venv "$GEN_VENV"
fi
# shellcheck disable=SC1091
source "$GEN_VENV/bin/activate"
pip install --upgrade pip
PINS=()
if grep -qvE '^[[:space:]]*(#|$)' "$HERE/container/constraints-gen.txt" 2>/dev/null; then
    PINS=(-c "$HERE/container/constraints-gen.txt")
    echo "version pins: container/constraints-gen.txt"
fi
pip install -r "$HERE/requirements-generators.txt" ${PINS[@]+"${PINS[@]}"}

if [[ ! -d "$CTAB_DIR/model" ]]; then
    mkdir -p "$(dirname "$CTAB_DIR")"
    git clone --depth 1 https://github.com/Team-TUD/CTAB-GAN-Plus "$CTAB_DIR"
fi

# check: every generator must print "ok"
cd "$HERE"
CTABGANPLUS_DIR="$CTAB_DIR" python gen_baselines.py --check
echo "GEN_VENV=$GEN_VENV   CTABGANPLUS_DIR=$CTAB_DIR"
echo "(run_experiment.sh uses these by default; elsewhere: export GEN_VENV=... CTABGANPLUS_DIR=...)"
