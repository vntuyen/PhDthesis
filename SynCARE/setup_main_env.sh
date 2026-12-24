#!/bin/bash
# =============================================================================
# setup_main_env.sh  —  one-off: the main Python environment of SynCARE
#
#   bash setup_main_env.sh
#
# Everything except the 8 baseline generators runs in this environment: Stage 1 and 2,
# TabSurv (TabPFN), the 14 recommendation methods, the evaluation and the report (the
# generators have their own: setup_gen_env.sh).  Creates the environment, or repairs an
# existing one: first a torch build that TabPFN can import and that has kernels for the
# cluster's GPUs, then requirements.txt with torch held at that build, then
# check_tabpfn.py (a small fit with the checkpoint, on the CPU).  About 10 min and 7 GB.
# Needs internet (on a cluster: a login node).
#
# Why torch is pinned (checked 4 Dec 2026):
#   tabpfn >= 9.2 (needed by the TabPFN v3.5 checkpoint) requires torch >= 2.5 and imports
#     torch.nn.attention (torch >= 2.3) at start-up.  synthcity (baseline generators only)
#     pins torch < 2.3: installed into this environment it downgrades torch, and TabPFN then
#     stops with "No module named 'torch.nn.attention'".  synthcity stays in the generator
#     environment.
#   torch >= 2.11 from PyPI is built for CUDA 13: no kernels for V100 GPUs (sm_70, the GPUs of
#     the published run) and a newer driver.  Default: torch 2.8.0 built for CUDA 12.6, with
#     kernels for sm_50 to sm_90 (V100, A100, H100).
#   container/constraints-main.txt, when it pins anything, holds every other package at the
#     version of the published run's image (container/pin_versions.sh writes it).
#
# Settings (environment variables, all optional):
#   MAIN_VENV        where the environment lives             (default: ./.venv)
#   BASE_PYTHON      Python that creates it                  (default: python3; 3.10 tested)
#   PYTHON_MODULE    environment module to load first, e.g. python3/3.10.0 (clusters)
#   TORCH_VERSION    torch version                           (default: 2.8.0)
#   TORCH_INDEX_URL  where that torch build comes from       (default: https://download.pytorch.org/whl/cu126;
#                                                             no GPU: https://download.pytorch.org/whl/cpu)
#   TABPFN_SPEC      tabpfn requirement                      (default: tabpfn==10.2.0, tested with the v3.5 checkpoint)
#   REQUIRE_SM       GPU architecture the build must support (default: sm_70; empty: no check)
#   CACHE_ROOT       pip / torch / ... caches here instead of ~/.cache (small home quotas)
#   SETUP_TMPDIR     pip's temporary build folder            (default: the system's)
#   SKIP_TABPFN_CHECK=1  skip the final check_tabpfn.py (e.g. no checkpoint yet)
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN_VENV="${MAIN_VENV:-$HERE/.venv}"
BASE_PYTHON="${BASE_PYTHON:-python3}"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
TABPFN_SPEC="${TABPFN_SPEC:-tabpfn==10.2.0}"
REQUIRE_SM="${REQUIRE_SM-sm_70}"

if [[ -n "${CACHE_ROOT:-}" ]]; then
    export XDG_CACHE_HOME="$CACHE_ROOT" PIP_CACHE_DIR="$CACHE_ROOT/pip" TORCH_HOME="$CACHE_ROOT/torch" \
           HF_HOME="$CACHE_ROOT/huggingface" MPLCONFIGDIR="$CACHE_ROOT/matplotlib" \
           NUMBA_CACHE_DIR="$CACHE_ROOT/numba" TABPFN_BASE_PATH="$CACHE_ROOT/tabpfn" \
           XDG_DATA_HOME="$CACHE_ROOT/share"
    mkdir -p "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" \
             "$TABPFN_BASE_PATH" "$XDG_DATA_HOME"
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

# leave an environment that is active in the calling shell: the new one is made from the
# base Python and nothing is installed into the active one
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    keep=""
    IFS=: read -r -a parts <<< "$PATH"
    for d in "${parts[@]}"; do
        [[ "$d" == "$VIRTUAL_ENV/bin" ]] || keep="${keep:+$keep:}$d"
    done
    echo "left the active environment $VIRTUAL_ENV"
    export PATH="$keep"
    unset VIRTUAL_ENV PYTHONHOME
fi

# never the generator environment: torch for TabPFN would break synthcity there
if [[ -x "$MAIN_VENV/bin/python" ]] && "$MAIN_VENV/bin/python" -c \
    "import importlib.util as u, sys; sys.exit(0 if u.find_spec('synthcity') else 1)" 2>/dev/null; then
    echo "STOP: $MAIN_VENV has synthcity installed (the generator environment, or a mixed one)."
    echo "      synthcity pins torch < 2.3, TabPFN needs torch >= 2.5: use a new folder, e.g."
    echo "      MAIN_VENV=$(dirname "$MAIN_VENV")/syncare_env bash setup_main_env.sh"
    exit 1
fi

if [[ -x "$MAIN_VENV/bin/python" ]]; then
    echo "repairing the environment $MAIN_VENV"
else
    echo "creating the environment $MAIN_VENV"
    mkdir -p "$(dirname "$MAIN_VENV")"
    "$BASE_PYTHON" -m venv "$MAIN_VENV"
fi
# shellcheck disable=SC1091
source "$MAIN_VENV/bin/activate"
python -m pip install --upgrade pip
python -c 'import sys; v = sys.version_info[:2]; sys.exit(0 if (3, 10) <= v <= (3, 13) else 1)' \
    || echo "NOTE: Python $(python -c 'import sys; print(sys.version.split()[0])'); tested with 3.10 (torch 2.8 has wheels for 3.9-3.13)"

# 1. torch: this exact build (the local tag, e.g. +cu126, names the CUDA version)
tag=""
case "$TORCH_INDEX_URL" in
    */whl/cu[0-9]*|*/whl/cpu|*/whl/rocm*) tag="${TORCH_INDEX_URL%/}"; tag="${tag##*/}" ;;
esac
want="$TORCH_VERSION${tag:++$tag}"
have=$(python -c "import torch; print(torch.__version__)" 2>/dev/null || true)
if [[ "$have" == "$want" ]]; then
    echo "torch $have: already installed"
else
    echo "torch: ${have:-not installed} -> $want  (from $TORCH_INDEX_URL)"
    python -m pip install "torch==$want" --index-url "$TORCH_INDEX_URL"
fi
CONSTRAINTS="$MAIN_VENV/syncare-constraints.txt"
python -c "import torch; print('torch==' + torch.__version__)" > "$CONSTRAINTS"

# 2. everything else, with torch held at that build (pip stops rather than replace it), and the other packages at
#    the versions of the published run's image when container/constraints-main.txt pins them
PINS=()
if grep -qvE '^[[:space:]]*(#|$)' "$HERE/container/constraints-main.txt" 2>/dev/null; then
    PINS=(-c "$HERE/container/constraints-main.txt")
    echo "version pins: container/constraints-main.txt"
fi
python -m pip install -r "$HERE/requirements.txt" "$TABPFN_SPEC" -c "$CONSTRAINTS" ${PINS[@]+"${PINS[@]}"}
python -m pip check || echo "NOTE: pip check reports the conflicts above"

# 3. checks: torch has torch.nn.attention and kernels for the GPUs; every module imports
REQUIRE_SM="$REQUIRE_SM" python - <<'PY'
import importlib, os, sys
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: F401  (imported by tabpfn)
flags = ""
if torch.version.cuda:
    try:
        flags = torch._C._cuda_getArchFlags() or ""
    except Exception:                                               # noqa: BLE001
        flags = ""
print(f"torch {torch.__version__} (CUDA {torch.version.cuda or '-'}; GPU kernels: {flags or '-'})")
need = os.environ.get("REQUIRE_SM", "")
if need and torch.version.cuda and need not in flags.split():
    print(f"FAIL: this torch build has no {need} kernels (V100 = sm_70): set TORCH_INDEX_URL to an older "
          "CUDA build (e.g. https://download.pytorch.org/whl/cu126) or REQUIRE_SM= to skip this check")
    sys.exit(1)
bad = []
for m in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "pyarrow", "lifelines", "sksurv", "xgboost",
          "econml", "tabpfn"]:
    try:
        importlib.import_module(m)
    except Exception as ex:                                         # noqa: BLE001
        bad.append(f"{m} ({type(ex).__name__}: {ex})")
if bad:
    print("FAIL: do not import: " + "; ".join(bad))
    sys.exit(1)
import tabpfn
print(f"tabpfn {tabpfn.__version__}: imports; all modules of requirements.txt import")
PY

python -m pip freeze > "$MAIN_VENV/syncare-freeze.txt"
echo "package versions: $MAIN_VENV/syncare-freeze.txt"

# 4. TabPFN with the checkpoint (CPU)
if [[ "${SKIP_TABPFN_CHECK:-0}" != "1" ]]; then
    cd "$HERE"
    python check_tabpfn.py
fi
echo "main environment ready:  source $MAIN_VENV/bin/activate"
echo "(run_experiment.sh uses the active Python, or PYTHON=/path/to/python)"
