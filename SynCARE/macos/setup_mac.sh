#!/bin/bash
# =============================================================================
# macos/setup_mac.sh  —  one-time set-up of SynCARE on a Mac with Apple silicon (M1-M4)
#
#   cd <SynCARE folder>  &&  bash macos/setup_mac.sh          (10-20 min, ~8 GB of disk)
#
# Makes, inside this folder (all in .gitignore / .dockerignore):
#   .venv_mac/               main environment: Python 3.10, torch 2.8.0 (Apple GPU through MPS),
#                            tabpfn 10.2.0 and requirements.txt (without ecos: see step 3)
#   .venv_gen_mac/           generator environment: torch 2.2.2, synthcity 0.2.12, SDV 2.2.0
#                            (requirements-generators.txt; synthcity needs torch < 2.3)
#   external/CTAB-GAN-Plus/  the official CTAB-GAN+ code
# from the requirement files of the container, with its torch, tabpfn, synthcity and SDV
# versions (and container/constraints-*.txt when they pin anything).  In each environment the
# copies of libomp.dylib that torch and scikit-learn bring become links to Homebrew's, so a
# process has one OpenMP runtime (two crash macOS processes).
# Then it checks them: every package imports, the Apple GPU works, one OpenMP runtime with
# torch, XGBoost, LightGBM and scikit-learn running together (macos/check_openmp.py), the 8
# baseline generators load, TabPFN imports.
#
# Needs:  macOS on Apple silicon; Xcode Command Line Tools (xcode-select --install; gives git);
#         Homebrew (https://brew.sh); internet.  Nothing is compiled: every package comes as a
#         ready-made wheel (or is pure Python).
# Installs with Homebrew when missing: libomp (OpenMP, which XGBoost and LightGBM load from
#         Homebrew), uv (Python 3.10 and the packages), bash (bash 5 for the run scripts).
# Run again at any time: it keeps what is there, adds what is missing, and links the OpenMP
# copies again (after a reinstall of torch or scikit-learn, for example).
# Settings: PY_VERSION (3.10), TORCH_VERSION (2.8.0), GEN_TORCH_VERSION (2.2.2),
#           TABPFN_SPEC (tabpfn==10.2.0), REBUILD=1 (make both environments again from scratch)
# macOS runs this with bash 3.2: no bash-4 features below.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT"
PY_VERSION="${PY_VERSION:-3.10}"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
GEN_TORCH_VERSION="${GEN_TORCH_VERSION:-2.2.2}"
TABPFN_SPEC="${TABPFN_SPEC:-tabpfn==10.2.0}"
MAIN="$ROOT/.venv_mac"
GEN="$ROOT/.venv_gen_mac"
CTAB="$ROOT/external/CTAB-GAN-Plus"

say()  { echo "[setup_mac] $*"; }
die()  { echo "[setup_mac] ERROR: $*" >&2; exit 1; }
step() { echo; echo "[setup_mac] == $*"; }

# ---- 1. this Mac and its tools -------------------------------------------------------------------
step "1/6 this Mac"
[[ "$(uname -s)" == "Darwin" ]] || die "this script is for macOS"
[[ -f requirements.txt && -f run_experiment.sh ]] || die "run it from the SynCARE folder"
if [[ "$(uname -m)" != "arm64" ]]; then
    say "WARNING: not Apple silicon ($(uname -m)): no Apple GPU, TabPFN will run on the CPU (much slower)"
fi
say "$(sysctl -n machdep.cpu.brand_string 2>/dev/null), $(sysctl -n hw.physicalcpu) cores, $(( $(sysctl -n hw.memsize) / 1073741824 )) GB, macOS $(sw_vers -productVersion)"
xcode-select -p >/dev/null 2>&1 || die "Xcode Command Line Tools missing: run  xcode-select --install , then this script again"
if ! command -v brew >/dev/null 2>&1; then
    for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
        if [[ -x "$b" ]]; then eval "$("$b" shellenv)"; break; fi
    done
fi
command -v brew >/dev/null 2>&1 || die "Homebrew missing: install it from https://brew.sh , then run this script again"
free_gb=$(df -Pk "$ROOT" | awk 'NR == 2 {print int($4 / 1048576)}')
if (( free_gb < 10 )); then say "WARNING: only $free_gb GB free here; the environments need about 8 GB"; fi

step "2/6 Homebrew packages: libomp (OpenMP for XGBoost and LightGBM), uv, bash"
for f in libomp uv bash; do
    if brew list --versions "$f" >/dev/null 2>&1; then
        say "$f: $(brew list --versions "$f")"
    else
        say "installing $f"; brew install "$f"
    fi
done
OMP_LIB="$(brew --prefix libomp)/lib/libomp.dylib"      # /opt/homebrew/opt/libomp/...: kept by upgrades
[[ -f "$OMP_LIB" ]] || die "libomp.dylib not found: $OMP_LIB  (brew reinstall libomp)"
uv python install "$PY_VERSION"

# ---- 2. the two environments ---------------------------------------------------------------------
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
printf 'torch==%s\n' "$TORCH_VERSION" > "$tmp/main-pin.txt"
printf 'torch==%s\n' "$GEN_TORCH_VERSION" > "$tmp/gen-pin.txt"
# the version pins shared with the container (container/constraints-*.txt), when a file pins
# anything (an empty one only makes uv warn)
pins() { grep -qvE '^[[:space:]]*(#|$)' "$1" 2>/dev/null; }
MAIN_C=(-c "$tmp/main-pin.txt"); GEN_C=(-c "$tmp/gen-pin.txt")
if pins container/constraints-main.txt; then MAIN_C+=(-c container/constraints-main.txt); fi
if pins container/constraints-gen.txt; then GEN_C+=(-c container/constraints-gen.txt); fi

# One OpenMP runtime per process.  torch and scikit-learn ship their own libomp.dylib; XGBoost and
# LightGBM load Homebrew's.  Two OpenMP runtimes in one process crash at random on macOS
# ('Segmentation fault: 11', pytorch/pytorch#121101; seen 5 Dec 2026 with torch 2.2.2 and XGBoost
# 2.1.4 in the generator environment).  Each bundled copy becomes a link to Homebrew's libomp, so
# every library loads the same runtime.  A reinstall of torch or scikit-learn puts its copy back:
# then run this script again (macos/check_openmp.py, also in 'run_mac.sh check', finds it).
one_openmp() {   # $1: environment folder
    local sp f n=0 linked=""
    sp=$("$1/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    while IFS= read -r f; do
        if [[ -L "$f" && "$(readlink "$f")" == "$OMP_LIB" ]]; then continue; fi
        ln -sf "$OMP_LIB" "$f"
        n=$((n + 1)); linked="$linked ${f#"$sp"/}"
    done < <(find "$sp" -name libomp.dylib \( -type f -o -type l \) 2>/dev/null)
    if (( n > 0 )); then
        say "$(basename "$1"): bundled OpenMP runtime(s) now linked to Homebrew's libomp:$linked"
    else
        say "$(basename "$1"): one OpenMP runtime (Homebrew's libomp)"
    fi
}
# scikit-survival depends on ecos, which has no Apple-silicon wheel and fails to compile with
# uv's Python on some Macs (5 Dec 2026).  ecos serves only sksurv.svm (Minlip / hinge-loss
# SVMs), which SynCARE never uses: it uses RandomSurvivalForest, CoxPHSurvivalAnalysis and
# concordance_index_censored.  This override (a marker that never holds) leaves ecos out.
printf 'ecos ; sys_platform == "never"\n' > "$tmp/no-ecos.txt"
if [[ "${REBUILD:-0}" == "1" ]]; then rm -rf "$MAIN" "$GEN"; fi

step "3/6 main environment (.venv_mac): Python $PY_VERSION, torch $TORCH_VERSION, $TABPFN_SPEC"
uv venv --allow-existing --python "$PY_VERSION" "$MAIN"
uv pip install --python "$MAIN/bin/python" "torch==$TORCH_VERSION"
uv pip install --python "$MAIN/bin/python" -r requirements.txt "$TABPFN_SPEC" \
    "${MAIN_C[@]}" --override "$tmp/no-ecos.txt"
one_openmp "$MAIN"

step "4/6 generator environment (.venv_gen_mac): torch $GEN_TORCH_VERSION, synthcity, SDV"
uv venv --allow-existing --python "$PY_VERSION" "$GEN"
uv pip install --python "$GEN/bin/python" "torch==$GEN_TORCH_VERSION"
uv pip install --python "$GEN/bin/python" -r requirements-generators.txt "${GEN_C[@]}"
one_openmp "$GEN"

step "5/6 CTAB-GAN+ code (external/CTAB-GAN-Plus)"
if [[ -d "$CTAB/model" ]]; then
    say "already there"
else
    mkdir -p external
    git clone --depth 1 https://github.com/Team-TUD/CTAB-GAN-Plus "$CTAB"
fi

# ---- 3. checks: each in its own process (-X faulthandler: a crash prints where it happened) -----
step "6/6 checks"
unset KMP_DUPLICATE_LIB_OK      # a second OpenMP runtime must fail loudly, not crash later at random
export PYTORCH_ENABLE_MPS_FALLBACK=1 CTABGANPLUS_DIR="$CTAB"
export PYCOX_DATA_DIR="$ROOT/.cache_mac/pycox" MPLCONFIGDIR="$ROOT/.cache_mac/matplotlib"
mkdir -p "$PYCOX_DATA_DIR" "$MPLCONFIGDIR"
ok=0
"$MAIN/bin/python" -X faulthandler - <<'PY' || ok=1
import warnings; warnings.filterwarnings("ignore")
from importlib.metadata import version
import numpy as np
import torch, tabpfn, sklearn, sksurv, lifelines, xgboost, econml, pyarrow, matplotlib, scipy, pandas
# the parts of scikit-survival SynCARE uses (ecos is left out: it serves only sksurv.svm)
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
print(f"[setup_mac] main env      : Python {__import__('sys').version.split()[0]}, torch {torch.__version__}, "
      f"tabpfn {version('tabpfn')}, numpy {np.__version__}, pandas {pandas.__version__}, xgboost {xgboost.__version__}")
mps = torch.backends.mps.is_available()
if mps:
    x = torch.ones(256, 256, device="mps")
    print(f"[setup_mac] Apple GPU     : MPS works ({float((x @ x).sum()):.0f})")
else:
    print("[setup_mac] Apple GPU     : NOT available (TabPFN will run on the CPU)")
PY
"$GEN/bin/python" -X faulthandler - <<'PY' || ok=1
import warnings; warnings.filterwarnings("ignore")
from importlib.metadata import version
import torch, xgboost, synthcity, sdv
print(f"[setup_mac] generator env : torch {torch.__version__}, synthcity {version('synthcity')}, sdv {version('sdv')}, "
      f"xgboost {xgboost.__version__}")
PY
# one OpenMP runtime: every OpenMP user of the environment (torch, XGBoost, LightGBM, scikit-learn)
# runs on 2 threads in one process, with torch imported first and last (macos/check_openmp.py)
openmp_check() {   # $1: python, $2: label, then modules to import as well
    local py="$1" label="$2" order out rc
    shift 2
    for order in torch-first torch-last; do
        rc=0
        out=$("$py" -X faulthandler macos/check_openmp.py "$order" ${1+"$@"} 2>&1) || rc=$?
        if [[ $rc -eq 0 ]]; then
            say "$label: OpenMP, $order: $(printf '%s\n' "$out" | grep 'RESULT' | sed 's/.*RESULT //')"
        else
            say "$label: OpenMP, $order: FAILED (exit $rc$( (( rc > 128 )) && echo ", signal $((rc - 128))")):"
            printf '%s\n' "$out" | grep -vE "CRITICAL|KeOps|^[[:space:]]*$" | tail -n 25 | sed 's/^/      /'
            ok=1
        fi
    done
}
openmp_check "$MAIN/bin/python" "main env     "
openmp_check "$GEN/bin/python" "generator env" synthcity sdv
say "the 8 baseline generators load (gen_baselines.py --check):"
out=$("$GEN/bin/python" gen_baselines.py --check 2>&1) || ok=1
printf '%s\n' "$out" | grep -v "CRITICAL" | tail -n 12 || true    # synthcity's notes on unused plugins
out=$("$MAIN/bin/python" check_tabpfn.py --import-only 2>&1) || ok=1
printf '%s\n' "$out" | tail -n 3

missing=""
for d in METABRIC TCGA_BRCA DUKE; do [[ -f "input/$d.csv" ]] || missing="$missing input/$d.csv"; done
ckpt=$("$MAIN/bin/python" -c "import config; print(config.TABPFN_CKPT or '')" 2>/dev/null | tail -n 1)
echo
if [[ $ok -ne 0 ]]; then
    die "a check above failed (macos/README_mac.md, 'If something goes wrong')"
fi
say "environments ready."
if [[ -n "$missing" || -z "$ckpt" ]]; then
    say "still to copy into this folder (macos/README_mac.md, step 2):"
    if [[ -n "$missing" ]]; then say "   the data:$missing"; fi
    if [[ -z "$ckpt" ]]; then say "   the TabPFN checkpoint, into tabpfn/"; fi
fi
say "next:  bash macos/run_mac.sh check     then   bash macos/run_mac.sh smoke"
