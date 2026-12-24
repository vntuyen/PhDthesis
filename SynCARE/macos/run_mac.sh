#!/bin/bash
# =============================================================================
# macos/run_mac.sh  —  SynCARE's experiment on a Mac with Apple silicon (M1-M4)
#
#   bash macos/run_mac.sh check      # set-up, data, checkpoint, a TabPFN fit on the Apple GPU (minutes)
#   bash macos/run_mac.sh smoke      # every stage on tiny settings, in a scratch copy (20-40 min)
#   bash macos/run_mac.sh            # the full experiment, every stage; resumable: run it again after a stop
#   bash macos/run_mac.sh cpu        # parts: cpu, gpu, report, splits, stage1, ...
#                                    # (the stages of run_experiment.sh, see bash run_experiment.sh --help)
#
# One-off set-up first: bash macos/setup_mac.sh.  Results: results/report/ (INDEX.md lists every file);
# log: logs/run_experiment_*.log.  The Mac is kept awake while it runs (caffeinate): keep it on power,
# and a MacBook's lid open.  To close the Terminal window during a long run:
#     nohup bash macos/run_mac.sh > logs/mac_run.out 2>&1 &        then:  tail -f logs/mac_run.out
#
# Settings (environment variables, all optional):
#   NCPUS                  CPU workers (default: all cores but one, at most one per 2 GB of memory)
#   GEN_JOBS               baseline-generator fits at a time (default: NCPUS / 2, at most one per 4 GB)
#   SYNCARE_TABPFN_DEVICE  mps (the Apple GPU, default) or cpu
#   DATASETS, N_SPLITS, STOP_ON_ERROR, ...   as for run_experiment.sh
# The run on the Mac is its own run: its numbers can differ from the published ones in the last digits
# (other hardware, Apple GPU instead of an NVIDIA one).
# macOS runs this with bash 3.2: no bash-4 features below.
# =============================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT" || exit 1
say() { echo "[run_mac] $*"; }
die() { echo "[run_mac] ERROR: $*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || die "this script is for macOS (elsewhere: bash run_experiment.sh)"

# ---- the environments made by macos/setup_mac.sh ---------------------------------------------
export PYTHON="${PYTHON:-$ROOT/.venv_mac/bin/python}"
export GEN_PYTHON="${GEN_PYTHON:-$ROOT/.venv_gen_mac/bin/python}"
export CTABGANPLUS_DIR="${CTABGANPLUS_DIR:-$ROOT/external/CTAB-GAN-Plus}"
[[ -x "$PYTHON" ]] || die "no main environment ($PYTHON): run  bash macos/setup_mac.sh  first"

# ---- this Mac: cores and memory --------------------------------------------------------------
ncores=$(sysctl -n hw.physicalcpu 2>/dev/null || echo 4)
mem_gb=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 8589934592) / 1073741824 ))
default_ncpus=$(( ncores > 1 ? ncores - 1 : 1 ))
if (( default_ncpus > mem_gb / 2 )); then default_ncpus=$(( mem_gb / 2 > 0 ? mem_gb / 2 : 1 )); fi
export NCPUS="${NCPUS:-$default_ncpus}"
default_gen=$(( NCPUS / 2 > 0 ? NCPUS / 2 : 1 ))
if (( default_gen > mem_gb / 4 )); then default_gen=$(( mem_gb / 4 > 0 ? mem_gb / 4 : 1 )); fi
export GEN_JOBS="${GEN_JOBS:-$default_gen}"

# ---- macOS settings --------------------------------------------------------------------------
export CACHE_ROOT="${CACHE_ROOT:-$ROOT/.cache_mac}"        # caches of pip, torch, matplotlib, numba, pycox
export OFFLINE="${OFFLINE:-1}"                             # TabPFN from tabpfn/: no downloads
export SYNCARE_TABPFN_DEVICE="${SYNCARE_TABPFN_DEVICE:-mps}"
export PYTORCH_ENABLE_MPS_FALLBACK=1                       # an operation MPS lacks runs on the CPU
unset KMP_DUPLICATE_LIB_OK      # one OpenMP runtime (setup_mac.sh links the bundled copies): a second one
                                # must stop the run with OMP: Error #15, not crash it later at random
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
export PYCOX_DATA_DIR="$CACHE_ROOT/pycox" MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export NUMBA_CACHE_DIR="$CACHE_ROOT/numba" TABPFN_BASE_PATH="$CACHE_ROOT/tabpfn"
mkdir -p "$PYCOX_DATA_DIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TABPFN_BASE_PATH" logs
ulimit -n 4096 2>/dev/null || true                         # macOS allows 256 open files per process by default

# bash 5 from Homebrew if there is one (macOS's own is 3.2; run_experiment.sh works with both)
RUNBASH=/bin/bash
for b in /opt/homebrew/bin/bash /usr/local/bin/bash; do
    if [[ -x "$b" ]]; then RUNBASH="$b"; break; fi
done
# keep the Mac awake (not the display) while the command runs
AWAKE=""
if command -v caffeinate >/dev/null 2>&1; then AWAKE="caffeinate -ims"; fi

chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)
say "$chip, $ncores cores, $mem_gb GB: $NCPUS CPU workers, $GEN_JOBS generator fits at a time, TabPFN on $SYNCARE_TABPFN_DEVICE"

# a TabPFN fit with the checkpoint on the chosen device
tabpfn_device_check() {
    "$PYTHON" - <<'PY'
import time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import config
if not config.TABPFN_CKPT:
    print("[run_mac]   MISSING: TabPFN checkpoint (copy it into tabpfn/: macos/README_mac.md, step 2)")
    raise SystemExit(1)
from tabpfn import TabPFNRegressor
kw = config.tabpfn_kwargs(0)
rng = np.random.default_rng(0)
X = rng.normal(size=(400, 8)); y = X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=400)
try:
    for rep in ("first (loads the model)", "second"):
        t0 = time.time()
        p = TabPFNRegressor(**kw).fit(X[:300], y[:300]).predict(X[300:])
        print(f"[run_mac]   TabPFN on {kw['device']}, {rep} fit: {time.time() - t0:.1f} s, "
              f"correlation with the truth {np.corrcoef(p, y[300:])[0, 1]:.2f}")
except Exception as ex:                                     # noqa: BLE001
    print(f"[run_mac]   FAILED: TabPFN with {config.TABPFN_CKPT} on {kw['device']}: {ex!r}"[:600])
    print("[run_mac]   a damaged or partial checkpoint: copy it again (macos/README_mac.md, step 2);")
    print("[run_mac]   a problem of the Apple GPU: SYNCARE_TABPFN_DEVICE=cpu bash macos/run_mac.sh check")
    raise SystemExit(1)
PY
}

MODE="${1:-all}"
case "$MODE" in
    check)
        "$RUNBASH" run_experiment.sh check; rc=$?
        # one OpenMP runtime per process in both environments (macos/check_openmp.py)
        for env in main gen; do
            if [[ $env == main ]]; then py="$PYTHON"; more=""; else py="$GEN_PYTHON"; more="synthcity sdv"; fi
            [[ -x "$py" ]] || continue
            for order in torch-first torch-last; do
                # shellcheck disable=SC2086
                if out=$("$py" -X faulthandler macos/check_openmp.py "$order" $more 2>&1); then
                    say "OpenMP, $env environment, $order: $(printf '%s\n' "$out" | grep 'RESULT' | sed 's/.*RESULT //')"
                else
                    say "OpenMP, $env environment, $order: FAILED:"
                    printf '%s\n' "$out" | grep -vE "CRITICAL|KeOps|^[[:space:]]*$" | tail -n 20 | sed 's/^/      /'
                    say "fix: bash macos/setup_mac.sh   (links the OpenMP copies of torch and scikit-learn to Homebrew's)"
                    rc=1
                fi
            done
        done
        say "TabPFN with the checkpoint on $SYNCARE_TABPFN_DEVICE:"
        tabpfn_device_check || rc=1
        if [[ $rc -eq 0 ]]; then say "set-up OK.  Next: bash macos/run_mac.sh smoke   (or the full run)"; fi
        exit $rc
        ;;
    smoke)
        # every stage with tiny settings and the real TabPFN, in a scratch copy: results/ untouched
        scratch="${TMPDIR:-/tmp}"; scratch="${scratch%/}/syncare_smoke_$$"
        mkdir -p "$scratch/input" || die "cannot make $scratch"
        rsync -a --exclude 'results' --exclude 'logs' --exclude '.venv*' --exclude '.cache*' \
              --exclude 'external' --exclude 'input' --exclude 'tabpfn' --exclude '.git' "$ROOT/" "$scratch/"
        cp input/*.csv "$scratch/input/" 2>/dev/null || die "no data files in input/ (README.md, Data)"
        ln -s "$ROOT/tabpfn" "$scratch/tabpfn"
        say "smoke test in $scratch (every cohort, 2 splits, tiny models, the real TabPFN)"
        (cd "$scratch" && QUICK=1 N_SPLITS=2 CACHE_ROOT="$CACHE_ROOT" $AWAKE "$RUNBASH" run_experiment.sh)
        rc=$?
        if [[ $rc -eq 0 ]]; then
            say "smoke test passed: every stage runs on this Mac.  Next: bash macos/run_mac.sh"
            rm -rf "$scratch"
        else
            say "smoke test FAILED (above); its folder is kept for a look: $scratch"
        fi
        exit $rc
        ;;
    all)
        shift
        $AWAKE "$RUNBASH" run_experiment.sh all ${1+"$@"}
        exit $?
        ;;
    *)
        $AWAKE "$RUNBASH" run_experiment.sh ${1+"$@"}
        exit $?
        ;;
esac
