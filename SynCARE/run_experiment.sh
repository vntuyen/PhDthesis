#!/usr/bin/env bash
# =============================================================================
# run_experiment.sh  —  SynCARE, end to end
#
#   bash run_experiment.sh                  # everything, in order (resumable)
#   bash run_experiment.sh cpu              # splits, Stage 1, baseline generators, fidelity
#   bash run_experiment.sh gpu              # TabSurv (Stage 2), the 14 methods, scoring, report
#   bash run_experiment.sh report           # tables, figures and numbers from saved results only
#   bash run_experiment.sh check            # check the set-up, run nothing
#   bash run_experiment.sh stage1 tabsurv   # any stages; always run in pipeline order
#
# Stages, in order:
#   check       Python environments, packages, data files, TabPFN checkpoint (check_tabpfn.py)
#   splits      10 train/test splits per cohort (seeds 1042-1051)            prepare_splits.py
#   stage1      SynCARE's generator per split and its files                  SynCARE_stage1.py
#   generators  the 8 baseline generators (own environment)                   gen_baselines.py
#   fidelity    synthetic patients within the receptor subtypes (CPU)         evaluate.py --part fidelity
#   tabsurv     TabSurv on every context of config.TABSURV_RUNS (TabPFN; GPU) SynCARE_stage2.py
#   methods     the 14 recommendation methods (TabPFN for the S-learner)      methods.py
#   scoring     every recommender within the receptor subtypes, the tests     evaluate.py --part rec
#   report      the tables (.csv), figures and numbers                        report.py
# Groups: cpu = splits stage1 generators fidelity;  gpu = tabsurv methods scoring report;  all = both.
#
# Every stage skips finished work, so the same command resumes an interrupted run.  Exit code 0 only if every
# stage succeeded.  Outputs: results/ (SYNCARE_OUT_ROOT); tables, figures and numbers in results/report/.
#
# Settings (environment variables, all optional):
#   PYTHON           main environment: torch, TabPFN, ...     (default: python3; setup_main_env.sh)
#   GEN_PYTHON       generator environment: SDV, synthcity     (default: $GEN_VENV/bin/python)
#   GEN_VENV         made by setup_gen_env.sh                  (default: ./.venv_gen)
#   CTABGANPLUS_DIR  official CTAB-GAN+ code                   (default: ./external/CTAB-GAN-Plus)
#   TABPFN_CKPT      TabPFN checkpoint, file or folder         (default: ./tabpfn/, see config.py)
#   DATASETS         cohorts, e.g. "DUKE TCGA_BRCA" or DUKE:TCGA_BRCA (default: every cohort of the stage)
#   N_SPLITS         splits per cohort                         (default: config.N_SPLITS = 10)
#   NCPUS            CPU cores to use                          (default: the batch job's cores, else all)
#   GEN_JOBS         parallel baseline-generator fits          (default: NCPUS / 2)
#   QUICK=1          smoke test: tiny Stage 1 and generators, 2 splits (with SYNCARE_FAKE_TABPFN=1 no TabPFN
#                    either; never for results: the report flags it).  Writes to results_smoke/ unless
#                    SYNCARE_OUT_ROOT is set, so the results in results/ stay as they are
#   SYNCARE_OUT_ROOT folder for the outputs                    (default: results)
#   OFFLINE=1        no Hugging Face / TabPFN network access (cluster compute nodes)
#   CACHE_ROOT       folder for pip / torch / HF / matplotlib caches
#   STOP_ON_ERROR=1  stop at the first failed stage (default: run the rest, report at the end)
# =============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || exit 1

ORDER="check splits stage1 generators fidelity tabsurv methods scoring report"
CPU_GROUP="splits stage1 generators fidelity"
GPU_GROUP="tabsurv methods scoring report"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

want=""
[[ $# -eq 0 ]] && set -- all
for a in "$@"; do
    case "$a" in
        -h|--help|help) usage; exit 0 ;;
        all) want="$want $CPU_GROUP $GPU_GROUP" ;;
        cpu) want="$want $CPU_GROUP" ;;
        gpu) want="$want $GPU_GROUP" ;;
        check|splits|stage1|generators|fidelity|tabsurv|methods|scoring|report) want="$want $a" ;;
        *) echo "run_experiment.sh: unknown stage or group '$a' (see: bash run_experiment.sh --help)" >&2; exit 2 ;;
    esac
done
STAGES=""
for s in $ORDER; do
    case " $want " in *" $s "*) STAGES="$STAGES $s" ;; esac
done
STAGES="${STAGES# }"
has() { case " $STAGES " in *" $1 "*) return 0 ;; esac; return 1; }

# ---- settings ----------------------------------------------------------------
PYTHON="${PYTHON:-python3}"
GEN_VENV="${GEN_VENV:-$HERE/.venv_gen}"
GEN_PYTHON="${GEN_PYTHON:-$GEN_VENV/bin/python}"
export CTABGANPLUS_DIR="${CTABGANPLUS_DIR:-$HERE/external/CTAB-GAN-Plus}"
QUICK="${QUICK:-0}"
OFFLINE="${OFFLINE:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"
NCPUS="${NCPUS:-${PBS_NCPUS:-${SLURM_CPUS_PER_TASK:-}}}"
if [[ -z "$NCPUS" ]]; then
    NCPUS=$("$PYTHON" -c 'import os; print(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 4)' \
        2>/dev/null || echo 4)
fi
if [[ "$QUICK" == "1" && -z "${SYNCARE_OUT_ROOT:-}" ]]; then
    export SYNCARE_OUT_ROOT=results_smoke          # a smoke test never writes over the results in results/
fi
GEN_JOBS="${GEN_JOBS:-$(( NCPUS / 2 > 0 ? NCPUS / 2 : 1 ))}"
GEN_THREADS=$(( NCPUS / GEN_JOBS > 0 ? NCPUS / GEN_JOBS : 1 ))
[[ "$QUICK" == "1" ]] && N_SPLITS="${N_SPLITS:-2}"
DATASETS="${DATASETS:-}"
DATASETS="${DATASETS//[:+,]/ }"
N_SPLITS="${N_SPLITS:-}"
NS_ARG=""
[[ -n "$N_SPLITS" ]] && NS_ARG="--n_splits $N_SPLITS"
QUICK_ARG=""
[[ "$QUICK" == "1" ]] && QUICK_ARG="--quick"

export PYTHONUNBUFFERED=1 DO_NOT_TRACK=1 TABPFN_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_TELEMETRY=1 \
       SDV_DISABLE_TELEMETRY=1 TQDM_DISABLE=1
if [[ "$OFFLINE" == "1" ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi
if [[ -n "${CACHE_ROOT:-}" ]]; then
    export XDG_CACHE_HOME="$CACHE_ROOT" PIP_CACHE_DIR="$CACHE_ROOT/pip" TORCH_HOME="$CACHE_ROOT/torch" \
           HF_HOME="$CACHE_ROOT/huggingface" MPLCONFIGDIR="$CACHE_ROOT/matplotlib" \
           NUMBA_CACHE_DIR="$CACHE_ROOT/numba" KEOPS_CACHE_FOLDER="$CACHE_ROOT/keops" \
           TABPFN_BASE_PATH="$CACHE_ROOT/tabpfn" XDG_DATA_HOME="$CACHE_ROOT/share" \
           PYCOX_DATA_DIR="$CACHE_ROOT/pycox"
    mkdir -p "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" \
             "$KEOPS_CACHE_FOLDER" "$TABPFN_BASE_PATH" "$XDG_DATA_HOME" "$PYCOX_DATA_DIR"
fi

# ---- log ---------------------------------------------------------------------
mkdir -p logs
JOB="${PBS_JOBID:-${SLURM_JOB_ID:-}}"; JOB="${JOB%%.*}"
LOG="logs/run_experiment_$(date '+%Y%m%d_%H%M%S')${JOB:+_$JOB}.log"
exec > >(tee -a "$LOG") 2>&1
now() { date '+%F %T'; }
say() { echo "[$(now)] $*"; }
rule() { echo "============================================================================"; }
py_config() { "$PYTHON" -c "import config; print($1)" 2>/dev/null | tail -n 1; }

# ---- set-up check --------------------------------------------------------------
check_setup() {        # check_setup ALL: 1 checks everything, 0 only what the requested stages need
    local all="$1" ok=0 need_main=0 need_data=0 need_gen=0 need_tabpfn=0 s
    if [[ "$all" == "1" ]]; then need_main=1; need_data=1; need_gen=1; need_tabpfn=1; fi
    for s in splits stage1 fidelity tabsurv methods scoring report; do has "$s" && need_main=1; done
    has splits && need_data=1
    has generators && need_gen=1
    { has tabsurv || has methods; } && need_tabpfn=1
    [[ "${SYNCARE_FAKE_TABPFN:-0}" == "1" ]] && need_tabpfn=0
    say "check: folder $HERE"
    if [[ "$need_main" == "1" ]]; then
        if ! command -v "$PYTHON" >/dev/null 2>&1; then
            say "  MISSING: the main Python ($PYTHON); set PYTHON=/path/to/python"; return 1
        fi
        say "  main Python: $("$PYTHON" --version 2>&1) ($(command -v "$PYTHON"))"
        "$PYTHON" - "$need_data" <<'PY' || ok=1
import importlib, os, sys
miss = []
for m in ["numpy", "pandas", "scipy", "sklearn", "torch", "matplotlib", "pyarrow", "lifelines", "sksurv", "xgboost",
          "econml", "tabpfn"]:
    try:
        importlib.import_module(m)
    except Exception as ex:                                     # noqa: BLE001
        miss.append(f"{m} ({type(ex).__name__})")
if miss:
    print("[check]   note: not importable in the main environment: " + ", ".join(miss)
          + "  (bash setup_main_env.sh; report.py alone needs only numpy, pandas, scipy, matplotlib)")
try:
    import config
except Exception as ex:                                         # noqa: BLE001
    print(f"[check]   MISSING: config.py does not import: {ex!r}")
    sys.exit(1)
gone = sorted({c["data_file"] for c in config.ALL_CONFIGS if not os.path.isfile(c["data_file"])})
print("[check]   cohorts    :", ", ".join(config.DATASET_NAMES))
if gone and sys.argv[1] == "1":
    print("[check]   MISSING data files: " + ", ".join(gone) + "  (README.md, Data)")
sys.exit(1 if gone and sys.argv[1] == "1" else 0)
PY
    fi
    if [[ "$need_tabpfn" == "1" ]]; then
        local tp ck
        if tp=$("$PYTHON" check_tabpfn.py --import-only 2>&1); then
            printf '%s\n' "$tp" | sed 's/^/[check]   /'
        else
            printf '%s\n' "$tp" | sed 's/^/[check]   /'
            say "  MISSING: TabPFN does not import in the main environment (above)"; ok=1
        fi
        ck=$(py_config "config.TABPFN_CKPT")
        if [[ -n "$ck" && "$ck" != "None" ]]; then
            say "  TabPFN checkpoint: $ck"
        else
            say "  MISSING: TabPFN checkpoint (put it in ./tabpfn/ or set TABPFN_CKPT; README.md, TabPFN)"; ok=1
        fi
    fi
    if [[ "$need_gen" == "1" ]]; then
        if [[ -x "$GEN_PYTHON" ]]; then
            say "  generator Python: $("$GEN_PYTHON" --version 2>&1) ($GEN_PYTHON)"
        else
            say "  MISSING: generator environment $GEN_PYTHON  (bash setup_gen_env.sh, or set GEN_PYTHON)"; ok=1
        fi
        if [[ -d "$CTABGANPLUS_DIR/model" ]]; then
            say "  CTAB-GAN+ code: $CTABGANPLUS_DIR"
        else
            say "  MISSING: CTAB-GAN+ code in $CTABGANPLUS_DIR  (setup_gen_env.sh clones it)"; ok=1
        fi
    fi
    [[ $ok -eq 0 ]] && say "  set-up OK"
    return $ok
}

# ---- stages ---------------------------------------------------------------------
NAMES=(); CODES=(); MINS=()
record() { NAMES+=("$1"); CODES+=("$2"); MINS+=("$3"); }
OUT="$(py_config config.OUT_ROOT)"; OUT="${OUT:-results}"

finish() {
    rule
    say "summary ($(( (SECONDS + 30) / 60 )) min in total):"
    local bad=0 i=0
    while [[ $i -lt ${#NAMES[@]} ]]; do
        if [[ ${CODES[$i]} -eq 0 ]]; then
            printf '    %-12s ok      (%s min)\n' "${NAMES[$i]}" "${MINS[$i]}"
        else
            printf '    %-12s FAILED  (exit %s, %s min)\n' "${NAMES[$i]}" "${CODES[$i]}" "${MINS[$i]}"; bad=1
        fi
        i=$((i + 1))
    done
    [[ -f "$OUT/evaluation/evaluation.md" ]] && say "hypotheses and data checks: $OUT/evaluation/evaluation.md"
    [[ -f "$OUT/report/INDEX.md" ]] && say "tables, figures, numbers: $OUT/report/ (INDEX.md, syncare_summary.md)"
    say "log: $LOG"
    rule
    exit $bad
}

run_stage() {          # run_stage NAME COMMAND...
    local name="$1"; shift
    rule; say "▶ $name:  $*"; rule
    local t0=$SECONDS rc
    "$@"
    rc=$?
    local m=$(( (SECONDS - t0 + 30) / 60 ))
    record "$name" "$rc" "$m"
    if [[ $rc -eq 0 ]]; then say "✓ $name done ($m min)"; else say "✗ $name failed (exit $rc, $m min)"; fi
    if [[ $rc -ne 0 && "$STOP_ON_ERROR" == "1" ]]; then finish; fi
    return $rc
}

TABPFN_STATE=""
tabpfn_ok() {          # checked once, before the first TabPFN stage
    [[ "${SYNCARE_FAKE_TABPFN:-0}" == "1" ]] && return 0
    if [[ -z "$TABPFN_STATE" ]]; then
        local gpu=""
        if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then gpu="--require-gpu"; fi
        if "$PYTHON" check_tabpfn.py $gpu; then TABPFN_STATE=ok; else TABPFN_STATE=failed; fi
    fi
    [[ "$TABPFN_STATE" == "ok" ]]
}

not_started() {
    record "$1" 3 0
    say "✗ $1: TabPFN does not load (check_tabpfn.py above); not started"
    [[ "$STOP_ON_ERROR" == "1" ]] && finish
    return 0
}

rule
say "SynCARE   stages: $STAGES"
say "host $(hostname)${JOB:+   job $JOB}   CPUs $NCPUS   generator fits in parallel $GEN_JOBS   outputs $OUT/"
[[ "$QUICK" == "1" ]] && say "QUICK=1: smoke-test settings (never for results)"
[[ "${SYNCARE_FAKE_TABPFN:-0}" == "1" ]] && say "SYNCARE_FAKE_TABPFN=1: TabPFN replaced by gradient boosting (smoke test only)"
rule

if has check; then
    run_stage check check_setup 1
    rc=$?
    [[ "$STAGES" == "check" || $rc -ne 0 ]] && finish
elif ! check_setup 0; then
    say "fix the items marked MISSING above (details: bash run_experiment.sh check), then run again"
    exit 1
fi

# cohorts: every cohort of the stage unless DATASETS is set (scenario A for the generators, fidelity and methods)
ALL_DS="$(py_config "' '.join(config.DATASET_NAMES)")"
A_DS="$(py_config "' '.join(config.COHORTS_A)")"
pick() {               # pick "LIST": DATASETS restricted to LIST, or LIST
    if [[ -z "$DATASETS" ]]; then echo "$1"; return; fi
    local d out=""
    for d in $DATASETS; do [[ " $1 " == *" $d "* ]] && out="$out $d"; done
    echo "${out# }"
}
CPU_ENV="env SYNCARE_NCPUS=$NCPUS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
GPU_ENV="env SYNCARE_NCPUS=$NCPUS OMP_NUM_THREADS=$NCPUS MKL_NUM_THREADS=$NCPUS OPENBLAS_NUM_THREADS=$NCPUS \
NUMEXPR_NUM_THREADS=$NCPUS LOKY_MAX_CPU_COUNT=$NCPUS"

# shellcheck disable=SC2086,SC2046   # NS_ARG, QUICK_ARG, *_ENV and the cohort lists split into words on purpose
{
if has splits; then
    run_stage splits $CPU_ENV "$PYTHON" prepare_splits.py --dataset $(pick "$ALL_DS") $NS_ARG || finish
fi
if has stage1; then
    run_stage stage1 $CPU_ENV "$PYTHON" SynCARE_stage1.py --dataset $(pick "$ALL_DS") --jobs "$NCPUS" $NS_ARG $QUICK_ARG
fi
if has generators; then
    run_stage generators $CPU_ENV "$GEN_PYTHON" gen_baselines.py --dataset $(pick "$A_DS") \
        --jobs "$GEN_JOBS" --threads "$GEN_THREADS" $NS_ARG $QUICK_ARG
fi
if has fidelity; then
    run_stage fidelity $CPU_ENV "$PYTHON" evaluate.py --part fidelity --dataset $(pick "$A_DS") --jobs "$NCPUS" $NS_ARG
fi
if has tabsurv; then
    if tabpfn_ok; then
        run_stage tabsurv $GPU_ENV "$PYTHON" SynCARE_stage2.py --dataset $(pick "$ALL_DS") $NS_ARG
    else
        not_started tabsurv
    fi
fi
if has methods; then
    if tabpfn_ok; then
        run_stage methods $GPU_ENV "$PYTHON" methods.py --dataset $(pick "$A_DS") $NS_ARG
    else
        not_started methods
    fi
fi
if has scoring; then
    run_stage scoring "$PYTHON" evaluate.py --part rec --dataset $(pick "$ALL_DS") $NS_ARG
fi
if has report; then
    run_stage report "$PYTHON" report.py
fi
}

finish
