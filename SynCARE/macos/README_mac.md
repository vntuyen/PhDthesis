# Running SynCARE on a Mac with Apple silicon (M1–M4)

The same experiment as in the container (`container/Dockerfile`, `README.md`), run natively on macOS: the scripts
here only make the environments and choose the workers and the TabPFN device, then call `run_experiment.sh`, which
takes every setting from `config.py` (cohorts, splits, Stage 1 and 2, the comparators, the tests and the report).
The environments come from the same requirement files as the container, with the same torch, tabpfn, synthcity and
SDV versions (and `container/constraints-*.txt`, when filled, pins the rest for both). The CPU stages use all cores;
TabPFN runs on the Apple GPU through Metal (MPS), which TabPFN 10.2 supports. The numbers can differ from the
published ones (`results/`, run on NVIDIA GPUs) in the last digits (another GPU, other numerical libraries), so
compare recommenders within one run.

| File | Role |
|---|---|
| `macos/setup_mac.sh` | one-time set-up: both Python environments, CTAB-GAN+, checks |
| `macos/run_mac.sh` | `check`, `smoke`, the full run or any stages, with the Mac's settings |
| `macos/check_openmp.py` | one OpenMP runtime per process: torch, XGBoost, LightGBM and scikit-learn run together (setup and `check`) |

TabPFN is most of the work of the GPU part (TabSurv on every context and the S-learner); the CPU part is Stage 1 and
the eight baseline generators, one fit per cohort, split and generator.

## Steps

**0. Once per Mac.** Install Xcode's command-line tools (`xcode-select --install`, for git) and
Homebrew (https://brew.sh). About 10 GB free disk; keep the Mac on its power adapter.

**1. The code.** Clone the repository with git (or download and unzip it from GitHub) and open a Terminal in its
folder.

**2. The data and the TabPFN checkpoint** (not in the code). Copy the three cohort files
(`input/DUKE.csv`, `input/METABRIC.csv`, `input/TCGA_BRCA.csv`) into `input/`,
and the TabPFN checkpoint (`tabpfn-v3.5-20260909.safetensors`) into `tabpfn/`. From a cluster where you have them:

```bash
rsync -av <user>@<data mover>:<SynCARE folder on the cluster>/input/ input/
rsync -avL <user>@<data mover>:<SynCARE folder on the cluster>/tabpfn/ tabpfn/   # -L: the file, not its link
```

Copying `input/splits/` too keeps the splits identical to the cluster's run. Either way, the splits step compares
your splits with those of the published results (`input/split_fingerprints.csv`).

**3. Set up** (10–20 min, once):

```bash
bash macos/setup_mac.sh
```

It installs `libomp` (OpenMP: XGBoost and LightGBM load it from Homebrew), `uv` and `bash` with
Homebrew, makes `.venv_mac/` (torch 2.8.0, tabpfn 10.2.0, requirements.txt) and `.venv_gen_mac/`
(torch 2.2.2, synthcity 0.2.12, SDV 2.2.0), clones CTAB-GAN+ into `external/`, and checks them.

One OpenMP runtime per process: torch and scikit-learn each bring their own copy of
`libomp.dylib`, while XGBoost and LightGBM load Homebrew's. Two OpenMP runtimes in one process
crash macOS processes at random (`Segmentation fault: 11`; it happened in the generator
environment, with torch 2.2.2 and XGBoost 2.1.4). The setup therefore turns each bundled copy
into a link to Homebrew's `libomp`, and `macos/check_openmp.py` checks it: torch, XGBoost,
LightGBM and scikit-learn run together on 2 threads, imported in both orders, and exactly one
OpenMP runtime may be loaded. The settings of the experiment are untouched by this.

Nothing is compiled: every package of both environments has an Apple-silicon wheel for Python
3.10 or is pure Python (checked against PyPI, 5 Dec 2026), once scikit-survival's dependency
`ecos` is left out. ecos has no Apple-silicon wheel, does not compile with uv's Python on some
Macs, and serves only scikit-survival's SVMs, which SynCARE does not use (it uses
RandomSurvivalForest, CoxPHSurvivalAnalysis and the C-index).

**4. Check:**

```bash
bash macos/run_mac.sh check        # environments, data, one OpenMP runtime, a TabPFN fit on the Apple GPU
```

**5. Optional smoke test** (20–40 min): every stage with tiny models and the real TabPFN, in a scratch copy, so
`results/` stays untouched.

```bash
bash macos/run_mac.sh smoke
```

**6. The run**, in the Terminal (keep the window open):

```bash
bash macos/run_mac.sh
```

or detached, so the Terminal window can be closed:

```bash
nohup bash macos/run_mac.sh > logs/mac_run.out 2>&1 &
tail -f logs/mac_run.out           # Ctrl-C stops watching, not the run
```

- The Mac is kept awake while it runs (`caffeinate`). A MacBook still sleeps when its lid is closed: keep it open,
  and turn Low Power Mode off.
- Every stage skips finished work: after a stop (or a restart), run the same command again.
- Parts only: `bash macos/run_mac.sh cpu` (splits, Stage 1, generators, fidelity), `bash macos/run_mac.sh gpu`
  (TabSurv, the methods, scoring, report), `bash macos/run_mac.sh report`.
- To stop it: `pkill -f run_experiment.sh` (then run the same command again to resume).

**7. Results:** `results/report/` (every table as `.csv`, the figures, `syncare_numbers.csv`; the list in
`results/report/INDEX.md`), the hypotheses in `results/evaluation/evaluation.md`, logs in `logs/`. The run writes
over the published results in `results/`: `git diff results/` shows what changed, and `git checkout -- results`
brings the published files back (or run with `SYNCARE_OUT_ROOT=results_mac` to keep them as they are).

## Settings

| Variable | Default | |
|---|---|---|
| `NCPUS` | all cores but one, at most one per 2 GB of memory | CPU workers of Stage 1 and fidelity |
| `GEN_JOBS` | `NCPUS / 2`, at most one per 4 GB | baseline-generator fits at a time |
| `SYNCARE_TABPFN_DEVICE` | `mps` | `cpu` puts TabPFN on the CPU |
| `DATASETS`, `N_SPLITS`, `STOP_ON_ERROR` | | as for `run_experiment.sh` (`bash run_experiment.sh --help`) |

`run_mac.sh` also sets: `OFFLINE=1` (no downloads), caches in `.cache_mac/` (pip, torch, matplotlib,
numba, pycox), and `PYTORCH_ENABLE_MPS_FALLBACK=1` (an operation MPS lacks runs on the CPU instead
of failing). It unsets `KMP_DUPLICATE_LIB_OK`: a second OpenMP runtime then stops a process at once
with `OMP: Error #15` rather than crashing it hours later.

## If something goes wrong

| Message | Fix |
|---|---|
| `Xcode Command Line Tools missing` | `xcode-select --install`, then `bash macos/setup_mac.sh` again |
| `Homebrew missing` | install it from https://brew.sh |
| `XGBoost Library (libxgboost.dylib) could not be loaded` | `brew install libomp` (setup does this) |
| setup stopped at `ecos` (`_ecos...darwin.so` returned non-zero exit status) | an earlier `setup_mac.sh`; this one leaves ecos out: run `bash macos/setup_mac.sh` again |
| `Apple GPU: NOT available` | macOS 12.3 or later and an Apple-silicon Mac are needed; TabPFN then runs on the CPU |
| `Segmentation fault: 11`, `OMP: Error #15`, or `check` says `OpenMP ... FAILED` | two OpenMP runtimes in one process (a reinstall of torch or scikit-learn brings its copy back): `bash macos/setup_mac.sh` links it again |
| TabPFN `out of memory` on MPS | close other apps, or `SYNCARE_TABPFN_DEVICE=cpu` |
| the Mac becomes unresponsive, or a stage is killed | fewer workers: `NCPUS=8 GEN_JOBS=3 bash macos/run_mac.sh` |
| a stage `FAILED` | read `logs/run_experiment_*.log`; run the same command again (finished work is kept) |

To start over: `REBUILD=1 bash macos/setup_mac.sh` makes both environments again; deleting `input/splits/` and the
run's own outputs (`results/synthetic/`, `results/tabsurv/`, `results/methods/`) recomputes everything.
