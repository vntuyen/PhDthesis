# SynCARE — Synthetic Context Augmentation for treatment REcommendation

SynCARE adds synthetic patients to the context of an in-context treatment recommender where a treatment was
received by few patients of a breast-cancer subtype. This repository holds SynCARE's code, the experiment that
evaluates it on three breast-cancer cohorts, and the published results of that experiment in `results/`, the folder
every run writes to.

- **Stage 1** (`SynCARE_stage1.py`, `syncare/`). One treatment-aware diffusion generator per training split,
  conditioned on the receptor subtype (HR+/HER2−, HER2+, TNBC) and a subtype embedding from similarity network
  fusion, trained under a joint mask and an overlap-weighted outcome mask with arm-specific Cox heads. After
  sampling, covariates are mapped to each subtype's marginals and survival is drawn from a subtype-specific Cox
  outcome model with treatment × covariate terms. The target-trial sampler draws covariates within each subtype,
  assigns treatment 1:1 and draws survival under the assigned arm (`SynCARE_coxR`).
- **Stage 2** (`SynCARE_stage2.py`, `syncare/tabsurv.py`, `syncare/controls.py`). TabSurv predicts the benefit of
  treatment in context with TabPFN. The context is the real training split plus synthetic patients only for a
  *sparse arm*: the arm of a subtype with fewer than 15 real patients, filled up to the size of the other arm.
  Five such contexts with disjoint synthetic patients are averaged, and treatment is advised when the predicted
  gain in restricted mean survival time (RMST) exceeds 2% of the horizon τ.

## Results in brief

From `results/` (10 splits per cohort; the full set of statements is in `results/report/syncare_summary.md`, each
checked against the numbers):

- In the subtypes with a sparse arm (scenario A: DUKE and TCGA-BRCA as they are), SynCARE's advice separated the
  RMST of patients treated as advised from the others' by 4.55 points of τ more than TabSurv on the real split
  (H1, Holm p = 0.0014), and gained 2.71 points more over random advice than TabSurv with the same 2% margin (H2,
  Holm p = 0.0014). Both held under induced scarcity in METABRIC (scenario B: +1.91, Holm p = 0.020; +3.10, Holm
  p = 0.0024). The Nadeau–Bengio intervals per cohort, which allow for the patients that repeated splits share,
  all include zero, and the gain over random advice comes mostly from TCGA-BRCA.
- SynCARE's synthetic patients were the closest of nine generators to the real patients within the subtypes (mean
  rank 2.69 over six fidelity metrics; next SurvivalCTGAN, 3.46).
- CTAB-GAN+, in the same targeted context, came closest to SynCARE's gain over random advice (2.1 against 2.5;
  not significant after Holm). The DR-learner's gain (3.1) did not differ significantly from SynCARE's, but it
  advised treatment to 57% of the patients against 32%, with a significantly lower RMST difference.

## What the code reproduces

| | |
|---|---|
| Cohorts | DUKE (chemotherapy, τ = 4 y), METABRIC (chemotherapy, τ = 10 y), TCGA-BRCA (radiotherapy, τ = 4 y), each with its receptor subtypes |
| Splits | 10 per cohort, seeds 1042–1051, stratified by subtype × treatment × event; 80% of the treated patients in the test split (`config.TREATED_TEST`) |
| Scenario A | the three cohorts as they are: in DUKE and TCGA-BRCA every subtype has a sparse arm |
| Scenario B | METABRIC with 5 or 10 treated patients per training subtype (the same test splits as METABRIC) |
| Stage 1 comparison | SynCARE vs 8 baseline generators (Gaussian copula, CTGAN, TVAE, CTAB-GAN+, TabDDPM, SurvivalGAN, SurvivalCTGAN, SurVAE), ablations A1 (target-trial sampler), A2 (no subtype conditioning), A3 (no post-processing), and the real held-out patients as reference; six distances within the receptor subtypes |
| Stage 2 comparison | SynCARE vs TabSurv on the real split (benefit > 0, and with the same 2% margin), TabSurv + each baseline generator in the same targeted context, the 14 recommendation methods (`methods.py`), Treat all, Treat none; six ablations of SynCARE |
| Metric | within each receptor subtype of the test split: RMST difference of the patients whose received treatment matched the advice minus those whose treatment did not (Kaplan–Meier, % of τ), and its gain over random advice to as many patients (1,000 draws) |
| Tests | H1 (SynCARE vs TabSurv with its own rule, RMST difference) and H2 (SynCARE vs TabSurv with the same margin, gain over random advice), fixed before the splits were drawn: two-sided Wilcoxon signed-rank over cohort × split units of the subtypes with a sparse arm, Holm over the two; Nadeau–Bengio intervals per cohort |

Every setting is in `config.py`; `report.py` writes every table, figure and number.

## The published results

`results/` holds the results of the published run, in the folders a run writes. Only aggregates are published: the
cohort files (available on request, `input/README.md`) and the patient-level outputs derived from them (splits,
synthetic patients, fitted generators, per-patient predictions and advice) stay out of the repository
(`.gitignore`).

| Folder | Holds |
|---|---|
| `results/report/` | every table (`syncare_table_*.csv`), figure (`syncare_fig_*.pdf/.png` + the plotted data `.csv`), `syncare_numbers.csv` (the 588 numbers quoted in the text, as key and value), `syncare_summary.md` (the results in brief and the statements of the text, each checked against the numbers), `INDEX.md` (what each file and each table's columns are, and the recommenders' codes) |
| `results/evaluation/` | per cell (cohort × split × subtype × recommender): RMST difference, gain over random advice, share advised (`cells.csv`); every test (`tests.csv`); fidelity per generator (`fidelity.csv`); Kaplan–Meier curves (`km.csv`); the split design (`design.csv`, `sizes.csv`); the verdict on the hypotheses (`evaluation.md`); the stage logs |
| `results/tabsurv/tabsurv_runs.csv` | the log of the 530 TabSurv runs (contexts, synthetic patients added and repeated, share advised) |

The tables, figures and numbers rebuild from these files in seconds, without data, GPU or TabPFN (numpy, pandas,
scipy and matplotlib suffice; the tests also need pytest):

```bash
python report.py --out /tmp/report           # then compare /tmp/report with results/report/
pip install pytest                           # if it is not installed
python -m pytest tests/test_results.py       # the same as a test: the numbers, summary and index exactly,
                                             # the tables to 1e-9 (their last digits vary with numpy/pandas)
```

## Layout

| File | What it does |
|---|---|
| `config.py` | cohorts, splits, Stage 1 and 2 settings, the TabSurv runs, the hypotheses, output folders |
| `prepare_splits.py` | the train/test splits → `input/splits/`, compared with the published ones (`input/split_fingerprints.csv`) |
| `SynCARE_stage1.py` | SynCARE's generator per split and its files (`syncare/generator.py`, `model.py`, `schema.py`, `subtypes.py`, `snf.py`, `receptor.py`, `postprocess.py`) |
| `gen_baselines.py` | the 8 baseline generators (own environment) |
| `SynCARE_stage2.py` | TabSurv on every context (`syncare/tabsurv.py`, `syncare/controls.py`) |
| `methods.py` | the 14 recommendation methods |
| `evaluate.py` | fidelity within the subtypes (`syncare/receptor_fidelity.py`); every recommender scored within the subtypes and the tests (`syncare/scoring.py`) |
| `report.py`, `report_io.py` | the tables, figures and numbers → `results/report/` |
| `run_experiment.sh` | every stage in order, resumable |
| `results/` | the published results (above); a run writes here |
| `input/` | where the cohort files go (sources and requests: `input/README.md`) and the fingerprints of the published splits |
| `container/` | the container image of the published run (`Dockerfile`), its build into one Apptainer/Singularity file, running commands in it, and version pins |
| `setup_main_env.sh`, `setup_gen_env.sh`, `requirements*.txt` | the two Python environments without the container |
| `macos/` | the same experiment on a Mac with Apple silicon (`macos/README_mac.md`) |
| `check_tabpfn.py` | checks that TabPFN imports and runs with the checkpoint |
| `tests/` | unit tests and the rebuild of the published results (`python -m pytest tests`, in the main environment with pytest) |

## Reproducing the experiment

### 1. Data and TabPFN

**Cohorts.** One CSV per cohort in `input/` (`DUKE.csv`, `METABRIC.csv`, `TCGA_BRCA.csv`). The prepared files used
for the published results are available from the authors on request. They come from public sources: the
Duke-Breast-Cancer-MRI collection of The Cancer Imaging Archive (DUKE), and cBioPortal (METABRIC, TCGA-BRCA);
`input/README.md` gives the links and references, the columns, the patients analysed, and the columns that are
dropped because they would leak the treatment or an outcome (the co-treatments and vital status in METABRIC,
pathologic complete response in DUKE). The splits stage tells you whether your files give the published splits byte
for byte (`input/split_fingerprints.csv`).

**TabPFN checkpoint.** The TabPFN v3.5 regressor checkpoint, `tabpfn-v3.5-20260909.safetensors`, is distributed by
Prior Labs under its own licence and is not part of this repository. Download it as the TabPFN documentation
describes and put the file in `tabpfn/` (or set `TABPFN_CKPT=/path/to/file`); it is used in place, so compute nodes
need no network.

### 2. Environments

The experiment needs two Python environments that cannot be merged: TabPFN (≥ 9.2) needs torch ≥ 2.5, and synthcity
(4 of the 8 baseline generators) pins torch < 2.3.

**A. The container (the environments of the published run).** `container/Dockerfile` builds both environments and
CTAB-GAN+ into one image (Linux x86-64; torch 2.8.0 built for CUDA 12.6, tabpfn 10.2.0, synthcity 0.2.12,
SDV 2.2.0). Code, data, checkpoint and results stay outside the image.

```bash
docker build -f container/Dockerfile -t syncare .        # Docker
bash container/build_on_mac.sh                           # or one Apptainer/Singularity file, container/syncare.sif
                                                         # (Docker on macOS or Linux; clusters rarely allow builds)
bash container/run_in_container.sh container/syncare.sif bash run_experiment.sh check
```

`container/run_in_container.sh` runs any command with the image's environments in the repository's folder: it
binds the folder, keeps the host's environment out, uses the GPU where there is one and puts caches in
`.cache_container/`. With Docker: `docker run --gpus all -v "$PWD":/work -w /work syncare bash run_experiment.sh`.

**B. Without the container** (Linux, Python 3.10 tested):

```bash
bash setup_main_env.sh           # -> .venv/  torch 2.8.0 (CUDA 12.6), tabpfn 10.2.0, requirements.txt
                                 #    (TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu without a GPU)
source .venv/bin/activate
bash setup_gen_env.sh            # -> .venv_gen/ and external/CTAB-GAN-Plus/ (run_experiment.sh finds both)
```

**C. A Mac with Apple silicon:** `bash macos/setup_mac.sh`, then `bash macos/run_mac.sh check` and
`bash macos/run_mac.sh` (TabPFN on the Apple GPU; `macos/README_mac.md`).

`container/constraints-main.txt` and `container/constraints-gen.txt` pin the package versions of the published run's
image when filled (`container/pin_versions.sh` writes them from the image's version lists); the Dockerfile and every
setup script install the pinned versions. An empty file leaves the build to the newest versions compatible with
`requirements*.txt`.

### 3. Running

```bash
bash run_experiment.sh check     # set-up check only: environments, data, checkpoint, TabPFN
bash run_experiment.sh           # everything, resumable
bash run_experiment.sh cpu       # splits, Stage 1, baseline generators, fidelity
bash run_experiment.sh gpu       # TabSurv, the 14 methods, scoring and tests, report
bash run_experiment.sh report    # tables, figures and numbers from saved results (seconds)
bash run_experiment.sh --help    # every stage and setting
```

The published run took about 3–5 h for the CPU part on 48 cores and 3–6 h for the GPU part on one NVIDIA V100.
Every stage skips finished work, so after a stop the same command resumes.

**On a cluster**, run the CPU part and then the GPU part as two batch jobs, each executing the same command in the
repository's folder (in the container: `bash container/run_in_container.sh /path/to/syncare.sif bash
run_experiment.sh cpu`, then `... gpu`). Settings for compute nodes: `OFFLINE=1` (no downloads), `CACHE_ROOT=<a
writable folder>` (caches outside a small home quota), `NCPUS` (default: the job's cores, from `PBS_NCPUS` or
`SLURM_CPUS_PER_TASK`). Build the environments or copy the image on a node with internet access.

**Smoke test** (minutes, with gradient boosting standing in for TabPFN; never for results, and the report says so).
It writes to `results_smoke/`, so the published results stay as they are:

```bash
QUICK=1 SYNCARE_FAKE_TABPFN=1 bash run_experiment.sh
```

### 4. Comparing with the published results

A run writes to `results/` and replaces the published files with its own, so `git diff results/` shows every
difference (start with `git diff results/report/syncare_summary.md` and `results/report/syncare_numbers.csv`), and
`git checkout -- results` brings the published files back. To keep them untouched instead, write elsewhere and
compare the two folders:

```bash
SYNCARE_OUT_ROOT=results_rerun bash run_experiment.sh
diff -r results/report results_rerun/report
```

With the published splits (identical fingerprints) and the container's environment, the numbers should agree
closely with the published ones. They need not agree to the last digit: TabPFN on a GPU and torch's CPU kernels are
not bit-for-bit deterministic across processors, GPU models and drivers, and a slightly different synthetic patient
or prediction can change the advice for a patient near the margin.

## Outputs of a run

A run writes to `results/` (`SYNCARE_OUT_ROOT` moves it); the patient-level folders are not tracked by git.

| Folder | Holds |
|---|---|
| `input/splits/{cohort}/` | `split_{ii}_train.csv`, `split_{ii}_test.csv`, `meta.json` (not tracked) |
| `results/synthetic/{cohort}/{file}/{aug_6x,aug_11x}/` | synthetic patients (`SynCARE_coxR`, `SynCARE_F`, `SynCARE`, ablations, the 8 generators); `_models/` the fitted generators (not tracked) |
| `results/tabsurv/` | TabSurv's per-patient predictions of every run (`.npz`, not tracked) and `tabsurv_runs.csv` |
| `results/methods/recs/` | the 14 methods' advice per split (not tracked) |
| `results/evaluation/` | `fidelity.csv`, `cells.csv` (policy × cohort × split × subtype), `tests.csv`, `km.csv`, `design.csv`, `sizes.csv`, `evaluation.md` (the hypotheses' verdict), stage logs |
| `results/report/` | `syncare_table_*.csv`, `syncare_fig_*.pdf/.png/.csv`, `syncare_numbers.csv`, `syncare_summary.md`, `INDEX.md` |

Every step reuses saved work only when it was computed on the same split (an md5 fingerprint of the split files),
with the same settings, and, for TabSurv, from the same synthetic file and with its predictions saved, so a run can
be stopped and started again at any point and the published run log never stands in for a run. Changing a cohort's
covariates (`remove_col`) rebuilds its splits, and everything computed on them is redone.

## Reproducibility notes

- Seeds: splits 1042 + i; Stage 1 and TabSurv are seeded by the split seed; the random-advice reference by the
  cohort's seed (42).
- The published run used the container of `container/Dockerfile` (torch 2.8.0 + CUDA 12.6, tabpfn 10.2.0, synthcity
  0.2.12, SDV 2.2.0) on an HPC cluster (Intel Xeon CPUs, NVIDIA V100 GPUs). The image lists every package version in
  `/opt/syncare_env/syncare-freeze.txt` and `/opt/gen_env/syncare-freeze.txt` (`container/pin_versions.sh` copies them
  into the constraint files).
- The RMST difference of matched minus unmatched patients is not a causal effect: where treated patients have the
  worse prognosis, it rewards advising fewer treatments. The gain over random advice at the same share is the
  comparison that corrects for this, and both are reported.

## Licence

Code: MIT (`LICENSE`). The cohorts, TabPFN and its checkpoint keep their own terms.
