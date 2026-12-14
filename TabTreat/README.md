# TabTreat: Treatment Recommendation from Residual Cancer Burden with a Tabular Foundation Model

Python implementation of **TabTreat** (PhD thesis, Chapter 6), a method for recommending a personalised neoadjuvant therapy plan for breast cancer patients.

---

## Overview

Choosing the right neoadjuvant therapy plan is difficult because patients respond to treatment in very different ways, and the available cohorts are small and high-dimensional.

**TabTreat** gives each therapy plan its own **context**, which contains only the patients who received that plan. The same pre-trained TabPFN regressor (TabPFN-3 regression checkpoint, fixed weights) is then evaluated with every context. This produces one predicted Residual Cancer Burden (RCB) score per plan for each patient, and TabTreat recommends the plan with the lowest prediction, since a lower RCB score means a better pathological response.

- **Context for plan a:** $\mathcal{D}_a=\{(\mathbf{x}_i,Y_i):A_i=a\}$
- **Prediction:** $\hat m_a(\mathbf{x}_q)=f_\theta(\mathbf{x}_q;\mathcal{D}_a)$. Only the context changes between plans, so $\theta$ is shared.
- **Recommendation:** $\hat\pi(\mathbf{x}_q)=\arg\min_a \hat m_a(\mathbf{x}_q)$

This is the in-context form of the T-learner, and no treatment indicator is changed at prediction time. A plan with fewer than five training patients has no context, and its prediction falls back to the mean outcome of the training data.

TabTreat is compared with ten baselines in six clinical and multi-omics settings built from two independent breast cancer cohorts, TransNEO and ARTemis/PBCP. The settings include repeated within-cohort cross-validation and external validation (TransNEO as the context cohort, ARTemis as the test cohort).

## Therapy plans

Every plan includes a taxane. Two binary choices (anthracycline and anti-HER2) define the four plans:

| Plan | Drug regimen |
|---|---|
| TP1 | Taxane, anthracycline and anti-HER2 |
| TP2 | Taxane and anthracycline |
| TP3 | Taxane and anti-HER2 |
| TP4 | Taxane only |

## Key results

Primary measure: **coverage-adjusted uplift (CAU)**. CAU is the difference in recovery rate (pCR, RCB = 0) between the Matched group (received plan = recommended plan) and the Unmatched group, scaled by the share of patients in the Matched group. Values are percentage points (pp), shown as mean ± SD over five repeated runs.

| Setting | TabTreat | Best baseline |
|---|---|---|
| TransNEO clinical | 4.45 ± 2.08 | **5.13 ± 2.53** (X-Learner) |
| ARTemis clinical | **7.58 ± 3.13** | 4.12 ± 4.87 (X-Learner) |
| TransNEO multi-omics | **14.73 ± 3.24** | 13.34 ± 2.29 (Causal Forest) |
| ARTemis multi-omics | **14.09 ± 1.68** | 12.14 ± 2.08 (Causal Forest) |
| TransNEO + ARTemis multi-omics (CV) | **12.06 ± 1.62** | 11.79 ± 1.02 (Causal Forest) |
| TransNEO → ARTemis multi-omics (external validation) | **11.00 ± 0.00** | 8.89 ± 0.00 (XGBoost) |

- **Ranking.** TabTreat ranks first in five of the six settings and second in the remaining one.
- **Average across the six settings.** TabTreat has the highest mean of all 11 methods on every measure (95% bootstrap CI across settings):
  - CAU: 10.65 pp [7.63, 13.34]
  - Recovery rate difference (RRD): 24.31 pp [17.44, 30.08]
  - Recovery ratio (RR): 2.87 [2.12, 3.62]
- **Multi-omics.** Adding multi-omics features raises TabTreat's CAU in both cohorts: from 4.45 to 14.73 pp on TransNEO and from 7.58 to 14.09 pp on ARTemis.
- **Significance.** TabTreat's CAU exceeds chance in all six settings (one-sided permutation test, p < 0.05). Five of the six stay significant after Benjamini–Hochberg correction; the exception is TransNEO clinical.

These comparisons are retrospective and associational. They do not estimate the causal effect of following a recommendation (see the thesis, Section "Statistical Significance and Robustness", for E-values and IPW-weighted CAU).

## Repository structure

```
TabTreat/
├── config.py                  # Paths, dataset registry, method registry, run seeds
├── tabtreat.py                # The proposed method (TabTreat)
├── baselines.py               # The ten baseline methods
├── ctr_causaltree.R           # R back-end for the CTR baseline
├── statistical_validation.py  # Bootstrap CIs, permutation tests, BH correction, IPW, E-values
├── evaluation.py              # Measures, tables and figures used in the thesis
├── run_experiments.py         # Main entry point: runs all methods, then evaluates
├── requirements.txt           # Environment installation
├── tabpfn/                    # Place the TabPFN checkpoint here (not tracked)
├── input/                     # Processed datasets
└── output/                    # Per-patient recommendations, tables and figures
```

| File | Description |
|---|---|
| `config.py` | Central configuration: environment, CUDA and TabPFN checkpoint setup; the six-dataset registry (`DATASET_REGISTRY`); the method registry (`METHOD_META`); and the repeated-run seeds (`REPEAT_SEEDS`). |
| `tabtreat.py` | The proposed method. Two entry points share the same mechanism: `recommend_tabtreat_cv` for cross-validation and `recommend_tabtreat_ood` for external validation. |
| `baselines.py` | The ten baselines (see [Methods compared](#methods-compared)). |
| `ctr_causaltree.R` | R back-end for CTR (honest causal trees via `causalTree`), adapted from [vntuyen/ctr](https://github.com/vntuyen/ctr) and called by `baselines.recommend_ctr`. |
| `statistical_validation.py` | Patient-level bootstrap CIs, permutation tests, Bonferroni/Benjamini–Hochberg correction, covariate balance (SMD), IPW-adjusted CAU, IPW/doubly robust policy value, and E-values. |
| `evaluation.py` | Computes CAU, RRD, RR and mean observed RCB for each dataset, and builds the clinical vs. multi-omics comparison, the cross-setting summaries, the TabTreat significance table, and all figures. |
| `run_experiments.py` | Runs TabTreat and all baselines on every dataset under its configured protocol (CV or external validation), then runs the evaluation. |

## Implementation details (as in the thesis)

- **Predictor:** TabPFN library (version 9.0.0) with the TabPFN-3 regression checkpoint and pre-training limits switched off (`ignore_pretraining_limits=True`).
- **Small plans:** a plan with fewer than five patients in the training data has no context, and its prediction is the mean outcome of the training data. In within-cohort cross-validation this applies to TP3.
- **Cross-validation:** five-fold, repeated with five seeds (42–46). Folds are stratified by therapy plan whenever every plan has at least five patients, and unstratified otherwise. Each repeated run uses one seed.
- **External validation:** the context comes from the full TransNEO cohort and evaluation is on ARTemis, with no further fitting on ARTemis. The 40 non-treatment features with the highest F-scores on TransNEO are kept, and predictions are averaged over the five seeds.

## Installation

### Requirements

- Python 3.10
- CUDA 12.1+ (a GPU is recommended; CPU also works)
- R ≥ 4.3 (only for the CTR baseline)

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/vntuyen/PhDthesis.git
cd PhDthesis/TabTreat

# 2. Create and activate a virtual environment
python3.10 -m venv tabtreat_env
source tabtreat_env/bin/activate          # Linux / macOS
# tabtreat_env\Scripts\activate           # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### TabPFN checkpoint

Download `tabpfn-v3-regressor-v3_default.ckpt` from [Prior-Labs/tabpfn_3](https://huggingface.co/Prior-Labs/tabpfn_3/tree/main) and place it in the `tabpfn/` folder:

```
TabTreat/tabpfn/tabpfn-v3-regressor-v3_default.ckpt
```

To keep the checkpoint somewhere else (for example, an HPC scratch drive), set:

```bash
export TABPFN_CKPT_PATH=/path/to/tabpfn-v3-regressor-v3_default.ckpt
```

### CTR baseline

CTR runs in R and is called from Python through `Rscript`. Install the R packages:

```r
install.packages(c("rpart", "rpart.plot", "remotes"))
remotes::install_github("susanathey/causalTree")
```

If `Rscript` is not on your `PATH`, set `export RSCRIPT_BIN=/path/to/Rscript`. Without R, all other methods still run, and CTR is reported as failed and skipped.

## Data

All six datasets come from two neoadjuvant breast cancer cohorts, obtained from the [NAT-ML repository](https://github.com/micrisor/NAT-ML/tree/main/inputs):

- **TransNEO**: Sammut et al., *Nature*, 2022.
- **ARTemis/PBCP**: Earl et al., *Lancet Oncology*, 2015.

All datasets share a continuous outcome (`RCB.score`) and the four therapy plans (`TP1`–`TP4`). Recovery is defined as RCB = 0 (pCR, column `resp.pCR`).

| Dataset key | Cohort(s) | Features | Protocol | N | TP1 | TP2 | TP3 | TP4 |
|---|---|---|---|---|---|---|---|---|
| `clin_TransNEO` | TransNEO | Clinical (8) | CV | 147 | 51 | 84 | 5 | 7 |
| `clin_ARTemis` | ARTemis/PBCP | Clinical (8) | CV | 72 | 17 | 45 | 3 | 7 |
| `multi_TransNEO` | TransNEO | Multi-omics (74) | CV | 147 | 51 | 84 | 5 | 7 |
| `multi_ARTemis` | ARTemis/PBCP | Multi-omics (74) | CV | 72 | 17 | 45 | 3 | 7 |
| `multi_Trans_ART` | TransNEO + ARTemis | Multi-omics (74) | CV | 219 | 68 | 129 | 8 | 14 |
| `OOD_multi_Trans_ART` | TransNEO → ARTemis | Multi-omics (74) | External validation | 147 context / 72 test | | | | |

The processed files are in `input/`:

```
input/
├── clin_TransNEO/clin_TransNEO.csv
├── clin_ARTemis/clin_ARTemis.csv
├── multi_TransNEO/multi_TransNEO.csv
├── multi_ARTemis/multi_ARTemis.csv
├── multi_Trans_ART/multi_Trans_ART.csv
└── OOD_multi_Trans_ART/
    ├── OOD_multi_Trans_ART_train.csv
    └── OOD_multi_Trans_ART_test.csv
```

## Usage

```bash
# Run everything (TabTreat + 10 baselines on all 6 datasets), then evaluate
python run_experiments.py

# Evaluation only, reusing an existing output/ folder
python run_experiments.py --no-run

# Run only, skipping evaluation
python run_experiments.py --no-eval

# A subset of datasets or methods
python run_experiments.py --datasets multi_ARTemis OOD_multi_Trans_ART
python run_experiments.py --methods TabTreat CB XGB

# Number of repeated runs and CV folds
python run_experiments.py --n-repeats 5 --k 5
```

The thesis reports five repeated runs of five-fold cross-validation.

## Outputs

The `output/` folder is created automatically.

**Per dataset** (`output/<dataset>/`):

- `<dataset>_<method>_REC.csv` / `_REC_all_runs.csv`: per-patient predicted RCB under each plan, the recommended plan (`REC_TP`) and the plan received (`CURRENT_TP`).
- `<dataset>_Recovery_Metrics_summary.csv`: CAU, RRD and RR (mean ± SD across runs, with 95% bootstrap CI).
- `<dataset>_RCB_Score_Comparison.csv`: mean observed RCB of the Matched and Unmatched groups.
- `<dataset>_Statistical_Validation.csv`: bootstrap CIs, permutation p-values, IPW-adjusted CAU, E-values, and IPW/DR policy value.
- Recovery ratio and RCB comparison plots.

**Across datasets** (`output/`):

| File | Contents | Thesis (Chapter 6) |
|---|---|---|
| `output_AllDatasets_Metrics.csv` | CAU/RRD/RR for every (dataset, method): mean, across-run SD, 95% CI | — |
| `output_AllMethods_CrossDataset_Mean_CI95.csv` | Mean and 95% CI across the six settings, per method | Table `tab:treat_cross` |
| `output_AllDatasets_CAU_pp_Formatted.csv` | CAU as "mean ± SD" strings, datasets × methods | Table `tab:treat_cau` |
| `output_Clinical_vs_Multiomics_within_cohort.png` / `.csv` | Clinical vs. multi-omics, TabTreat and all-method mean, per cohort | Figure `fig:treat_multiomics` |
| `output_StatisticalValidation_AllDatasets.csv` | All validation statistics, with Bonferroni and BH-adjusted p-values | — |
| `output_TabTreat_Significance_Table.csv` / `.tex` | Per-setting CAU CI, permutation p, BH p, E-value and IPW CAU for TabTreat | Table `tab:treat_stats` |

## Methods compared

| Method | Key | Family |
|---|---|---|
| **TabTreat (ours)** | `TabTreat` | Tabular foundation model (in-context T-learner) |
| CatBoost | `CB` | Association-based |
| XGBoost | `XGB` | Association-based |
| S-Learner | `S_L` | Meta-learner |
| X-Learner | `X_L` | Meta-learner |
| DR-Learner | `DR_L` | Meta-learner |
| R-Learner | `R_L` | Meta-learner |
| Causal Forest | `CF` | Causality-based |
| CTR | `CTR` | Causality-based |
| CUTS | `CUTS` | Recent treatment recommendation |
| BITES | `BITES` | Recent treatment recommendation |

## Note

TabTreat was previously released as FDR at [vntuyen/fdr](https://github.com/vntuyen/fdr). Only the name has changed; the method, data and settings are the same. ("FDR" that still appears in `statistical_validation.py` refers to the Benjamini–Hochberg false discovery rate, not the method.)
