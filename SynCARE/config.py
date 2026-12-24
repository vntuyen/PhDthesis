"""
=============================================================================
config.py  —  SynCARE: every setting of the experiment
=============================================================================
SynCARE (Synthetic Context Augmentation for treatment REcommendation) adds synthetic patients to the
context of an in-context recommender where a treatment was received by few patients of a breast-cancer
subtype.

  Stage 1  one treatment-aware diffusion generator per training split, conditioned on the receptor subtype
           (HR+/HER2-, HER2+, TNBC); a target-trial sampler draws covariates within each subtype, assigns
           treatment 1:1 and draws survival under the assigned arm from a subtype-specific Cox outcome model
           (file SynCARE_coxR).
  Stage 2  TabSurv (TabPFN) predicts the benefit of treatment from a targeted context: the real training
           patients, plus synthetic patients only for an arm of a subtype with fewer than TA_MIN_CELL real
           patients, filled up to the size of the other arm; TA_BAGS disjoint contexts, predictions averaged.
           Treatment is advised when the predicted RMST gain exceeds MARGIN_PCT % of tau.

Cohorts: DUKE (chemotherapy, tau 4 y), METABRIC (chemotherapy, tau 10 y), TCGA-BRCA (radiotherapy, tau 4 y),
with N_SPLITS train/test splits each (seeds SPLIT_BASE_SEED onwards), stratified by subtype x treatment x event,
TREATED_TEST of the treated patients in the test split (scenario A, natural scarcity), and METABRIC with 5 or 10
treated patients per training subtype (scenario B, induced scarcity; the same test splits as METABRIC).

Every reported result follows from the settings here; run_experiment.sh runs the stages and report.py writes
the tables, figures and numbers.  Outputs go under OUT_ROOT (default results/; environment SYNCARE_OUT_ROOT).
=============================================================================
"""
import logging
import os
import time
import warnings

# ── quiet third-party libraries (telemetry and progress output) before they are imported ──────────────────
for _k, _v in {"DO_NOT_TRACK": "1", "POSTHOG_DISABLED": "1", "SDV_DISABLE_TELEMETRY": "1",
               "ANONYMIZED_TELEMETRY": "False", "SCARF_NO_ANALYTICS": "true", "TRANSFORMERS_VERBOSITY": "error",
               "TOKENIZERS_PARALLELISM": "false", "TABPFN_NO_TELEMETRY": "1"}.items():
    os.environ[_k] = _v
for _name in ("analytics", "posthog", "urllib3.connectionpool", "transformers", "filelock"):
    logging.getLogger(_name).setLevel(logging.CRITICAL)
os.environ.setdefault("TABPFN_BASE_PATH", os.path.expanduser("~/.tabpfn"))     # CACHE_ROOT moves it (run_experiment.sh)


def _fix_cupti():
    """CUPTI library folder of a cluster's CUDA module (CUDA_HOME, CUDA_PATH or SYNCARE_CUPTI_DIR), when torch
    cannot find it at import."""
    cuda_home = os.environ.get("CUDA_HOME", "") or os.environ.get("CUDA_PATH", "")
    for path in (os.path.join(cuda_home, "extras", "CUPTI", "lib64"), os.environ.get("SYNCARE_CUPTI_DIR", "")):
        if path and os.path.isdir(path):
            if path not in os.environ.get("LD_LIBRARY_PATH", ""):
                os.environ["LD_LIBRARY_PATH"] = f"{path}:{os.environ.get('LD_LIBRARY_PATH', '')}"
            return


try:
    import torch
except ImportError as _e:
    if any(k in str(_e) for k in ("libcudnn", "libcuda", "libcupti", "cuptiActivity", "CUDA")):
        _fix_cupti()
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
    else:
        torch = None          # enough for evaluate.py and report.py (saved results only)

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

# =============================================================================
#  SEEDS AND SPLITS
# =============================================================================
SEED = 42
np.random.seed(SEED)
if torch is not None:
    torch.manual_seed(SEED)
ALPHA = 0.05                          # two-sided significance level
SPLIT_BASE_SEED = SEED + 1000         # split i of every cohort: seed 1042 + i
N_SPLITS = 10
TREATED_TEST = 0.80                   # share of the treated patients of each stratum put in the test split

# =============================================================================
#  TabPFN (TabSurv and the S-learner).  Compute nodes cannot download models, so a checkpoint FILE is searched:
#  $TABPFN_CKPT (file or folder), $SYNCARE_TABPFN_DIRS (":"-separated), ./tabpfn, ~/.tabpfn, /tabpfn.  In a folder:
#  TABPFN_CKPT_NAME if present, else the regressor checkpoint with the highest name.  Check: python check_tabpfn.py
# =============================================================================
TABPFN_CKPT_NAME = "tabpfn-v3.5-20260909.safetensors"
TABPFN_CKPT_DIRS = [d for d in os.environ.get("SYNCARE_TABPFN_DIRS", "").split(os.pathsep) if d] + [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "tabpfn"),
    os.path.expanduser("~/.tabpfn"),
    "/tabpfn",
]


def _find_tabpfn_ckpt():
    def in_dir(d):
        if not os.path.isdir(d):
            return None
        exact = os.path.join(d, TABPFN_CKPT_NAME)
        if os.path.isfile(exact):
            return exact
        files = sorted(f for f in os.listdir(d)
                       if f.endswith((".ckpt", ".safetensors")) and "classifier" not in f.lower()
                       and os.path.getsize(os.path.join(d, f)) > 1_000_000)
        reg = [f for f in files if "regressor" in f.lower()] or files
        return os.path.join(d, reg[-1]) if reg else None
    env = os.environ.get("TABPFN_CKPT", "").strip()
    if env:
        if os.path.isfile(env):
            return env
        hit = in_dir(env)
        if hit:
            return hit
    for d in TABPFN_CKPT_DIRS:
        hit = in_dir(d)
        if hit:
            return hit
    return None


TABPFN_CKPT = _find_tabpfn_ckpt()
TABPFN_CKPT_CANDIDATES = [os.environ.get("TABPFN_CKPT", "")] + TABPFN_CKPT_DIRS
TABPFN_N_ESTIMATORS = None            # None: TabPFN's default
TABPFN_BATCH = 512


def tabpfn_kwargs(seed):
    """Keyword arguments of every TabPFNRegressor."""
    kw = dict(device=get_tabpfn_device(), ignore_pretraining_limits=True, random_state=seed)
    if TABPFN_CKPT:
        kw["model_path"] = TABPFN_CKPT
    if TABPFN_N_ESTIMATORS:
        kw["n_estimators"] = int(TABPFN_N_ESTIMATORS)
    return kw


def tabpfn_model_note():
    """One line for logs: which TabPFN model will be used."""
    if TABPFN_CKPT:
        return f"checkpoint {TABPFN_CKPT}"
    tried = ", ".join(c for c in TABPFN_CKPT_CANDIDATES if c)
    return (f"WARNING: no TabPFN checkpoint file found in {tried}; TabPFN will try to download its default model, "
            f"which fails on cluster compute nodes.  Set TABPFN_CKPT=/path/to/checkpoint (file or folder).")


# =============================================================================
#  COHORTS.  Columns in remove_col are dropped before the features are built: co-treatments that leak the
#  assignment, and outcomes measured after the time origin.  snf_exclude: covariates kept in the synthetic data
#  but not used for the subtype embedding (co-treatments and scanner columns); nominal_cols: integer-coded
#  categories without order.  `seed` seeds the random-advice reference
#  of the evaluation (evaluate.py).
# =============================================================================
_DESIGN = dict(strata=["subtype", "treatment", "event"], treated_test=TREATED_TEST)

METABRIC_CONFIG = dict(
    name="METABRIC", data_file=os.path.join("input", "METABRIC.csv"),
    time_col="time", event_col="event", treatment_col="chemotherapy",
    remove_col=("RadioTherapy", "HormoneTherapy", "Patient_Vital_Status"),   # co-treatments leak the assignment
    rmst_tau=10.0, test_size=0.80, seed=42,
    snf_exclude=("Cohort", "Type.of.Breast.Surgery", "Primary_Tumor_Laterality"),
    nominal_cols=("Type.of.Breast.Surgery", "Cancer.Type.Detailed", "Pam50.Claudin.low.subtype", "Cohort",
                  "ER.status.measured.by.IHC", "HER2_status_measured_by_SNP6", "Tumor_Other_Histologic_Subtype",
                  "Integrative_Cluster", "Primary_Tumor_Laterality", "Oncotree_Code", "3-Gene_classifier_subtype"),
    split_design=dict(_DESIGN))

TCGA_BRCA_CONFIG = dict(                  # radiotherapy; tau 4 y (mean follow-up about 3.45 y)
    name="TCGA_BRCA", data_file=os.path.join("input", "TCGA_BRCA.csv"),
    time_col="time", event_col="event", treatment_col="radiotherapy",
    remove_col=(), rmst_tau=4.0, test_size=0.60, seed=42,
    snf_exclude=("surgery_type", "neoadjuvant", "year_diagnosis", "sex_female", "ln_examined", "lumpectomy"),
    nominal_cols=("histology", "surgery_type"),
    split_design=dict(_DESIGN))

DUKE_CONFIG = dict(
    name="DUKE", data_file=os.path.join("input", "DUKE.csv"),
    time_col="time", event_col="event", treatment_col="chemotherapy",
    remove_col=("pCR",),      # pathologic complete response: an outcome of neoadjuvant therapy (leakage)
    rmst_tau=4.0, test_size=0.60, seed=42,
    snf_exclude=("FOVcm", "slice_thick", "Days.to.MRI", "Manufacturer", "Manufacturer_Model_Name",
                 "Scan_Options", "Field_Strength", "Patient_Position_During_MRI", "Contrast_Agent", "TR", "TE",
                 "Acquisition_Matrix", "Slice_Thickness", "Rows", "Columns", "Flip_Angle", "FOV.Computed"),
    nominal_cols=("Mol_Subtype", "hormon_status", "HR_HER2_STATUS", "Manufacturer_Model_Name", "Scan_Options",
                  "Contrast_Agent", "Acquisition_Matrix", "Rows", "Columns", "Flip_Angle"),
    split_design=dict(_DESIGN))

# receptor columns of each cohort (any spelling of spaces, dots and underscores; HR+ = ER+ or PR+;
# syncare/clinical_subtypes.py, syncare/receptor.py)
SUBTYPE_SOURCES = {
    "METABRIC":  dict(er="ER.Status", pr="PR Status", her2="HER2 Status", pam50="Pam50.Claudin.low.subtype"),
    "TCGA_BRCA": dict(er="er_positive", pr="pr_positive", her2="her2_positive"),
    "DUKE":      dict(mol="Mol_Subtype", er="ER", pr="PR", her2="HER2"),
}
# columns that are a function of the receptor pattern: set from the pattern in every synthetic row
RECEPTOR_DERIVED = {"DUKE": ("Mol_Subtype", "HR_HER2_STATUS", "hormon_status"), "METABRIC": (), "TCGA_BRCA": ()}
SUBTYPE_SCHEMES = ["receptor"]
SUBTYPE_ORDER = ["HR+/HER2-", "HER2+", "TNBC"]

for _c in (METABRIC_CONFIG, TCGA_BRCA_CONFIG, DUKE_CONFIG):
    _c["receptor"] = dict(spec=SUBTYPE_SOURCES[_c["name"]], derived=RECEPTOR_DERIVED[_c["name"]])

COHORTS_A = ["DUKE", "METABRIC", "TCGA_BRCA"]              # scenario A: natural scarcity
# scenario B: METABRIC's splits with the treated patients of each training subtype cut to k (same test splits)
SCARCITY = {"METABRIC_sc5": ("METABRIC", 5), "METABRIC_sc10": ("METABRIC", 10)}
COHORTS_B = list(SCARCITY)

ALL_CONFIGS = [DUKE_CONFIG, METABRIC_CONFIG, TCGA_BRCA_CONFIG]
for _n, (_base, _k) in SCARCITY.items():
    _c = dict(next(c for c in ALL_CONFIGS if c["name"] == _base))
    _c.update(name=_n, scarcity=dict(of=_base, k=int(_k)), subtype_cohort=_base)
    ALL_CONFIGS.append(_c)
    SUBTYPE_SOURCES[_n] = SUBTYPE_SOURCES[_base]
    RECEPTOR_DERIVED[_n] = RECEPTOR_DERIVED[_base]
NAME_TO_CFG = {c["name"]: c for c in ALL_CONFIGS}
DATASET_NAMES = [c["name"] for c in ALL_CONFIGS]
DATASET_LABEL = {"DUKE": "DUKE", "METABRIC": "METABRIC", "TCGA_BRCA": "TCGA-BRCA",
                 "METABRIC_sc5": "METABRIC, 5 treated", "METABRIC_sc10": "METABRIC, 10 treated"}

# =============================================================================
#  STAGE 1: synthetic patients (SynCARE_stage1.py)
# =============================================================================
AUG_SIZES = {"aug_6x": 5, "aug_11x": 10}     # file -> synthetic rows per real training row
SYNCARE_AUG = "aug_6x"                       # fidelity and the every-arm ablation
POOL_AUG = "aug_11x"                         # the pool the targeted contexts draw from (5 disjoint bags)

# Stage-1 files: file -> (fitted model, sampler).  One fit of the full generator per split gives every file but
# SynCARE_noSub_F; derived files take the base file's patients and arms and redraw time and event.
#   SynCARE_coxR      target trial, survival from the Cox outcome model            proposed (Stage 2)
#   SynCARE_F         observational sampler (treatment from the propensity model)  fidelity row; ablation
#   SynCARE           target trial, survival from the diffusion model             ablation; base of SynCARE_coxR
#   SynCARE_noSub_F   generator without subtype conditioning, observational        fidelity ablation
#   SynCARE_F_noPost  observational, no post-processing                            fidelity ablation
MODEL_OF = {"SynCARE": "SynCARE", "SynCARE_F": "SynCARE", "SynCARE_coxR": "SynCARE",
            "SynCARE_F_noPost": "SynCARE", "SynCARE_noSub_F": "SynCARE_noSub"}
MODE_OF = {"SynCARE": "trial", "SynCARE_F": "observational", "SynCARE_coxR": "trial",
           "SynCARE_F_noPost": "observational", "SynCARE_noSub_F": "observational"}
DERIVED_FROM = {"SynCARE_coxR": "SynCARE"}
# files written per cohort: scenario A needs the fidelity files (5x) and the pools (10x); scenario B the pools
STAGE1_PLAN = {
    "A": [("SynCARE", "aug_6x"), ("SynCARE_F", "aug_6x"), ("SynCARE_coxR", "aug_6x"), ("SynCARE_F_noPost", "aug_6x"),
          ("SynCARE_noSub_F", "aug_6x"),
          ("SynCARE", "aug_11x"), ("SynCARE_F", "aug_11x"), ("SynCARE_coxR", "aug_11x")],
    "B": [("SynCARE", "aug_11x"), ("SynCARE_F", "aug_11x"), ("SynCARE_coxR", "aug_11x")],
}


def scenario(ds):
    """"A" for the receptor cohorts as they are (natural scarcity), "B" for induced scarcity."""
    return "B" if ds in SCARCITY else "A"


# Token transformer (3 layers, width 64, 4 heads), DDPM with 200 cosine steps, 4,000 training steps; every row is
# trained under the joint or the outcome mask; conditioning on the receptor subtype and a 16-d SNF embedding.
SYNCARE_HP = dict(
    d_model=64, n_layers=3, n_heads=4, diffusion_steps=200,
    train_steps=4000, batch_size=64, lr=2e-3, weight_decay=1e-4, grad_clip=1.0,
    lambda_cox=0.2,            # weighted Breslow loss of the arm heads
    feature_dropout=0.30,      # joint rows only
    cond_dropout=0.15, guidance=1.0,
    p_joint=0.5,               # share of rows trained with the joint mask
    interp_max=0.5,            # within-subtype interpolation omega ~ U(0, 0.5)
    cond_dim=16, max_subtypes=6,
    k_subtypes=3, snf_k=20, snf_t=20, snf_views=3,
    cox_cutoff=0.10, cox_min_keep=20,                 # survival-informed screen before SNF
    weighting="overlap", ps_clip=(0.02, 0.98), ps_folds=5,
    subtype_check=True, subtype_check_tries=3,        # regenerate rows that leave their subtype
    sample_chunk=1024,
    subtype_source="receptor",
)
SYNCARE_QUICK_HP = dict(train_steps=300, diffusion_steps=50)   # --quick: smoke tests only

# Post-processing (syncare/postprocess.py), fitted on the real training rows of each subtype and applied when
# sampling (a saved fitted generator is reused):
#   quantile_map     covariates mapped to the real subtype marginals by rank
#   outcome_model    time and event from a subtype-specific ridge Cox model with treatment x covariate terms
#                    (penalty by cross-validated partial likelihood, Breslow baseline) and reverse-KM censoring;
#                    observational files always, trial files when outcome_trial (SynCARE_coxR)
#   treatment_model  observational files: treatment from a subtype-aware propensity model of the real rows
SYNCARE_POST = dict(
    quantile_map=True, qm_min_group=20,
    outcome_model=True, outcome_trial=False,
    cox_interactions=True, cox_l2_grid=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
    cox_folds=3, cox_min_events=15,
    treatment_model=True,
)
SYNCARE_POST_OVERRIDES = {
    "SynCARE_F_noPost": dict(quantile_map=False, outcome_model=False),
    "SynCARE_coxR":     dict(outcome_trial=True),
}

# =============================================================================
#  BASELINE GENERATORS (gen_baselines.py, own environment): fitted on the real training split, 10 x n_train rows
#  sampled once; the 5x file is their first 5 x n_train rows
# =============================================================================
BASELINE_GENERATORS = ["GaussianCopula", "CTGAN", "TVAE", "CTABGANPlus",
                       "TabDDPM", "SurvivalGAN", "SurvivalCTGAN", "SurVAE"]

# =============================================================================
#  STAGE 2: TabSurv on a context (SynCARE_stage2.py)
# =============================================================================
TABSURV_TRUNCATE_TAU = True     # Stage B target min(time, tau): predicts RMST(tau)
TABSURV_MAX_CTX = 10000         # context cap: all real rows + a random subset of synthetic rows
TA_MIN_CELL = 15                # an arm of a subtype with fewer real training patients is sparse
TA_BAGS = 5                     # targeted contexts per run (disjoint synthetic rows), predictions averaged
MARGIN_PCT = 2.0                # advise treatment when the predicted RMST gain exceeds 2% of tau
BALANCED_GENERATOR = "Balanced_real"   # the resampling control: no file, the sparse arm's real patients resampled
REAL_TRAIN = "Real_train"              # TabSurv on the real training split
# context settings: setting -> number of contexts (bags)
#   real     the real training split
#   tgtbag   targeted context, TA_BAGS bags, from the file's 10x pool          (SynCARE; each generator; ablations)
#   tgt      targeted context, one bag                                        (ablation: one context)
#   rspbag   targeted context filled with resampled real patients, TA_BAGS   (ablation: resampled real)
#   aug5     real + every row of the 5x file (every arm of every subtype)     (ablation: every arm)
SETTING_BAGS = {"real": 1, "tgtbag": TA_BAGS, "tgt": 1, "rspbag": TA_BAGS, "aug5": 1}
SETTING_FILE = {"tgtbag": POOL_AUG, "tgt": POOL_AUG, "aug5": SYNCARE_AUG}

# TabSurv runs: source -> (Stage-1 file, setting, scenarios).  Scenario B gets the four runs of the pre-registered
# comparison; the ablations and the baseline generators are run in scenario A.
TABSURV_RUNS = {
    "real":     (REAL_TRAIN, "real", "AB"),
    "syncare":  ("SynCARE_coxR", "tgtbag", "AB"),
    "modeF":    ("SynCARE_F", "tgtbag", "AB"),
    "modeR":    ("SynCARE", "tgtbag", "AB"),
    "one":      ("SynCARE_coxR", "tgt", "A"),
    "every":    ("SynCARE_coxR", "aug5", "A"),
    "resample": (BALANCED_GENERATOR, "rspbag", "A"),
}
TABSURV_RUNS.update({f"gen:{g}": (g, "tgtbag", "A") for g in BASELINE_GENERATORS})


def tabsurv_runs(ds):
    """{source: (file, setting)} of the TabSurv runs of one cohort."""
    return {k: (g, st) for k, (g, st, sc) in TABSURV_RUNS.items() if scenario(ds) in sc}


# =============================================================================
#  THE 14 RECOMMENDATION METHODS (methods.py), trained on the real training split, each with its own rule
# =============================================================================
REC_METHODS = ["LR_Joint", "CoxPH_Joint", "XGBoost_Joint", "S_Learner", "T_Learner_GB", "X_Learner",
               "DR_Learner", "R_Learner", "TARNet", "DragonNet", "CausalForest", "BITES", "CUTs", "EP_Learner"]
METHOD_GROUP = {"LR_Joint": "Classical", "CoxPH_Joint": "Classical", "XGBoost_Joint": "Classical",
                "S_Learner": "Meta-learner", "T_Learner_GB": "Meta-learner", "X_Learner": "Meta-learner",
                "DR_Learner": "Meta-learner", "R_Learner": "Meta-learner", "TARNet": "Neural causal",
                "DragonNet": "Neural causal", "CausalForest": "Neural causal", "BITES": "Survival",
                "CUTs": "Survival", "EP_Learner": "Survival"}
CUTS_IMPL = "CUT-IPCW-DR"
REC_IMPL = {"CUTs": CUTS_IMPL}          # run-log tag per method; results of another implementation are redone
_NN_H = 256; _NN_EP = 300; _NN_BS = 128; _NN_LR = 1e-3; _NN_DROP = 0.1
_MMD_LAM = 1.0

# =============================================================================
#  EVALUATION (evaluate.py)
# =============================================================================
MIN_N = 5                     # fewest matched (and unmatched) patients for an RMST difference
NULL_DRAWS = 1000             # random advice vectors per cell and share (gain over random advice)
FID_DRAWS = 5                 # fidelity: disjoint subsamples of n_ref synthetic rows, averaged
FID_MIN_CELL = 5              # fewest patients of a subtype (x arm) cell on either side for a fidelity metric
PROPOSED = "syncare|gt2"
# the hypotheses, fixed before the evaluation splits were drawn:
# two-sided Wilcoxon signed-rank over cohort x split units of the subtypes with a sparse arm, Holm over the two
HYPOTHESES = [
    dict(name="H1", metric="drmst", a="syncare|gt2", b="real|gt0",
         text="SynCARE against TabSurv on the real training split with its own rule (benefit > 0): RMST difference"),
    dict(name="H2", metric="excess", a="syncare|gt2", b="real|gt2",
         text="SynCARE against TabSurv on the real training split with the same 2% margin: gain over random advice"),
]

# =============================================================================
#  OUTPUTS (under OUT_ROOT; environment SYNCARE_OUT_ROOT, default results)
# =============================================================================
SPLITS_ROOT = os.path.join("input", "splits")
OUT_ROOT = os.environ.get("SYNCARE_OUT_ROOT", "").strip() or "results"
OUT_GEN = os.path.join(OUT_ROOT, "synthetic")      # {ds}/{file}/{aug}/split_NN.parquet, _models, _diagnostics
OUT_REC = os.path.join(OUT_ROOT, "methods")        # recs/{ds}/{method}.csv.gz, recs/run_log.csv
OUT_TABSURV = os.path.join(OUT_ROOT, "tabsurv")    # {ds}/split_NN__{file}__TabSurv[__{setting}].npz, tabsurv_runs.csv
OUT_EVAL = os.path.join(OUT_ROOT, "evaluation")    # per-split results of evaluate.py
OUT_REP = os.path.join(OUT_ROOT, "report")         # tables, figures and numbers (report.py)
P_TABSURV = os.path.join(OUT_TABSURV, "tabsurv_runs.csv")
LEARNER = "TabSurv"


# =============================================================================
#  TAU OF SAVED RESULTS: a result is reused only at the current tau (recorded in the run logs)
# =============================================================================
def tau_tag(cfg):
    """Run-log tag of the current tau, e.g. '+tau4'."""
    return f"+tau{float(cfg['rmst_tau']):g}"


def logged_tau(device, ds):
    """tau recorded in a run-log device field (NaN when none is)."""
    import re
    m = re.search(r"\+tau([0-9]+(?:\.[0-9]+)?)", str(device))
    return float(m.group(1)) if m else float("nan")


def at_current_tau(tau, ds):
    """True when a result computed with `tau` is valid at the cohort's current tau."""
    cfg = NAME_TO_CFG.get(ds)
    try:
        t = float(tau)
    except (TypeError, ValueError):
        return False
    return True if cfg is None else bool(np.isfinite(t) and np.isclose(t, float(cfg["rmst_tau"])))


def with_tau_label(df, cfg):
    """positive_outcome (= time > tau) at the current tau; saved tables keep the label they were written with."""
    if cfg["time_col"] in df.columns:
        df["positive_outcome"] = (df[cfg["time_col"]] > cfg["rmst_tau"]).astype(int)
    return df


# =============================================================================
#  DATA AND SPLITS
# =============================================================================
def load_and_split(cfg, seed):
    """Load and clean a cohort's CSV and split it (cfg["split_design"], or scenario B's scarcity split).
    Returns (full_df, train_df, test_df, feat_cols)."""
    if cfg.get("scarcity"):
        return scarcity_split(cfg, seed)
    df = pd.read_csv(cfg["data_file"])
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    rc = cfg.get("remove_col", ()) or ()
    df = df.drop(columns=[c for c in ((rc,) if isinstance(rc, str) else rc) if c in df.columns])
    ec, tc = cfg["event_col"], cfg["time_col"]
    df = df.dropna(subset=[c for c in (tc, ec, cfg["treatment_col"]) if c in df.columns])
    df = df[df[tc] > 0].reset_index(drop=True)
    df["positive_outcome"] = (df[tc] > cfg["rmst_tau"]).astype(int)
    feat_cols = [c for c in df.columns if c not in {tc, ec, cfg["treatment_col"], "positive_outcome"}]
    tr, te = design_split(df, cfg, seed)
    return df, tr.reset_index(drop=True), te.reset_index(drop=True), feat_cols


def scarcity_split(cfg, seed):
    """Scenario B: the base cohort's split for this seed, with the treated patients of each receptor subtype in the
    training split cut to cfg["scarcity"]["k"], drawn at random (seeded); the untreated training patients and the
    whole test split are kept.  Rows keep their order."""
    base = NAME_TO_CFG[cfg["scarcity"]["of"]]
    k = int(cfg["scarcity"]["k"])
    df, tr, te, feat_cols = load_and_split(base, seed=seed)
    sub = np.array([s.split("|")[0] for s in split_strata(tr, base)], dtype=object)
    a = tr[base["treatment_col"]].values.astype(int)
    rng = np.random.default_rng([int(seed), 4049, k])
    keep = a == 0
    for s in sorted(set(sub)):
        idx = np.flatnonzero((sub == s) & (a == 1))
        keep[rng.permutation(idx)[:min(k, len(idx))]] = True
    return df, tr[keep].reset_index(drop=True), te, feat_cols


def split_strata(df, cfg):
    """Stratum label of every row: receptor subtype ("unknown" where the receptors give none), treatment and
    event, e.g. "TNBC|1|0"."""
    from syncare.clinical_subtypes import subtype_labels
    parts = []
    for k in cfg["split_design"].get("strata", ["subtype", "treatment", "event"]):
        if k == "subtype":
            lab = subtype_labels(cfg["name"], df, "receptor", SUBTYPE_SOURCES.get(cfg["name"]))
            parts.append(np.array(["all"] * len(df), dtype=object) if lab is None else
                         np.array(["unknown" if x is None else str(x) for x in lab], dtype=object))
        elif k == "treatment":
            parts.append(df[cfg["treatment_col"]].astype(int).astype(str).values)
        elif k == "event":
            parts.append(df[cfg["event_col"]].astype(int).astype(str).values)
        else:
            raise ValueError(f"unknown split stratum {k!r}")
    return np.array(["|".join(t) for t in zip(*parts)], dtype=object)


def design_split(df, cfg, seed):
    """Within every stratum, the share treated_test of the treated patients and cfg["test_size"] of the untreated
    go to the test split, the fractional patient rounded at random (seeded).  Rows keep their order."""
    design = cfg["split_design"]
    strata = split_strata(df, cfg)
    a = df[cfg["treatment_col"]].astype(int).values
    rng = np.random.default_rng(int(seed))
    test = np.zeros(len(df), bool)
    for k in sorted(set(strata)):
        idx = np.flatnonzero(strata == k)
        share = float(design["treated_test"]) if a[idx[0]] == 1 else float(cfg["test_size"])
        x = share * len(idx)
        n_te = int(np.floor(x)) + int(rng.random() < x - np.floor(x))
        test[rng.permutation(idx)[:n_te]] = True
    return df[~test], df[test]


def load_splits(cfg, n_splits=None):
    """The saved splits of a cohort: [(train, test, feat_cols, split_seed), ...] (prepare_splits.py)."""
    from prepare_splits import load_splits as _ls
    return _ls(cfg, n_splits=n_splits)


_SPLIT_HASH = {}


def split_file_hash(ds, split_idx):
    """Fingerprint of a saved split: "h" + 12 hex digits of the md5 of its train and test files ("" when one is
    missing).  Synthetic files, fits, TabSurv runs and recommendations are reused only on the split they were
    computed on."""
    import hashlib
    paths = [os.path.join(SPLITS_ROOT, ds, f"split_{int(split_idx):02d}_{part}.csv") for part in ("train", "test")]
    try:
        key = tuple((p, os.path.getmtime(p), os.path.getsize(p)) for p in paths)
    except OSError:
        return ""
    if key not in _SPLIT_HASH:
        h = hashlib.md5()
        for p in paths:
            with open(p, "rb") as fh:
                h.update(fh.read())
        _SPLIT_HASH[key] = "h" + h.hexdigest()[:12]
    return _SPLIT_HASH[key]


SYN_SPLIT_KEY = b"syncare_split_hash"     # parquet metadata of every synthetic file


def write_syn_parquet(df, path, split_hash):
    """Synthetic rows with the fingerprint of the training split they were fitted on (parquet metadata)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    t = pa.Table.from_pandas(df, preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), SYN_SPLIT_KEY: str(split_hash).encode()})
    tmp = f"{path}.{os.getpid()}.tmp"
    pq.write_table(t, tmp)
    os.replace(tmp, path)


def syn_split_hash(path):
    """Fingerprint of the split a synthetic file was fitted on ("" when missing or unreadable)."""
    try:
        import pyarrow.parquet as pq
        return (pq.read_schema(path).metadata or {}).get(SYN_SPLIT_KEY, b"").decode()
    except Exception:                                                    # noqa: BLE001
        return ""


def syn_on_split(path, ds, split_idx):
    """The synthetic file exists and was fitted on the current saved split."""
    cur = split_file_hash(ds, split_idx)
    return bool(cur) and syn_split_hash(path) == cur


def syn_path(ds, generator, aug, split_idx):
    """Synthetic file of one (cohort, Stage-1 file or baseline generator, size, split)."""
    return os.path.join(OUT_GEN, ds, generator, aug, f"split_{int(split_idx):02d}.parquet")


# =============================================================================
#  DEVICES: an NVIDIA GPU when there is one; TabPFN also uses Apple-silicon GPUs (MPS)
# =============================================================================
def get_device():
    """'cuda' or 'cpu' for the torch models; SYNCARE_DEVICE = auto | cuda | cpu overrides."""
    want = os.environ.get("SYNCARE_DEVICE", "auto").strip().lower()
    has_gpu = torch is not None and torch.cuda.is_available()
    if want == "cpu":
        return "cpu"
    if want == "cuda" and not has_gpu:
        print("  [device] SYNCARE_DEVICE=cuda but no GPU is visible -> using CPU")
        return "cpu"
    return "cuda" if has_gpu else "cpu"


def _mps_available():
    try:
        return bool(torch is not None and torch.backends.mps.is_available())
    except Exception:                                   # noqa: BLE001
        return False


def get_tabpfn_device():
    """TabPFN's device: cuda, else mps on a Mac, else cpu; SYNCARE_TABPFN_DEVICE (or SYNCARE_DEVICE) overrides."""
    want = (os.environ.get("SYNCARE_TABPFN_DEVICE") or os.environ.get("SYNCARE_DEVICE") or "auto").strip().lower()
    if want == "cpu":
        return "cpu"
    dev = get_device()
    if dev == "cuda":
        return "cuda"
    if want in ("auto", "mps") and _mps_available():
        return "mps"
    return dev


# =============================================================================
#  RECOMMENDATION FILES of the 14 methods: {OUT_REC}/recs/{ds}/{method}.csv.gz (split_idx, row, rec, score) and
#  {OUT_REC}/recs/run_log.csv (one line per run, with a fingerprint of the test split)
# =============================================================================
RECS_DIR = "recs"
RUN_LOG_COLS = ["dataset", "method", "group", "split_idx", "split_seed", "n_train", "n_test", "n_syn", "generator",
                "aug_size", "test_hash", "device", "elapsed_s", "status", "error", "finished_at", "split_hash"]
# A method run is reused only on the split files it was computed on (split_hash, the fingerprint of the split's
# train and test files); a row without one is redone.


def test_fingerprint(test_df, cfg):
    """Short hash of a test split's outcome and treatment columns."""
    import hashlib
    h = hashlib.sha1()
    for c in (cfg["time_col"], cfg["event_col"], cfg["treatment_col"]):
        h.update(np.ascontiguousarray(test_df[c].values, dtype=float).tobytes())
    return "h" + h.hexdigest()[:12]


def recs_path(out_dir, ds, method):
    return os.path.join(out_dir, RECS_DIR, ds, f"{method}.csv.gz")


def load_recs(out_dir, ds, method):
    p = recs_path(out_dir, ds, method)
    return pd.read_csv(p) if os.path.exists(p) else None


def done_splits(out_dir, ds, method):
    df = load_recs(out_dir, ds, method)
    return set() if df is None else {int(s) for s in df["split_idx"].unique()}


def save_split_recs(out_dir, ds, method, split_idx, T_rec, score=None):
    """Add or replace one split's recommendations in the method's file (written atomically)."""
    T_rec = np.asarray(T_rec).astype(int).ravel()
    score = np.full(len(T_rec), np.nan) if score is None else np.asarray(score, dtype=float).ravel()
    new = pd.DataFrame(dict(split_idx=int(split_idx), row=np.arange(len(T_rec)), rec=T_rec, score=score))
    old = load_recs(out_dir, ds, method)
    df = new if old is None else pd.concat([old[old["split_idx"] != int(split_idx)], new], ignore_index=True)
    df = df.sort_values(["split_idx", "row"])
    p = recs_path(out_dir, ds, method)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{os.getpid()}.tmp"
    df.to_csv(tmp, index=False, compression="gzip")     # full precision: rounding would create ties
    os.replace(tmp, p)
    return p


def append_run_log(out_dir, **row):
    p = os.path.join(out_dir, RECS_DIR, "run_log.csv")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        with open(p) as fh:
            head = fh.readline().strip().split(",")
        if head != RUN_LOG_COLS:                     # a log with other columns: rewritten with these (missing: empty)
            old = pd.read_csv(p, dtype=str, keep_default_na=False)
            old.reindex(columns=RUN_LOG_COLS, fill_value="").to_csv(p, index=False)
    row.setdefault("finished_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    pd.DataFrame([{c: row.get(c, "") for c in RUN_LOG_COLS}]).to_csv(p, mode="a", header=not os.path.exists(p),
                                                                     index=False)


def read_run_log(out_dir):
    """Latest successful run per (dataset, method, split_idx)."""
    p = os.path.join(out_dir, RECS_DIR, "run_log.csv")
    if not os.path.exists(p):
        return pd.DataFrame(columns=RUN_LOG_COLS)
    text = ["dataset", "method", "group", "generator", "aug_size", "test_hash", "device", "status", "error",
            "finished_at", "split_hash"]
    df = pd.read_csv(p, dtype={c: str for c in text})
    df = df[df["status"] == "ok"]
    return df.drop_duplicates(["dataset", "method", "split_idx"], keep="last")


# =============================================================================
#  LOG
# =============================================================================
LOG = []


def log(m="", end="\n"):
    print(str(m), end=end, flush=True)
    LOG.append(str(m))


def n_cpus():
    """CPU cores a stage may use: SYNCARE_NCPUS (run_experiment.sh sets it), else the batch job's allocation
    (PBS_NCPUS, SLURM_CPUS_PER_TASK), else the cores this process may run on."""
    for k in ("SYNCARE_NCPUS", "PBS_NCPUS", "SLURM_CPUS_PER_TASK"):
        v = os.environ.get(k, "").strip()
        if v.isdigit() and int(v) > 0:
            return int(v)
    try:
        return len(os.sched_getaffinity(0)) or 1
    except AttributeError:                                  # macOS has no sched_getaffinity
        return os.cpu_count() or 1


def save_log(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    LOG.clear()
