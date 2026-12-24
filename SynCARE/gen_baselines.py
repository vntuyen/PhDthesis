"""
=============================================================================
gen_baselines.py  —  SynCARE  |  the eight baseline generators
=============================================================================
The baseline generators, run through their official packages with package-default settings:

  GaussianCopula, CTGAN, TVAE        SDV (single-table synthesizers)
  CTAB-GAN+                          official code (Team-TUD/CTAB-GAN-Plus, not on PyPI): clone it and set
                                     CTABGANPLUS_DIR
  TabDDPM                            synthcity "ddpm"
  SurvivalGAN, SurvivalCTGAN, SurVAE synthcity "survival_gan", "survival_ctgan", "survae" (time and event as the
                                     survival target)

For every cohort x split x generator the generator is fitted on the real training split (covariates, treatment,
time, event) and samples 10 x n_train rows once: the 10x file is the pool of the targeted contexts (TabSurv +
each generator, SynCARE_stage2.py), and its first 5 x n_train rows are the 5x file scored for fidelity
(evaluate.py).  Every generator gets the same post-processing to the training domain: treatment and event
rounded to {0, 1}, time clipped to the training range, discrete columns (nominal columns, and integer columns with
<= 12 levels) rounded to the nearest training level, other columns clipped to the training range.

Runs in its own environment (SDV and synthcity need torch < 2.3; TabPFN does not): GEN_VENV, made by
setup_gen_env.sh (tested pins: requirements-generators.txt), or the container.

Writes  {OUT_GEN}/{cohort}/{generator}/aug_11x/split_{ii}.parquet   10 x n_train rows
        {OUT_GEN}/{cohort}/{generator}/aug_6x/split_{ii}.parquet    the first 5 x n_train of them
        {OUT_GEN}/generators_log.csv                                one row per fit

Usage   python gen_baselines.py --check                  # which generators load here
        python gen_baselines.py --jobs 24 --threads 2     # every cohort of scenario A, every generator
        python gen_baselines.py --dataset DUKE --generators CTGAN TVAE --n_splits 2 --quick
=============================================================================
"""

import argparse
import contextlib
import shutil
import tempfile
import json
import os
import sys
import time
import traceback
import warnings

os.environ.setdefault("DO_NOT_TRACK", "1")                # SDV / synthcity telemetry off
os.environ.setdefault("SDV_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TQDM_DISABLE", "1")                 # no progress bars in the job log
# KeOps (imported by synthcity) creates its cache folder at import, by default in ~/.cache:
# follow XDG_CACHE_HOME instead (the job scripts point it to /scratch)
os.environ.setdefault("KEOPS_CACHE_FOLDER", os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "keops"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from config import (n_cpus, AUG_SIZES, SYNCARE_AUG, POOL_AUG, NAME_TO_CFG, DATASET_NAMES, OUT_GEN, N_SPLITS, COHORTS_A,
                    BASELINE_GENERATORS, with_tau_label, tau_tag, split_file_hash, write_syn_parquet, syn_on_split,
                    syn_path, SPLITS_ROOT)

MAX_LEVELS = 12
LOG_PATH = os.path.join(OUT_GEN, "generators_log.csv")
GEN_TAG = "genbase2"                                     # 10x sampled once; bump to fit again

# generator -> (backend, plugin / class name)
SPECS = {
    "GaussianCopula": ("sdv", "GaussianCopulaSynthesizer"),
    "CTGAN":          ("sdv", "CTGANSynthesizer"),
    "TVAE":           ("sdv", "TVAESynthesizer"),
    "CTABGANPlus":    ("ctabgan", None),
    "TabDDPM":        ("synthcity", "ddpm"),
    "SurvivalGAN":    ("synthcity_surv", "survival_gan"),
    "SurvivalCTGAN":  ("synthcity_surv", "survival_ctgan"),
    "SurVAE":         ("synthcity_surv", "survae"),
}
# smoke tests only (--quick): a few epochs / iterations
QUICK = {"CTGAN": dict(epochs=3), "TVAE": dict(epochs=3), "CTABGANPlus": dict(epochs=2),
         "TabDDPM": dict(n_iter=20), "SurvivalGAN": dict(n_iter=20), "SurvivalCTGAN": dict(n_iter=20),
         "SurVAE": dict(n_iter=20)}


def out_path(ds, gen, split_idx, aug=POOL_AUG):
    return syn_path(ds, gen, aug, split_idx)


def load_split(cfg, i):
    """(train, feat_cols, split_seed) of a saved split (prepare_splits.py)."""
    d = os.path.join(SPLITS_ROOT, cfg["name"])
    meta = json.load(open(os.path.join(d, "meta.json")))
    tr = with_tau_label(pd.read_csv(os.path.join(d, f"split_{i:02d}_train.csv")), cfg)
    return tr, list(meta["feat_cols"]), int(meta["split_seeds"][i])


# --------------------------------------------------------------------------- #
#  column roles and post-processing                                            #
# --------------------------------------------------------------------------- #
def column_roles(tr, cfg, feat_cols):
    """Discrete columns: treatment, event, nominal columns and integer columns with at most
    MAX_LEVELS levels; the others are continuous."""
    trt, tcol, ecol = cfg["treatment_col"], cfg["time_col"], cfg["event_col"]
    cols = list(feat_cols) + [trt, tcol, ecol]
    nominal = set(cfg.get("nominal_cols", ()) or ())
    disc = []
    for c in cols:
        if c == tcol:
            continue
        v = pd.to_numeric(tr[c], errors="coerce").dropna().values
        if c in (trt, ecol) or c in nominal or (np.allclose(v, np.round(v)) and len(np.unique(v)) <= MAX_LEVELS):
            disc.append(c)
    return cols, disc


def finish(syn, tr, cfg, cols, disc):
    """Same post-processing for every generator: the training domain of every column."""
    trt, tcol, ecol = cfg["treatment_col"], cfg["time_col"], cfg["event_col"]
    out = pd.DataFrame(index=range(len(syn)))
    for c in cols:
        r = pd.to_numeric(tr[c], errors="coerce")
        v = pd.to_numeric(syn[c], errors="coerce").astype(float).values if c in syn else np.full(len(syn), np.nan)
        v = np.where(np.isfinite(v), v, float(r.median()))
        lo, hi = float(r.min()), float(r.max())
        if c in disc:
            levels = np.sort(r.dropna().unique().astype(float))
            idx = np.clip(np.searchsorted(levels, v), 1, len(levels) - 1) if len(levels) > 1 else np.zeros(len(v), int)
            if len(levels) > 1:
                left, right = levels[idx - 1], levels[idx]
                v = np.where(np.abs(v - left) <= np.abs(right - v), left, right)
            else:
                v = np.full(len(v), levels[0])
        else:
            v = np.clip(v, lo, hi)
        out[c] = v
    t_pos = pd.to_numeric(tr[tcol], errors="coerce")
    out[tcol] = np.clip(out[tcol].values, float(t_pos[t_pos > 0].min()), float(t_pos.max()))
    out[ecol] = (out[ecol].values > 0.5).astype(int)
    out[trt] = (out[trt].values > 0.5).astype(int)
    out["positive_outcome"] = (out[tcol] > cfg["rmst_tau"]).astype(int)
    for c in tr.columns:                                     # training dtypes where integer
        if c in out and pd.api.types.is_integer_dtype(tr[c]):
            vv = out[c].values.astype(float)
            if np.allclose(vv, np.round(vv)):
                out[c] = np.round(vv).astype(tr[c].dtype)
    out["_subtype"] = -1                                     # no intended subtypes
    return out[[c for c in tr.columns if c in out] + ["_subtype"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  the generators                                                              #
# --------------------------------------------------------------------------- #
def _sdv_metadata(df, disc):
    """Every column declared explicitly (no auto-detection): discrete columns categorical,
    the others numerical, no primary key."""
    cols = {c: {"sdtype": "categorical"} if c in disc else {"sdtype": "numerical"} for c in df.columns}
    try:                                                     # SDV >= 1.17 (incl. 2.x)
        from sdv.metadata import Metadata
        return Metadata.load_from_dict({"tables": {"t": {"columns": cols}}, "relationships": [],
                                        "METADATA_SPEC_VERSION": "V1"})
    except ImportError:                                      # older SDV 1.x
        from sdv.metadata import SingleTableMetadata
        return SingleTableMetadata.load_from_dict({"columns": cols,
                                                   "METADATA_SPEC_VERSION": "SINGLE_TABLE_V1"})


def run_sdv(name, df, disc, n, seed, quick):
    import sdv.single_table as st
    data = df.copy()
    for c in disc:
        data[c] = data[c].astype(int).astype(str)            # categorical sdtype: labels
    md = _sdv_metadata(data, disc)
    kw = dict(QUICK.get(name, {})) if quick else {}
    model = getattr(st, SPECS[name][1])(md, **kw)
    try:
        model.fit(data)                                      # SDV 1.x: a DataFrame
    except Exception as ex:                                  # noqa: BLE001
        if "dictionary" not in str(ex):
            raise
        model.fit({"t": data})                               # SDV 2.x: {table name: DataFrame}
    out = model.sample(num_rows=n)
    return out["t"] if isinstance(out, dict) else out


def run_synthcity(name, df, cfg, n, seed, quick, survival):
    from synthcity.plugins import Plugins
    from synthcity.plugins.core.dataloader import GenericDataLoader, SurvivalAnalysisDataLoader
    kw = dict(QUICK.get(name, {})) if quick else {}
    plugin = Plugins().get(SPECS[name][1], random_state=seed, **kw)
    if survival:
        loader = SurvivalAnalysisDataLoader(df, target_column=cfg["event_col"],
                                            time_to_event_column=cfg["time_col"])
    else:
        loader = GenericDataLoader(df, target_column=cfg["event_col"])
    plugin.fit(loader)
    return plugin.generate(count=n, random_state=seed).dataframe()


def run_ctabgan(df, cfg, disc, n, seed, quick):
    """CTAB-GAN+ with its own defaults (150 epochs, batch 500); the event is the target of
    the auxiliary classifier.  All training rows are used (no internal hold-out)."""
    root = os.environ.get("CTABGANPLUS_DIR", "").strip()
    if not root or not os.path.isdir(os.path.join(root, "model")):
        raise RuntimeError("CTAB-GAN+ code not found: git clone https://github.com/Team-TUD/CTAB-GAN-Plus "
                           "and export CTABGANPLUS_DIR=<that folder>")
    if root not in sys.path:
        sys.path.insert(0, root)
    from model.pipeline.data_preparation import DataPrep
    from model.synthesizer.ctabgan_synthesizer import CTABGANSynthesizer
    ints = [c for c in df.columns if c not in disc and np.allclose(df[c].values, np.round(df[c].values))]
    dp = DataPrep(df.copy(), list(disc), [], {}, [], [], ints, {None: None}, 0.0)
    syn = CTABGANSynthesizer(**({"epochs": QUICK["CTABGANPlus"]["epochs"]} if quick else {}))
    syn.fit(train_data=dp.df, categorical=dp.column_types["categorical"], mixed=dp.column_types["mixed"],
            general=dp.column_types["general"], non_categorical=dp.column_types["non_categorical"],
            type={"Classification": cfg["event_col"]})
    return dp.inverse_prep(syn.sample(n))


@contextlib.contextmanager
def private_cwd(tag):
    """Run a fit inside its own empty working directory, removed afterwards.

    synthcity's survival plugins (SurvivalGAN, SurvivalCTGAN) train a pycox uncensoring model
    whose torchtuples early-stopping callback saves its best weights to
    ./weight_checkpoint_<date to the second>_<20 chars from Python's random>.pt in the current
    working directory and reloads them at the end of training.  We seed `random` with the split
    seed, so parallel workers started in the same second build the same file name and overwrite
    each other's checkpoint: size-mismatch, truncated-zip and file-not-found errors, or -- when the
    shapes happen to match -- silently loading another task's weights.  A private directory per
    task removes the collision.  All project paths are resolved before entering it."""
    root = os.environ.get("TMPDIR") or tempfile.gettempdir()
    d = tempfile.mkdtemp(prefix=f"genfit_{tag}_{os.getpid()}_", dir=root)
    old = os.getcwd()
    os.chdir(d)
    try:
        yield d
    finally:
        os.chdir(old)
        shutil.rmtree(d, ignore_errors=True)


def fit_sample(name, tr, cfg, feat_cols, n, seed, quick):
    import random
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cols, disc = column_roles(tr, cfg, feat_cols)
    df = tr[cols].apply(pd.to_numeric, errors="coerce")
    df = df.fillna(df.median()).reset_index(drop=True)
    for c in disc:
        df[c] = np.round(df[c]).astype(int)
    backend = SPECS[name][0]
    with private_cwd(f"{cfg['name']}_{name}"):
        if backend == "sdv":
            raw = run_sdv(name, df, disc, n, seed, quick)
        elif backend == "ctabgan":
            raw = run_ctabgan(df, cfg, disc, n, seed, quick)
        else:
            raw = run_synthcity(name, df, cfg, n, seed, quick, survival=(backend == "synthcity_surv"))
    if len(raw) < n:                                          # a few plugins may return fewer rows
        raw = pd.concat([raw, raw.sample(n - len(raw), replace=True, random_state=seed)], ignore_index=True)
    return finish(raw.iloc[:n].reset_index(drop=True), tr, cfg, cols, disc)


# --------------------------------------------------------------------------- #
#  tasks                                                                       #
# --------------------------------------------------------------------------- #
def run_task(task):
    ds, i, name, quick, threads = task
    import torch
    torch.set_num_threads(max(1, int(threads)))
    cfg = NAME_TO_CFG[ds]
    t0 = time.time()
    row = dict(dataset=ds, split_idx=i, generator=name, quick=bool(quick), tag=GEN_TAG + tau_tag(cfg),
               split_hash=split_file_hash(ds, i),
               status="error", fit_s=np.nan, n_train=np.nan, n_syn=np.nan, error="",
               written_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        tr, feat_cols, sseed = load_split(cfg, i)
        n = len(tr) * AUG_SIZES[POOL_AUG]
        syn = fit_sample(name, tr, cfg, feat_cols, n, sseed, quick)
        write_syn_parquet(syn, out_path(ds, name, i, POOL_AUG), row["split_hash"])     # fingerprint of the split
        n5 = len(tr) * AUG_SIZES[SYNCARE_AUG]
        write_syn_parquet(syn.iloc[:n5].reset_index(drop=True), out_path(ds, name, i, SYNCARE_AUG), row["split_hash"])
        row.update(status="ok", n_train=len(tr), n_syn=len(syn), fit_s=round(time.time() - t0, 1),
                   treated_rate=float(syn[cfg["treatment_col"]].mean()),
                   event_rate=float(syn[cfg["event_col"]].mean()))
    except Exception as ex:                                               # noqa: BLE001
        row.update(error=f"{ex!r}"[:500], fit_s=round(time.time() - t0, 1),
                   trace=traceback.format_exc()[-1500:])
    return row


def read_log():
    return pd.read_csv(LOG_PATH) if os.path.exists(LOG_PATH) else pd.DataFrame()


def is_done(log_df, ds, i, name, quick, cfg):
    if log_df.empty or not all(syn_on_split(out_path(ds, name, i, aug), ds, i) for aug in (POOL_AUG, SYNCARE_AUG)):
        return False
    m = log_df[(log_df["dataset"] == ds) & (log_df["split_idx"] == i) & (log_df["generator"] == name)
               & (log_df["status"] == "ok")]
    if m.empty:
        return False
    r = m.iloc[-1]
    same_split = str(r.get("split_hash", "")) == split_file_hash(ds, i)   # fitted on this very split
    return (str(r.get("tag", "")) == GEN_TAG + tau_tag(cfg) and bool(r.get("quick", False)) == bool(quick)
            and same_split)


def check():
    """Can each generator be loaded in this environment?"""
    ok = {}
    for name, (backend, plug) in SPECS.items():
        try:
            if backend == "sdv":
                import sdv.single_table as st
                getattr(st, plug)
            elif backend == "ctabgan":
                root = os.environ.get("CTABGANPLUS_DIR", "").strip()
                if not root or not os.path.isdir(os.path.join(root, "model")):
                    raise RuntimeError("CTABGANPLUS_DIR not set or not the CTAB-GAN-Plus folder")
                sys.path.insert(0, root)
                from model.synthesizer.ctabgan_synthesizer import CTABGANSynthesizer  # noqa: F401
            else:
                from synthcity.plugins import Plugins
                Plugins().get(plug)
            ok[name] = "ok"
        except Exception as ex:                                           # noqa: BLE001
            ok[name] = f"NOT AVAILABLE: {ex!r}"[:300]
    for k, v in ok.items():
        print(f"  {k:<15} {v}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="The eight baseline generators")
    ap.add_argument("--dataset", nargs="*", default=list(COHORTS_A), choices=DATASET_NAMES)
    ap.add_argument("--generators", nargs="+", default=list(BASELINE_GENERATORS), choices=list(SPECS))
    ap.add_argument("--n_splits", type=int, default=N_SPLITS)
    ap.add_argument("--jobs", type=int, default=n_cpus())
    ap.add_argument("--threads", type=int, default=0, help="torch threads per fit (default: CPUs / jobs)")
    ap.add_argument("--quick", action="store_true", help="smoke test: a few epochs (NOT for results)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check", action="store_true", help="only report which generators load")
    a = ap.parse_args()

    print("Baseline generators (gen_baselines.py)", flush=True)
    avail = check()
    if a.check:                                   # exit code 1 if a requested generator does not load
        bad = [g for g in a.generators if avail.get(g) != "ok"]
        if bad:
            print(f"  NOT LOADING: {', '.join(bad)}", flush=True)
        return 1 if bad else 0
    names = [g for g in a.generators if avail.get(g) == "ok"]
    for g in a.generators:
        if g not in names:
            print(f"  [SKIP] {g}: {avail.get(g)}", flush=True)
    if not names:
        print("  No generator can run in this environment (README.md, Environments)", flush=True)
        return 1
    cfgs = [NAME_TO_CFG[d] for d in a.dataset]
    log_df = read_log()
    tasks, skipped = [], 0
    for cfg in cfgs:
        for i in range(a.n_splits):
            if not os.path.exists(os.path.join(SPLITS_ROOT, cfg["name"], f"split_{i:02d}_train.csv")):
                print(f"  {cfg['name']} split {i}: no saved split — run prepare_splits.py first", flush=True)
                continue
            for g in names:
                if not a.overwrite and is_done(log_df, cfg["name"], i, g, a.quick, cfg):
                    skipped += 1
                    continue
                tasks.append([cfg["name"], i, g, a.quick, 1])
    ncpu = n_cpus()
    jobs = max(1, min(a.jobs, len(tasks) or 1))
    threads = a.threads or max(1, ncpu // jobs)
    for t in tasks:
        t[4] = threads
    print(f"  Datasets   : {[c['name'] for c in cfgs]}   splits: {a.n_splits}"
          f"\n  Generators : {names}\n  Tasks      : {len(tasks)} to run, {skipped} already done"
          f"\n  Workers    : {jobs} x {threads} thread(s){'   [QUICK: smoke test only]' if a.quick else ''}",
          flush=True)
    rows, t_all = [], time.time()
    # slow generators first so the pool ends evenly
    order = {"SurvivalGAN": 0, "SurvivalCTGAN": 1, "CTABGANPlus": 2, "SurVAE": 3, "TabDDPM": 4,
             "CTGAN": 5, "TVAE": 6, "GaussianCopula": 7}
    tasks.sort(key=lambda t: (order.get(t[2], 9), t[0], t[1]))
    if jobs == 1:
        for t in tasks:
            rows.append(run_task(tuple(t)))
            _report(rows[-1])
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(run_task, tuple(t)) for t in tasks]
            for f in as_completed(futs):
                rows.append(f.result())
                _report(rows[-1])
    if rows:
        new = pd.DataFrame(rows)
        old = read_log()
        pd.concat([old, new], ignore_index=True, sort=False).to_csv(LOG_PATH, index=False)
    n_err = sum(r["status"] != "ok" for r in rows)
    print(f"\n  Done in {(time.time() - t_all) / 60:.1f} min: {len(rows) - n_err} fits saved, {n_err} errors, "
          f"{skipped} already present -> {LOG_PATH}", flush=True)
    if n_err:
        bad = pd.DataFrame([r for r in rows if r["status"] != "ok"])
        for (g, e), sub in bad.groupby(["generator", "error"]):
            print(f"  [ERROR] {g} ({len(sub)} fits): {e}", flush=True)
    return 0 if len(rows) - n_err > 0 or not rows else 1


def _report(r):
    msg = (f"n_syn {int(r['n_syn'])}  treated {r.get('treated_rate', np.nan):.2f}  "
           f"events {r.get('event_rate', np.nan):.2f}") if r["status"] == "ok" else f"[ERROR] {r['error'][:160]}"
    print(f"  {r['dataset']:<15} split {int(r['split_idx']):02d}  {r['generator']:<15} {msg}  [{r['fit_s']:.0f}s]",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
