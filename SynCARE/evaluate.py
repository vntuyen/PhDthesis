"""
=============================================================================
evaluate.py  —  SynCARE  |  scoring within the receptor subtypes (CPU, minutes; no TabPFN, nothing retrained)
=============================================================================
  --part fidelity   Stage 1: does each generator keep the receptor subtypes and the treatment within them?
                    SynCARE (observational sampler, SynCARE_F), its ablations A1 (target-trial sampler with Cox
                    outcomes, SynCARE_coxR), A2 (no subtype conditioning) and A3 (no post-processing), and the 8
                    baseline generators, each 5x file labelled by the receptor rule from its own ER, PR and HER2
                    columns, scored within HR+/HER2-, HER2+ and TNBC against the real training split
                    (syncare/receptor_fidelity.py).  Reference row: the real held-out patients, with the treated
                    ones subsampled to the training split's treated share in each subtype (the test split is
                    enriched for treated patients).  Scenario A cohorts.
                    -> {OUT_EVAL}/fidelity.csv   cohort x split x file x subtype ("All": the whole table)
  --part rec        Stage 2: every recommender scored within each receptor subtype of each test split, from the
                    saved TabSurv predictions (SynCARE_stage2.py) and the 14 methods' advice (methods.py):
                    policies   {source}|gt0 (benefit > 0) and {source}|gt2 (> 2% of tau) for every TabSurv run
                               (sources: config.TABSURV_RUNS), syncare and real also |gt1 and |gt5 (margin),
                               full|gt0/gt2 (scenario B: TabSurv on METABRIC's whole training split, the same test
                               split), method:{name}|own (the 14 methods), none|const and all|const
                    metrics    RMST difference of matched minus unmatched patients (Kaplan-Meier, % of tau) and its
                               gain over random advice to as many patients (config.NULL_DRAWS draws; syncare/scoring.py)
                    tests      the hypotheses fixed before the splits were drawn (config.HYPOTHESES): two-sided
                               Wilcoxon signed-rank over cohort x split units of the subtypes with a sparse arm, Holm
                               over H1 and H2, alpha 0.05, in scenario A (primary) and B (secondary); the proposed
                               SynCARE against every other recommender (descriptive, Holm within each family)
                    -> {OUT_EVAL}/cells.csv     policy x cohort x split x subtype
                       {OUT_EVAL}/tests.csv     every test;   {OUT_EVAL}/km.csv   Kaplan-Meier curves (figure)
                       {OUT_EVAL}/design.csv    patients, treated patients and events per subtype and split
                       {OUT_EVAL}/evaluation.md the verdict of the hypotheses and the data checks
Then: python report.py (the tables, figures and numbers).

Usage   python evaluate.py --part fidelity --jobs 8
        python evaluate.py --part rec
=============================================================================
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from config import (N_SPLITS, NAME_TO_CFG, COHORTS_A, COHORTS_B, DATASET_NAMES, SUBTYPE_SOURCES, RECEPTOR_DERIVED,
                    BASELINE_GENERATORS, REC_METHODS, OUT_EVAL, OUT_REC, SYNCARE_AUG, FID_DRAWS, FID_MIN_CELL,
                    NULL_DRAWS, TA_MIN_CELL, MARGIN_PCT, HYPOTHESES, PROPOSED, ALPHA, REAL_TRAIN, SPLITS_ROOT,
                    tabsurv_runs, scenario, split_file_hash, syn_on_split, syn_path, with_tau_label, log, save_log,
                    load_recs, read_run_log, test_fingerprint, at_current_tau, logged_tau, REC_IMPL, P_TABSURV)
from prepare_splits import load_one_split

VERSION = "v1"                 # tag of the fidelity rows: rows with another tag are recomputed
P_FID = os.path.join(OUT_EVAL, "fidelity.csv")
REF_FID = "Real_holdout"
# fidelity: Stage-1 file -> row of the table
FID_FILES = [("SynCARE_F", "SynCARE"), ("SynCARE_coxR", "A1"), ("SynCARE_noSub_F", "A2"),
             ("SynCARE_F_noPost", "A3")] + [(g, g) for g in BASELINE_GENERATORS]
RULES = ["gt0", "gt2"]
MARGIN_RULES = ["gt0", "gt1", "gt2", "gt5"]          # SynCARE and TabSurv on the real split: margin sensitivity
KM_POLICIES = (PROPOSED, "real|gt0")
assert PROPOSED == f"syncare|gt{MARGIN_PCT:g}"


def published_codes(ds, df):
    from syncare.clinical_subtypes import subtype_labels
    from syncare.receptor import code_of_label
    return code_of_label(subtype_labels(ds, df, "receptor", SUBTYPE_SOURCES[ds]))


def reference_subsets(tr, te, c_tr, c_te, cfg, draws, seed):
    """Index sets of the held-out split that form the fidelity reference: within each receptor subtype, every
    untreated test patient and as many treated ones as give the training split's treated share in that subtype,
    drawn `draws` times, so the reference is a sample of new patients of the training patients' population (the
    enrichment of the test split would otherwise count as a fidelity error of the real data)."""
    trt = cfg["treatment_col"]
    a_tr, a_te = tr[trt].values.astype(int), te[trt].values.astype(int)
    c_tr, c_te = np.asarray(c_tr, int), np.asarray(c_te, int)
    untreated = np.flatnonzero(a_te == 0)
    plan = []
    for s in np.unique(c_te):
        n1, n0 = int(((c_tr == s) & (a_tr == 1)).sum()), int(((c_tr == s) & (a_tr == 0)).sum())
        pool = np.flatnonzero((c_te == s) & (a_te == 1))
        u = int(((c_te == s) & (a_te == 0)).sum())
        k = len(pool) if n0 == 0 else min(len(pool), int(round(u * n1 / n0)))
        plan.append((pool, k))
    rng = np.random.default_rng(int(seed) + 7919)
    return [np.sort(np.concatenate([untreated] + [rng.choice(pool, size=k, replace=False) for pool, k in plan]))
            for _ in range(max(1, int(draws)))]


# =============================================================================
#  Stage 1: fidelity within the receptor subtypes
# =============================================================================
def fidelity_task(args):
    ds, i, done = args
    from syncare.receptor import fit_receptor_rule
    from syncare.receptor_fidelity import receptor_fidelity
    cfg = NAME_TO_CFG[ds]
    rows, msgs = [], []
    try:
        tr, te, feat_cols, sseed = load_one_split(cfg, i)
    except Exception as ex:                                               # noqa: BLE001
        return rows, [f"  {ds} split {i}: cannot load ({ex}) — skipped"]
    sh = split_file_hash(ds, i)
    rule = fit_receptor_rule(tr, ds, SUBTYPE_SOURCES[ds], RECEPTOR_DERIVED.get(ds, ()))
    c_tr = rule.train_codes
    c_te = published_codes(ds, te)
    ref_sets = reference_subsets(tr, te, c_tr, c_te, cfg, FID_DRAWS, int(sseed))
    n_ref = int(round(np.mean([len(x) for x in ref_sets])))
    base = dict(dataset=ds, split_idx=i, split_hash=sh, version=VERSION, tau=float(cfg["rmst_tau"]),
                n_train=len(tr), n_test=len(te), n_ref=n_ref)
    todo = [(REF_FID, "Real", None, 0.0)]
    for g, r in FID_FILES:
        p = syn_path(ds, g, SYNCARE_AUG, i)
        if not os.path.exists(p) or not syn_on_split(p, ds, i):
            msgs.append(f"  {ds:<10} split {i:02d} {g:<16} {'no synthetic file' if not os.path.exists(p) else 'file of another split'} — skipped")
            continue
        todo.append((g, r, p, os.path.getmtime(p)))
    for g, r, p, mt in todo:
        prev = done.get((ds, i, g))
        if prev is not None and abs(float(prev.get("source_mtime", -9)) - mt) < 1.0 and \
                str(prev.get("split_hash", "")) == sh:
            continue
        t0 = time.time()
        try:
            if p is None:
                syn, c_syn = te, c_te
                res = receptor_fidelity(tr, syn, cfg, feat_cols, c_tr, c_syn, min_cell=FID_MIN_CELL, subsets=ref_sets)
            else:
                syn = with_tau_label(pd.read_parquet(p), cfg)
                c_syn = rule.codes(syn)
                res = receptor_fidelity(tr, syn, cfg, feat_cols, c_tr, c_syn, n_eval=n_ref, draws=FID_DRAWS,
                                        min_cell=FID_MIN_CELL, seed=int(sseed))
            extra = {}
            if p is not None and "_subtype" in syn and (syn["_subtype"] >= 0).any():
                ok = syn["_subtype"].values >= 0
                extra["intended_agree"] = float(np.mean(syn["_subtype"].values[ok] == c_syn[ok]))
            for rr in res:
                rows.append(dict(base, generator=g, row=r, source_mtime=mt, **rr,
                                 **(extra if rr["subtype"] == "All" else {})))
            a = res[0]
            msgs.append(f"  {ds:<10} split {i:02d} {g:<16} subtype mix {a['prop_tv']:.3f}  within subtype: cov "
                        f"{a['cov_sub']:.4f} surv {a['surv_sub']:.4f} trt {a['trt_sub']:.3f} arm-surv "
                        f"{a['armsurv_sub']:.4f} effect {a['effect_sub']:.2f}  [{time.time() - t0:.0f}s]")
        except Exception as ex:                                           # noqa: BLE001
            import traceback
            msgs.append(f"  {ds:<10} split {i:02d} {g:<16} [ERROR] {ex!r}\n{traceback.format_exc()[-600:]}")
    return rows, msgs


def run_fidelity(dsets, n_splits, jobs):
    old = pd.read_csv(P_FID) if os.path.exists(P_FID) else pd.DataFrame()
    if len(old):
        old = old[old["version"].astype(str) == VERSION]
    a = old[old["subtype"] == "All"] if len(old) else old
    done = {(r["dataset"], int(r["split_idx"]), r["generator"]): r for r in a.to_dict("records")} if len(a) else {}
    tasks = [(ds, i, {k: v for k, v in done.items() if k[0] == ds and k[1] == i}) for ds in dsets
             for i in range(n_splits)]
    log(f"Fidelity within the receptor subtypes: {len(tasks)} (cohort, split) tasks, {jobs} worker(s)")
    rows = []
    if jobs <= 1:
        for t in tasks:
            r, msgs = fidelity_task(t)
            rows += r
            for m in msgs:
                log(m)
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
            for f in as_completed([ex.submit(fidelity_task, t) for t in tasks]):
                r, msgs = f.result()
                rows += r
                for m in msgs:
                    log(m)
    if rows:
        new = pd.DataFrame(rows)
        if len(old):
            redo = set(zip(new["dataset"], new["split_idx"].astype(int), new["generator"]))
            keep = [(d, int(s), g) not in redo for d, s, g in zip(old["dataset"], old["split_idx"], old["generator"])]
            new = pd.concat([old[np.asarray(keep, bool)], new], ignore_index=True, sort=False)
        # rows of a split that changed since are dropped
        new = new[[str(h) == split_file_hash(d, int(i)) for d, i, h in
                   zip(new["dataset"], new["split_idx"], new["split_hash"])]]
        os.makedirs(OUT_EVAL, exist_ok=True)
        new.sort_values(["dataset", "split_idx", "generator", "subtype"], kind="stable").to_csv(P_FID, index=False)
        log(f"Fidelity: {len(rows)} new row(s) -> {P_FID} ({len(new)} in total)")
    else:
        log(f"Fidelity: nothing new ({P_FID})")
    return 0


# =============================================================================
#  Stage 2: recommendation within the receptor subtypes
# =============================================================================
def sparse_subtypes(ds, tr, cfg):
    """Names of the receptor subtypes with a sparse arm in this training split: the arm with fewer real patients
    has fewer than TA_MIN_CELL of them (the targeted context's rule, syncare/controls.targeted_context)."""
    from syncare.receptor import fit_receptor_rule, LEVEL_NAMES
    rule = fit_receptor_rule(tr, ds, SUBTYPE_SOURCES[ds], RECEPTOR_DERIVED.get(ds, ()))
    lab = np.asarray(rule.train_codes)
    a = tr[cfg["treatment_col"]].values.astype(int)
    out = set()
    for k in np.unique(lab):
        m = lab == k
        n_t, n_c = int(a[m].sum()), int((1 - a[m]).sum())
        if n_t != n_c and min(n_t, n_c) < TA_MIN_CELL:
            out.add(LEVEL_NAMES[int(k)] if 0 <= int(k) < len(LEVEL_NAMES) else str(k))
    return out


def same_test_split(ds, base, i):
    """True if two cohorts' saved test splits of this index are the same file content (scenario B)."""
    import hashlib
    h = []
    for d in (ds, base):
        p = os.path.join(SPLITS_ROOT, d, f"split_{i:02d}_test.csv")
        if not os.path.exists(p):
            return False
        h.append(hashlib.md5(open(p, "rb").read()).hexdigest())
    return h[0] == h[1]


def method_advice(ds, i, m, te, cfg, cache):
    """Saved advice of one of the 14 methods on one test split, or (None, note) when missing or stale."""
    if m not in cache:
        cache[m] = load_recs(OUT_REC, ds, m)
    rdf = cache[m]
    r = None if rdf is None else rdf[rdf["split_idx"] == i].sort_values("row")
    if r is None or r.empty:
        return None, "no saved advice (run methods.py)"
    if "run_log" not in cache:
        cache["run_log"] = read_run_log(OUT_REC)
    rl = cache["run_log"]
    meta = rl[(rl["dataset"] == ds) & (rl["method"] == m) & (rl["split_idx"] == i)]
    if not len(meta):
        return None, "no run-log record"
    meta = meta.iloc[-1]
    if len(r) != len(te) or str(meta["test_hash"]) != test_fingerprint(te, cfg):
        return None, "stale: another test split"
    sh = meta.get("split_hash")
    sh = sh if isinstance(sh, str) else ""
    if sh != split_file_hash(ds, i):
        return None, "stale: other split files (covariates)" if sh else "stale: no split fingerprint in the run log"
    if not at_current_tau(logged_tau(meta["device"], ds), ds):
        return None, "stale: another tau"
    if m in REC_IMPL and str(meta.get("generator", "")) != REC_IMPL[m]:
        return None, "stale: another implementation of the method"
    return r["rec"].values.astype(int), ""


def tabsurv_scores(ds, i, g, st, n_test, runs):
    """Saved TabSurv predictions of one run (SynCARE_stage2.py), checked against its run row."""
    from SynCARE_stage2 import load_scores
    row = runs.get((ds, i, g, st))
    if row is not None and str(row.get("note", "")).startswith("undefined"):
        return np.zeros(n_test), "undefined context: treat none"
    s, _ = load_scores(ds, i, g, st, n_test)
    if s is None:
        return None, "no saved predictions (run SynCARE_stage2.py)"
    if row is None:
        return None, "no run row in tabsurv_runs.csv"
    return s, ""


def collect(dsets, n_splits, draws):
    from syncare.clinical_subtypes import subtype_labels
    from syncare.scoring import advise, score_split
    runs = {}
    if os.path.exists(P_TABSURV):
        t = pd.read_csv(P_TABSURV)
        for r in t.to_dict("records"):
            if str(r.get("split_hash", "")) == split_file_hash(r["dataset"], int(r["split_idx"])) and \
                    at_current_tau(r.get("tau"), r["dataset"]):
                runs[(r["dataset"], int(r["split_idx"]), r["generator"], r["setting"])] = r
    rows, kms, design, missing, sizes = [], [], [], {}, []
    for ds in dsets:
        cfg = NAME_TO_CFG[ds]
        tau = float(cfg["rmst_tau"])
        grid = np.linspace(0.0, tau, 101)
        cohort = cfg.get("subtype_cohort", ds)
        null_cache, mcache = {}, {}
        for i in range(n_splits):
            try:
                tr, te, feat_cols, sseed = load_one_split(cfg, i)
            except Exception:                                             # noqa: BLE001
                missing.setdefault("split", []).append(f"{ds}:{i}")
                continue
            sub_tr = subtype_labels(cohort, tr, "receptor", SUBTYPE_SOURCES[ds])
            sub_te = subtype_labels(cohort, te, "receptor", SUBTYPE_SOURCES[ds])
            sp = sparse_subtypes(ds, tr, cfg)
            pol = {"none|const": np.zeros(len(te), int), "all|const": np.ones(len(te), int)}
            for src, (g, st) in tabsurv_runs(ds).items():
                s, note = tabsurv_scores(ds, i, g, st, len(te), runs)
                if s is None:
                    missing.setdefault(src, []).append(f"{ds}:{i}")
                    continue
                for r in (MARGIN_RULES if src in ("syncare", "real") else RULES):
                    pol[f"{src}|{r}"] = advise(r, s, tau)
            if cfg.get("scarcity") and same_test_split(ds, cfg["scarcity"]["of"], i):
                s, note = tabsurv_scores(cfg["scarcity"]["of"], i, REAL_TRAIN, "real", len(te), runs)
                if s is not None:
                    for r in RULES:
                        pol[f"full|{r}"] = advise(r, s, tau)
            if scenario(ds) == "A":
                for m in REC_METHODS:
                    rec, note = method_advice(ds, i, m, te, cfg, mcache)
                    if rec is None:
                        missing.setdefault(f"method:{m}", []).append(f"{ds}:{i}")
                        continue
                    pol[f"method:{m}|own"] = rec
            r_, k_ = score_split(ds, i, te, cfg, sub_te, pol, sp, draws=draws, null_cache=null_cache,
                                 seed=cfg.get("seed", 0), km_policies=KM_POLICIES if scenario(ds) == "A" else (),
                                 grid=grid)
            rows += r_
            kms += k_
            sizes.append(dict(dataset=ds, split_idx=i, n_train=len(tr), n_test=len(te)))
            a_tr, a_te = tr[cfg["treatment_col"]].values.astype(int), te[cfg["treatment_col"]].values.astype(int)
            e_te = te[cfg["event_col"]].values.astype(int)
            for k in sorted({x for x in sub_te if x is not None} | {x for x in sub_tr if x is not None}):
                mtr = np.array([x == k for x in sub_tr])
                mte = np.array([x == k for x in sub_te])
                design.append(dict(dataset=ds, split_idx=i, subtype=k, n_train=int(mtr.sum()),
                                   n_train_treated=int(a_tr[mtr].sum()), n_test=int(mte.sum()),
                                   n_test_treated=int(a_te[mte].sum()), n_test_events=int(e_te[mte].sum()),
                                   n_test_treated_events=int((a_te * e_te)[mte].sum()), sparse=k in sp))
            log(f"  {ds:<14} split {i:02d}: {len(pol)} policies; subtypes with a sparse arm: {sorted(sp) or 'none'}")
    cells = pd.DataFrame(rows)
    if len(cells):
        cells["scenario"] = [scenario(d) for d in cells["dataset"]]
    km = pd.concat(kms, ignore_index=True) if kms else pd.DataFrame()
    return cells, km, pd.DataFrame(design), missing, pd.DataFrame(sizes)


def hypothesis_tests(cells, sizes, tag):
    from syncare.scoring import test_pair, holm
    out = []
    for h in HYPOTHESES:
        r = test_pair(cells, h["a"], h["b"], h["metric"], sizes, sparse_only=True, alpha=ALPHA)
        r.pop("nb")
        out.append(dict(family=f"hypotheses {tag}", scenario=tag, name=h["name"], **r))
    for r, q in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = q
        r["significant"] = bool(np.isfinite(q) and q < ALPHA and r["mean"] > 0)
    return out


def comparison_tests(cells, sizes):
    """The proposed SynCARE against every other recommender of scenario A (subtypes with a sparse arm; descriptive,
    Holm within each family and metric)."""
    from syncare.scoring import test_pair, holm
    pols = set(cells["policy"])
    fams = {"ablations": [p for p in ("modeR|gt2", "modeF|gt2", "syncare|gt0", "syncare|gt1", "syncare|gt5",
                                      "one|gt2", "every|gt2", "resample|gt2") if p in pols],
            "references": [p for p in ("real|gt0", "real|gt2", "none|const", "all|const") if p in pols],
            "generators": [f"gen:{g}|gt2" for g in BASELINE_GENERATORS if f"gen:{g}|gt2" in pols],
            "methods": [f"method:{m}|own" for m in REC_METHODS if f"method:{m}|own" in pols]}
    out = []
    for fam, others in fams.items():
        for metric in ("drmst", "excess"):
            block = []
            for o in others:
                if metric == "excess" and o.endswith("|const"):
                    continue                            # a constant rule is its own random reference: gain 0
                r = test_pair(cells, PROPOSED, o, metric, sizes, sparse_only=True, alpha=ALPHA)
                r.pop("nb")
                block.append(dict(family=fam, scenario="A", name=f"{PROPOSED} vs {o}", **r))
            for r, q in zip(block, holm([b["p"] for b in block])):
                r["p_holm"] = q
                r["significant"] = bool(np.isfinite(q) and q < ALPHA)
            out += block
    return out


def scarcity_tests(cells, sizes):
    """Scenario B, descriptive (unadjusted): SynCARE and TabSurv on the scarce split against TabSurv on the whole
    training split of METABRIC (the same test patients) and against Treat none."""
    from syncare.scoring import test_pair
    pols = set(cells["policy"])
    pairs = [(PROPOSED, "full|gt0", "drmst"), (PROPOSED, "full|gt0", "excess"), (PROPOSED, "full|gt2", "excess"),
             (PROPOSED, "none|const", "drmst"),
             ("real|gt0", "full|gt0", "drmst"), ("real|gt0", "full|gt0", "excess")]
    out = []
    for a, b, metric in pairs:
        if a in pols and b in pols:
            r = test_pair(cells, a, b, metric, sizes, sparse_only=True, alpha=ALPHA)
            r.pop("nb")
            out.append(dict(family="scarcity", scenario="B", name=f"{a} vs {b}", **r, p_holm=np.nan,
                            significant=bool(np.isfinite(r["p"]) and r["p"] < ALPHA)))
    return out


def verdict(rows):
    s = {r["name"]: r["significant"] for r in rows}
    if s.get("H1") and s.get("H2"):
        return "CONFIRMED: H1 and H2 both significant with positive differences"
    if s.get("H1"):
        return "MARGIN ONLY: H1 significant, H2 not"
    if s.get("H2"):
        return "CONTEXT ONLY: H2 significant, H1 not"
    return "NOT CONFIRMED: neither H1 nor H2 significant with a positive difference"


def run_rec(dsets, n_splits, draws):
    t0 = time.time()
    cells, km, design, missing, sizes = collect(dsets, n_splits, draws)
    if not len(cells):
        log("evaluate: nothing scored (no splits or no saved predictions)")
        return 1
    os.makedirs(OUT_EVAL, exist_ok=True)
    cells.to_csv(os.path.join(OUT_EVAL, "cells.csv"), index=False)
    km.to_csv(os.path.join(OUT_EVAL, "km.csv"), index=False)
    design.to_csv(os.path.join(OUT_EVAL, "design.csv"), index=False)
    sizes.to_csv(os.path.join(OUT_EVAL, "sizes.csv"), index=False)
    tests = []
    SA, SB = cells[cells["scenario"] == "A"], cells[cells["scenario"] == "B"]
    prim = hypothesis_tests(SA, sizes, "A") if len(SA) else []
    sec = hypothesis_tests(SB, sizes, "B") if len(SB) else []
    tests += prim + sec
    if len(SA):
        tests += comparison_tests(SA, sizes)
    if len(SB):
        tests += scarcity_tests(SB, sizes)
    pd.DataFrame(tests).to_csv(os.path.join(OUT_EVAL, "tests.csv"), index=False)
    # completeness of the primary analysis: every split of every scenario-A cohort with both policies of H1-H2
    need = {"split", "real", "syncare"}
    prim_missing = {k: v for k, v in missing.items() if k in need and any(x.split(":")[0] in COHORTS_A for x in v)}
    complete = not prim_missing and n_splits == N_SPLITS and draws == NULL_DRAWS
    ver = verdict(prim) if prim else "no test"
    if not complete:
        ver = "INCOMPLETE (" + ("; ".join(f"missing {k}: {', '.join(v[:5])}" for k, v in prim_missing.items())
                               or f"{n_splits} splits, {draws} draws") + "): " + ver
    with open(os.path.join(OUT_EVAL, "evaluation.md"), "w") as f:
        f.write("# SynCARE: evaluation within the receptor subtypes\n\n")
        f.write(f"Cohorts {', '.join(dsets)}; {n_splits} splits each; {draws} random advice vectors per cell.\n\n")
        f.write("Missing inputs: " + ("; ".join(f"{k} ({len(v)}: {', '.join(v[:6])}{' ...' if len(v) > 6 else ''})"
                                                  for k, v in missing.items()) or "none") + ".\n\n")
        f.write(f"## Hypotheses (scenario A primary, B secondary)\n\n**{ver}**\n\n")
        t = pd.DataFrame(prim + sec)
        if len(t):
            show = t[["scenario", "name", "metric", "a", "b", "units", "mean", "median", "units_pos", "units_neg",
                      "p", "p_holm", "significant", "cohorts_pos", "cohorts", "nadeau_bengio"]].copy()
            for c in ("mean", "median"):
                show[c] = show[c].round(2)
            for c in ("p", "p_holm"):
                show[c] = show[c].map(lambda v: f"{v:.4f}" if np.isfinite(v) else "")
            f.write(show.to_markdown(index=False) + "\n")
    log(f"evaluate: {len(cells)} rows -> {OUT_EVAL}/ ({time.time() - t0:.0f}s); hypotheses: {ver}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["fidelity", "rec", "all"], default="all")
    ap.add_argument("--dataset", nargs="*", default=None, choices=DATASET_NAMES)
    ap.add_argument("--n_splits", type=int, default=N_SPLITS)
    ap.add_argument("--draws", type=int, default=NULL_DRAWS)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    rc = 0
    if a.part in ("fidelity", "all"):
        rc |= run_fidelity([d for d in (a.dataset or COHORTS_A) if d in COHORTS_A], a.n_splits, a.jobs)
    if a.part in ("rec", "all"):
        rc |= run_rec(a.dataset or COHORTS_A + COHORTS_B, a.n_splits, a.draws)
    save_log(os.path.join(OUT_EVAL, f"evaluate_{a.part}.txt"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
