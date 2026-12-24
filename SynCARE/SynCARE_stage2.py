"""
=============================================================================
SynCARE_stage2.py  —  SynCARE  |  Stage 2: TabSurv on each context (TabPFN; GPU advised)
=============================================================================
For every cohort and split, TabSurv (syncare/tabsurv.py) is fitted in context on each training set of
config.TABSURV_RUNS and predicts, for every test patient, the benefit of treatment mu(x, 1) - mu(x, 0) (RMST up to
tau, years).  The per-patient predictions are saved; evaluate.py turns them into advice (benefit > 0, or > 2% of tau)
and scores it within each receptor subtype.

  setting  context
  real     the real training split                                              TabSurv
  tgtbag   targeted: the real split, plus synthetic patients of each sparse arm   SynCARE (SynCARE_coxR); ablations
           (fewer than TA_MIN_CELL real patients) up to the other arm's size,    (SynCARE_F, SynCARE); TabSurv + each
           TA_BAGS contexts from disjoint rows of the file's 10x pool,           baseline generator
           predictions averaged; no sparse arm: the real split's predictions
  tgt      the same with one context                                             ablation: one context
  rspbag   the sparse arms filled with resampled real patients, TA_BAGS bags     ablation: resampled real patients
  aug5     the real split + every row of the 5x file (every arm of every         ablation: every arm
           subtype, 1:1 within subtype)

Synthetic rows are assigned to the subtype x arm cells by the receptor rule of the training split applied to
their own ER, PR and HER2 columns, so SynCARE's files and the baseline generators' files are treated alike.

A run is reused when its predictions are saved and it was computed on the same split, from the same synthetic file
(modification time), with the same TabPFN (never a smoke-test run for a real one).  A row of tabsurv_runs.csv
without its saved predictions (for example the published run log in a fresh copy of the repository) is redone.

Writes  {OUT_TABSURV}/{cohort}/split_{ii}__{file}__TabSurv[__{setting}].npz   score, rec, score_bags, n_test
        {OUT_TABSURV}/tabsurv_runs.csv          one row per run: sizes, rows added per subtype, share advised

Usage   python SynCARE_stage2.py [--dataset DUKE ...] [--sources syncare real ...] [--overwrite]
=============================================================================
"""
import argparse
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

from config import (N_SPLITS, NAME_TO_CFG, DATASET_NAMES, ALL_CONFIGS, OUT_TABSURV, P_TABSURV, LEARNER, REAL_TRAIN,
                    BALANCED_GENERATOR, SETTING_BAGS, SETTING_FILE, TA_MIN_CELL, TABSURV_TRUNCATE_TAU, TABSURV_MAX_CTX,
                    SUBTYPE_SOURCES, RECEPTOR_DERIVED, tabsurv_runs, at_current_tau, split_file_hash, syn_on_split,
                    syn_path, with_tau_label, log, save_log, tabpfn_model_note, get_tabpfn_device)
from prepare_splits import load_one_split

RUN_VERSION = "bench1"                # rows of another version are recomputed
KEY = ["dataset", "split_idx", "generator", "learner", "setting"]


def score_path(ds, i, g, setting):
    """Saved per-patient predictions of one TabSurv run."""
    tag = "" if setting == "real" else f"__{setting}"
    return os.path.join(OUT_TABSURV, ds, f"split_{int(i):02d}__{g}__{LEARNER}{tag}.npz")


def save_scores(ds, i, g, setting, score, rec, n_test, mt, bags=None):
    path = score_path(ds, i, g, setting)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    extra = {} if bags is None else {"score_bags": np.asarray(bags, float)}
    np.savez_compressed(tmp, score=np.asarray(score, float), rec=np.asarray(rec, int), n_test=int(n_test),
                        source_mtime=float(mt), **extra)
    os.replace(tmp, path)


def load_scores(ds, i, g, setting, n_test):
    """(score, bags or None) of a saved run, or (None, None) when missing or saved for another test split."""
    p = score_path(ds, i, g, setting)
    if not os.path.exists(p):
        return None, None
    z = np.load(p)
    s = np.asarray(z["score"], float)
    if len(s) != n_test or int(z["n_test"]) != n_test:
        return None, None
    return s, (np.asarray(z["score_bags"], float) if "score_bags" in z.files else None)


def is_fresh(row, mt, sh, fake, saved):
    """True if a logged run can be reused: same synthetic file (modification time), same split files, the same
    kind of TabPFN (real or stand-in), and its predictions saved for this test split (`saved`)."""
    return (row is not None and saved and abs(float(row["source_mtime"]) - mt) < 1.0
            and str(row.get("fake_tabpfn", False)).lower() in (("true", "1") if fake else ("false", "0"))
            and str(row.get("split_hash", "")) == sh)


def read_runs():
    """Saved run rows at the current tau, run version and splits."""
    if not os.path.exists(P_TABSURV):
        return pd.DataFrame()
    old = pd.read_csv(P_TABSURV)
    if not len(old):
        return old
    ok = [at_current_tau(t, d) and str(v) == RUN_VERSION and d in NAME_TO_CFG
          and str(h) == split_file_hash(d, int(i))
          for t, d, v, h, i in zip(old["tau"], old["dataset"], old["bench_version"], old["split_hash"],
                                   old["split_idx"])]
    if len(ok) - sum(ok):
        log(f"  {os.path.basename(P_TABSURV)}: {len(ok) - sum(ok)} row(s) of another tau, version or split dropped")
    return old[np.asarray(ok, bool)].reset_index(drop=True)


def write_runs(old, new):
    if not new:
        return old
    new = pd.DataFrame(new)
    if len(old):
        redo = set(map(tuple, new[KEY].astype(str).values))
        keep = [tuple(v) not in redo for v in old[KEY].astype(str).values]
        new = pd.concat([old[keep], new], ignore_index=True, sort=False)
    os.makedirs(os.path.dirname(P_TABSURV), exist_ok=True)
    tmp = f"{P_TABSURV}.{os.getpid()}.tmp"
    new.to_csv(tmp, index=False)
    os.replace(tmp, P_TABSURV)
    return new


def receptor_codes(ds, tr, syn, cache):
    """Receptor subtype codes of the training rows and, if given, of synthetic rows (the cohort's receptor rule,
    fitted on the training split, applied to each row's own ER, PR and HER2 columns)."""
    from syncare.receptor import fit_receptor_rule
    rule = cache.get("receptor_rule")
    if rule is None:
        rule = cache["receptor_rule"] = fit_receptor_rule(tr, ds, SUBTYPE_SOURCES[ds], RECEPTOR_DERIVED.get(ds, ()))
    return rule.train_codes, (rule.codes(syn) if syn is not None else None)


def receptor_name(code):
    from syncare.receptor import LEVEL_NAMES
    try:
        k = int(str(code))
    except ValueError:
        return str(code)
    return LEVEL_NAMES[k] if 0 <= k < len(LEVEL_NAMES) else str(code)


def build_contexts(ds, setting, tr, syn, sseed, cfg, cache):
    """(contexts, extra columns of the run row, copy_real): the training sets of one run."""
    if setting == "real":
        return [tr.assign(_synthetic=0)], {}, False
    if setting == "aug5":
        return [pd.concat([tr.assign(_synthetic=0), syn.assign(_synthetic=1)], ignore_index=True)], {}, False
    from syncare.controls import targeted_context
    gen_rows = None if setting == "rspbag" else syn
    lab_tr, lab_syn = receptor_codes(ds, tr, gen_rows, cache)
    ctxs, info = [], None
    for j in range(int(SETTING_BAGS[setting])):
        c_j, info_j = targeted_context(tr, gen_rows, cfg["treatment_col"], lab_tr, lab_syn, TA_MIN_CELL, slot=j,
                                       seed=[int(sseed), 2029])
        c_j["_synthetic"] = (np.arange(len(c_j)) >= len(tr)).astype(int)
        ctxs.append(c_j)
        info = info or info_j
    copy_real = info["n_extra"] == 0             # nothing to fill: the context is the real split
    if copy_real:
        ctxs = ctxs[:1]
    more = dict(n_bag=len(ctxs), tgt_extra=int(info["n_extra"]), tgt_generated=int(info["n_generated"]),
                tgt_resampled=int(info["n_resampled"]), tgt_reused=int(info["n_reused"]),
                tgt_unfilled=";".join(receptor_name(u) for u in info["unfilled"]),
                tgt_added=";".join(f"{receptor_name(s)}:{r['added']}" for s, r in info["subtypes"].items()))
    return ctxs, more, copy_real


def run(cfgs, n_splits, sources=None, overwrite=False):
    import torch
    from syncare.tabsurv import tabsurv_recommend, fake_tabpfn
    old = read_runs()
    done = {} if overwrite or not len(old) else {tuple(r[k] for k in KEY): r for r in old.to_dict("records")}
    fake = fake_tabpfn()
    log(f"Stage 2 (TabSurv): TabPFN {'FAKE (gradient boosting, smoke test only)' if fake else tabpfn_model_note()} "
        f"on {get_tabpfn_device()}")

    rows, n_err = [], 0
    try:
        for cfg in cfgs:
            ds = cfg["name"]
            runs = {k: v for k, v in tabsurv_runs(ds).items() if sources is None or k in sources}
            # TabSurv on the real split first: a targeted context with nothing to fill copies its predictions
            order = sorted(runs.items(), key=lambda kv: kv[1][0] != REAL_TRAIN)
            for i in range(n_splits):
                try:
                    tr, te, feat_cols, sseed = load_one_split(cfg, i)
                except Exception as ex:                                   # noqa: BLE001
                    log(f"  {ds} split {i}: cannot load ({ex}) — skipped")
                    continue
                sh = split_file_hash(ds, i)
                cache = {}
                for src, (g, st) in order:
                    if g in (REAL_TRAIN, BALANCED_GENERATOR):
                        p, mt = None, 0.0
                    else:
                        p = syn_path(ds, g, SETTING_FILE[st], i)
                        if not os.path.exists(p) or not syn_on_split(p, ds, i):
                            why = "no synthetic file" if not os.path.exists(p) else "synthetic file of another split"
                            log(f"  {ds:<14} split {i:02d} {g:<16} {st:<6} {why} {os.path.relpath(p)} — skipped")
                            continue
                        mt = os.path.getmtime(p)
                    key = (ds, i, g, LEARNER, st)
                    row = done.get(key)
                    if row is not None and is_fresh(row, mt, sh, fake,
                                                    load_scores(ds, i, g, st, len(te))[0] is not None
                                                    or str(row.get("note", "")).startswith("undefined")):
                        continue
                    syn = None
                    if p is not None:
                        if p not in cache:
                            cache[p] = with_tau_label(pd.read_parquet(p), cfg)[list(tr.columns)]
                        syn = cache[p]
                    ctxs, more, copy_real = build_contexts(ds, st, tr, syn, sseed, cfg, cache)
                    if "tgt_added" in more:
                        log(f"  {ds:<14} split {i:02d} {g:<16} {st:<6} rows added per subtype: {more['tgt_added']}"
                            + (f"  (reused {more['tgt_reused']})" if more["tgt_reused"] else "")
                            + (f"  unfilled: {more['tgt_unfilled']}" if more["tgt_unfilled"] else ""))
                    ctx = ctxs[0]
                    base = dict(dataset=ds, split_idx=i, generator=g, learner=LEARNER, setting=st, source=src,
                                source_mtime=mt, split_hash=sh, bench_version=RUN_VERSION, tau=float(cfg["rmst_tau"]),
                                fake_tabpfn=fake, n_train=len(tr), n_test=len(te),
                                n_syn=int((ctx["_synthetic"] == 1).sum()), **more)
                    n_ev = int((pd.to_numeric(ctx[cfg["event_col"]], errors="coerce") > 0.5).sum())
                    if n_ev < 2:
                        rows.append(dict(base, n_ctx=len(ctx), note=f"undefined: {n_ev} event(s) in the context"))
                        log(f"  {ds:<14} split {i:02d} {g:<16} {st:<6} undefined: {n_ev} event(s)")
                        continue
                    t0 = time.time()
                    try:
                        real = load_scores(ds, i, REAL_TRAIN, "real", len(te))[0] if copy_real else None
                        bags = None
                        if real is not None:
                            score, n_ctx = real, len(ctx)
                        else:
                            scores = []
                            for c in ctxs:
                                _, s_c, info = tabsurv_recommend(c, te, feat_cols, cfg, seed=int(sseed),
                                                                 truncate_tau=TABSURV_TRUNCATE_TAU,
                                                                 max_ctx=TABSURV_MAX_CTX)
                                scores.append(np.asarray(s_c, float))
                            n_ctx = int(info.get("n_ctx", len(ctx)))
                            score = scores[0] if len(scores) == 1 else np.mean(scores, axis=0)
                            bags = np.vstack(scores) if len(scores) > 1 else None
                        rec = (np.asarray(score) > 0).astype(int)
                        save_scores(ds, i, g, st, score, rec, len(te), mt, bags=bags)
                        row = dict(base, n_ctx=n_ctx, treat_rec_pct=float(np.mean(rec)),
                                   elapsed_s=round(time.time() - t0, 1), copied_real_scores=real is not None)
                        rows.append(row)
                        log(f"  {ds:<14} split {i:02d} {g:<16} {st:<6} advised {100 * row['treat_rec_pct']:5.1f}% "
                            f"(benefit > 0)  [{row['elapsed_s']:.0f}s]")
                    except Exception as ex:                                   # noqa: BLE001
                        n_err += 1
                        log(f"  {ds:<14} split {i:02d} {g:<16} {st:<6} [ERROR] {ex!r}")
                        log(traceback.format_exc()[-800:])
                    finally:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    if len(rows) >= 20:                                       # save as we go
                        old = write_runs(old, rows)
                        rows = []
    finally:
        out = write_runs(old, rows)
        log(f"Stage 2 done: {len(out)} run row(s) in {P_TABSURV}; {n_err} error(s)")
    return n_err


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 2: TabSurv on every context of config.TABSURV_RUNS")
    ap.add_argument("--dataset", nargs="*", default=["all"], choices=DATASET_NAMES + ["all"])
    ap.add_argument("--n_splits", type=int, default=N_SPLITS)
    ap.add_argument("--sources", nargs="*", default=None, help="only these sources of config.TABSURV_RUNS")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    cfgs = ALL_CONFIGS if "all" in a.dataset else [NAME_TO_CFG[d] for d in a.dataset]
    n_err = run(cfgs, a.n_splits, a.sources, a.overwrite)
    save_log(os.path.join(OUT_TABSURV, "stage2_report.txt"))
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
