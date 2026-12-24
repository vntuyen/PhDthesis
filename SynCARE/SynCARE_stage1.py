"""
=============================================================================
SynCARE_stage1.py  —  SynCARE  |  Stage 1: synthetic patients
=============================================================================
For every saved split, fits the generator on the training split only (one fit of the full generator, one of
the generator without subtype conditioning) and writes the Stage-1 files of config.STAGE1_PLAN:

  file               sampler                                                       used for
  SynCARE_coxR       target trial: covariates within subtype, treatment 1:1,      SynCARE's context (10x pool);
                     survival from the subtype's Cox outcome model                fidelity ablation A1; every-arm
                     (derived from SynCARE: the same patients and arms)           ablation (5x)
  SynCARE_F          observational: treatment from the propensity model,          fidelity row (5x); ablation
                     survival from the Cox outcome model                          "observational sampler" (10x)
  SynCARE            target trial, survival from the diffusion model              ablation "diffusion outcomes"
  SynCARE_F_noPost   observational, no post-processing                            fidelity ablation A3 (5x)
  SynCARE_noSub_F    generator without subtype conditioning, observational        fidelity ablation A2 (5x)

The fitted generators are saved and reused: a later call that needs more files samples from them (no refit).
A task is skipped when its files exist with the same settings and were fitted on the current split.

Writes  {OUT_GEN}/{cohort}/{file}/{aug_6x|aug_11x}/split_{ii}.parquet   (+ _subtype column; split fingerprint)
        {OUT_GEN}/{cohort}/_models/{model}/split_{ii}.pt                  fitted generators
        {OUT_GEN}/{cohort}/_diagnostics/{model}/split_{ii}.json          settings, sizes, rates, times
        {OUT_GEN}/stage1_log.csv

Usage   python SynCARE_stage1.py [--dataset DUKE ...] [--jobs 48] [--splits 0 1] [--quick]
=============================================================================
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import (n_cpus, N_SPLITS, AUG_SIZES, SYNCARE_HP, SYNCARE_QUICK_HP, SYNCARE_POST, SYNCARE_POST_OVERRIDES,
                    MODEL_OF, MODE_OF, DERIVED_FROM, STAGE1_PLAN, ALL_CONFIGS, NAME_TO_CFG, DATASET_NAMES, OUT_GEN,
                    scenario, syn_path, log, save_log, split_file_hash, write_syn_parquet, syn_on_split, get_device)
from prepare_splits import load_one_split

MODEL_ORDER = ["SynCARE", "SynCARE_noSub"]


def post_of(generator):
    """Post-processing settings of one Stage-1 file (config.SYNCARE_POST + overrides).  The treatment model acts on
    observational files only, so a trial file's settings (and its tag) leave it out."""
    from syncare.postprocess import post_settings
    s = post_settings({**SYNCARE_POST, **SYNCARE_POST_OVERRIDES.get(generator, {})})
    if MODE_OF.get(generator) == "trial" or not s.get("treatment_model"):
        s.pop("treatment_model", None)
    return s


def post_tag(generator):
    from syncare.postprocess import post_hash
    return post_hash(post_of(generator))


def diag_path(ds, model, split_idx):
    return os.path.join(OUT_GEN, ds, "_diagnostics", model, f"split_{int(split_idx):02d}.json")


def model_path(ds, model, split_idx):
    return os.path.join(OUT_GEN, ds, "_models", model, f"split_{int(split_idx):02d}.pt")


def model_hp(model, quick=False):
    hp = dict(SYNCARE_HP)
    if quick:
        hp.update(SYNCARE_QUICK_HP)
    return hp


def hp_hash(model, quick=False):
    blob = json.dumps({"model": model, "hp": model_hp(model, quick), "quick": bool(quick), "code": "syncare-1.0"},
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def _finish_table(syn, tr, cfg):
    """Training-split column order and dtypes, positive_outcome, _subtype last."""
    syn = syn.copy()
    syn["positive_outcome"] = (syn[cfg["time_col"]] > cfg["rmst_tau"]).astype(int)
    for c in tr.columns:
        if c not in syn.columns:
            raise KeyError(f"synthetic data lack column {c!r}")
        if pd.api.types.is_integer_dtype(tr[c]):
            v = syn[c].values.astype(float)
            if np.allclose(v, np.round(v)):
                syn[c] = np.round(v).astype(tr[c].dtype)
    return syn[list(tr.columns) + ["_subtype"]].reset_index(drop=True)


def _derive(base_syn, post, mode, seed, tr, cfg):
    """A derived file: the base file's patients, subtypes and arms, with time and event redrawn by the
    post-processing outcome model (outcome_trial)."""
    if "_subtype" not in base_syn:
        raise ValueError("the base file has no _subtype column")
    if post is None or post.outcome_model is None:
        raise ValueError("a derived file needs a post-processing outcome model")
    lab = base_syn["_subtype"].to_numpy()
    df = post.outcome(base_syn.drop(columns=["_subtype"]).reset_index(drop=True), lab, mode, seed=seed)
    df["_subtype"] = lab
    return _finish_table(df, tr, cfg)


def _base_mtime(ds, generator, aug, split_idx):
    """mtime of the file a derived file is made from (None for other files or a missing base)."""
    if generator not in DERIVED_FROM:
        return None
    bp = syn_path(ds, DERIVED_FROM[generator], aug, split_idx)
    return round(os.path.getmtime(bp), 3) if os.path.exists(bp) else None


def _read_diag(ds, model, split_idx, quick):
    try:
        d = json.load(open(diag_path(ds, model, split_idx)))
    except (OSError, ValueError):
        return None
    same_split = d.get("split_hash") == split_file_hash(ds, split_idx)
    return d if d.get("hp_hash") == hp_hash(model, quick) and same_split else None


def _load_model(ds, model, split_idx, quick, device):
    import torch
    p = model_path(ds, model, split_idx)
    if not os.path.exists(p):
        return None
    try:
        try:
            blob = torch.load(p, map_location=device, weights_only=False)
        except TypeError:                                   # torch < 1.13
            blob = torch.load(p, map_location=device)
    except Exception:                                       # noqa: BLE001
        return None
    same_split = blob.get("split_hash") == split_file_hash(ds, split_idx)
    return blob if blob.get("hp_hash") == hp_hash(model, quick) and same_split else None


def run_task(ds, split_idx, model, outputs, quick=False, device="cpu", threads=1, overwrite=False):
    import torch
    torch.set_num_threads(max(1, int(threads)))
    from syncare.generator import SynCAREGenerator
    from syncare.postprocess import PostProcessor, is_noop

    t0 = time.time()
    cfg = NAME_TO_CFG[ds]
    tr, te, feat_cols, split_seed = load_one_split(cfg, split_idx)
    hp = model_hp(model, quick)
    seed = int(split_seed)

    blob = None if overwrite else _load_model(ds, model, split_idx, quick, device)
    if blob is not None:
        gen, t_fit, refit = blob["gen"], blob["fit_seconds"], False
    else:
        gen = SynCAREGenerator(cfg, feat_cols, hp=hp, variant="full" if model == "SynCARE" else "nosub",
                               device=device, seed=seed).fit(tr)
        t_fit, refit = time.time() - t0, True
        mp = model_path(ds, model, split_idx)
        os.makedirs(os.path.dirname(mp), exist_ok=True)
        torch.save(dict(gen=gen, hp_hash=hp_hash(model, quick), split_hash=split_file_hash(ds, split_idx),
                        fit_seconds=round(t_fit, 1)), mp + ".tmp")
        os.replace(mp + ".tmp", mp)

    old = None if (overwrite or refit) else _read_diag(ds, model, split_idx, quick)
    done = dict(old.get("outputs", {})) if old else {}
    posts, post_info = {}, dict(old.get("post", {})) if old else {}
    # derived files last: each reads the file it is derived from, written (or kept) just before
    for generator, aug in sorted(outputs, key=lambda ga: ga[0] in DERIVED_FROM):
        key = f"{generator}|{aug}"
        p = syn_path(ds, generator, aug, split_idx)
        tag = post_tag(generator)
        base_mt = _base_mtime(ds, generator, aug, split_idx)
        if (key in done and syn_on_split(p, ds, split_idx) and done[key].get("post") == tag
                and done[key].get("base_mtime") == base_mt and not overwrite and not refit):
            continue
        k = AUG_SIZES[aug]
        n = len(tr) * k
        # observational files share one raw sample (same seed): the post-processing ablation is paired
        s_seed = seed * 1000 + 10 * k + (1 if MODE_OF[generator] == "observational" else 0)
        ps = post_of(generator)
        if is_noop(ps):
            post = None
        else:
            if tag not in posts:
                posts[tag] = PostProcessor(gen, tr, ps, seed=seed)
                post_info[tag] = posts[tag].describe()
            post = posts[tag]
        if generator in DERIVED_FROM:
            bp = syn_path(ds, DERIVED_FROM[generator], aug, split_idx)
            if base_mt is None or not syn_on_split(bp, ds, split_idx):
                raise RuntimeError(f"{generator} {aug}: no {DERIVED_FROM[generator]} {aug} file of this split to "
                                   f"derive it from")
            syn = _derive(pd.read_parquet(bp), post, MODE_OF[generator], s_seed, tr, cfg)
        else:
            syn = _finish_table(gen.sample(n, mode=MODE_OF[generator], seed=s_seed, post=post), tr, cfg)
        assert len(syn) == n, f"{len(syn)} rows, expected {n}"
        write_syn_parquet(syn, p, split_file_hash(ds, split_idx))
        done[key] = dict(generator=generator, aug_size=aug, path=os.path.relpath(p), n=n,
                         treated_rate=float(syn[cfg["treatment_col"]].mean()),
                         event_rate=float(syn[cfg["event_col"]].mean()),
                         positive_rate=float(syn["positive_outcome"].mean()), post=tag,
                         written_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        if generator in DERIVED_FROM:
            done[key].update(derived_from=DERIVED_FROM[generator],
                             base_mtime=_base_mtime(ds, generator, aug, split_idx))
    diag = dict(dataset=ds, split_idx=int(split_idx), split_seed=seed, model=model, hp_hash=hp_hash(model, quick),
                split_hash=split_file_hash(ds, split_idx), quick=bool(quick), device=device, threads=int(threads),
                n_train=len(tr), real_treated_rate=float(tr[cfg["treatment_col"]].mean()),
                real_event_rate=float(tr[cfg["event_col"]].mean()), outputs=done, hp=hp, post=post_info,
                generator=gen.diag, fit_seconds=round(t_fit, 1), refit=refit,
                total_seconds=round(time.time() - t0, 1), finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                versions=dict(torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__))
    p = diag_path(ds, model, split_idx)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(diag, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(p + ".tmp", p)
    diag["requested"] = [f"{g}|{a}" for g, a in outputs]
    return diag


def task_done(ds, split_idx, model, outputs, quick):
    """Every requested file exists with the requested settings and was fitted on the current split.  A --quick smoke
    test never replaces files written with the full settings."""
    for q in ((True, False) if quick else (False,)):
        d = _read_diag(ds, model, split_idx, q)
        if d is None:
            continue
        have = d.get("outputs", {})
        if all(f"{g}|{a}" in have and have[f"{g}|{a}"].get("post") == post_tag(g)
               and have[f"{g}|{a}"].get("base_mtime") == _base_mtime(ds, g, a, split_idx)
               and syn_on_split(syn_path(ds, g, a, split_idx), ds, split_idx) for g, a in outputs):
            return True
    return False


def build_tasks(configs, split_ids, quick, overwrite):
    """One task per (cohort, split, fitted model): the model's files of config.STAGE1_PLAN."""
    tasks, skipped = [], 0
    for cfg in configs:
        plan = STAGE1_PLAN[scenario(cfg["name"])]
        for i in split_ids:
            for model in MODEL_ORDER:
                outs = [(g, a) for g, a in plan if MODEL_OF[g] == model]
                if not outs:
                    continue
                if not overwrite and task_done(cfg["name"], i, model, outs, quick):
                    skipped += 1
                    continue
                tasks.append((cfg["name"], i, model, outs))
    return tasks, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 1: SynCARE's synthetic patients for every split")
    ap.add_argument("--dataset", nargs="*", default=["all"], choices=DATASET_NAMES + ["all"])
    ap.add_argument("--n_splits", type=int, default=N_SPLITS)
    ap.add_argument("--splits", type=int, nargs="*", default=None, help="only these split indices")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--threads", type=int, default=None, help="torch threads per worker (default: CPUs // jobs)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--quick", action="store_true", help="300 training / 50 diffusion steps (smoke test only)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    cfgs = ALL_CONFIGS if "all" in a.dataset else [NAME_TO_CFG[d] for d in a.dataset]
    split_ids = a.splits if a.splits else list(range(a.n_splits))
    device = get_device() if a.device == "auto" else a.device
    ncpu = n_cpus()
    os.makedirs(OUT_GEN, exist_ok=True)
    tasks, skipped = build_tasks(cfgs, split_ids, a.quick, a.overwrite)
    jobs = max(1, min(a.jobs, len(tasks) or 1))
    threads = a.threads or max(1, ncpu // jobs)
    log(f"Stage 1{'   [QUICK smoke-test settings]' if a.quick else ''}: cohorts {[c['name'] for c in cfgs]}, "
        f"splits {split_ids[0]}..{split_ids[-1]}; {len(tasks)} task(s) to run, {skipped} done; "
        f"{jobs} worker(s) x {threads} thread(s) on {device}")

    rows, n_err, t_all = [], 0, time.time()
    log_cols = ["dataset", "split_idx", "model", "generator", "aug_size", "status", "n_syn", "treated_rate",
                "event_rate", "real_treated_rate", "real_event_rate", "fit_s", "total_s", "quick", "error",
                "finished_at"]

    def report(task, diag=None, err=None):
        ds, i, model, outs = task
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        if err is None:
            req = [diag["outputs"][k] for k in diag.get("requested", []) if k in diag["outputs"]]
            log(f"  {ds:<14} split {i:02d} {model:<13} fit {diag['fit_seconds']:6.0f}s"
                f"{'' if diag['refit'] else ' (saved)'}  total {diag['total_seconds']:6.0f}s  | "
                + "  ".join(f"{o['generator']}/{o['aug_size']}: treated {o['treated_rate']:.2f}" for o in req))
            for o in req:
                rows.append(dict(dataset=ds, split_idx=i, model=model, generator=o["generator"],
                                 aug_size=o["aug_size"], status="ok", n_syn=o["n"],
                                 treated_rate=round(o["treated_rate"], 4), event_rate=round(o["event_rate"], 4),
                                 real_treated_rate=round(diag["real_treated_rate"], 4),
                                 real_event_rate=round(diag["real_event_rate"], 4), fit_s=diag["fit_seconds"],
                                 total_s=diag["total_seconds"], quick=a.quick, finished_at=stamp))
        else:
            log(f"  {ds:<14} split {i:02d} {model:<13} [ERROR] {err}")
            for g, aug in outs:
                rows.append(dict(dataset=ds, split_idx=i, model=model, generator=g, aug_size=aug, status="error",
                                 quick=a.quick, error=str(err)[:300], finished_at=stamp))

    if jobs == 1 or len(tasks) <= 1:
        for t in tasks:
            try:
                report(t, run_task(*t, quick=a.quick, device=device, threads=threads, overwrite=a.overwrite))
            except Exception as ex:                                     # noqa: BLE001
                traceback.print_exc()
                report(t, err=repr(ex))
                n_err += 1
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as pool:
            fut = {pool.submit(run_task, *t, quick=a.quick, device=device, threads=threads,
                               overwrite=a.overwrite): t for t in tasks}
            for f in as_completed(fut):
                try:
                    report(fut[f], f.result())
                except Exception as ex:                                 # noqa: BLE001
                    report(fut[f], err=repr(ex))
                    n_err += 1
    if rows:
        p = os.path.join(OUT_GEN, "stage1_log.csv")
        pd.DataFrame([{c: r.get(c, "") for c in log_cols} for r in rows]).to_csv(
            p, mode="a", header=not os.path.exists(p), index=False)
    log(f"Stage 1 done: {len(tasks) - n_err} task(s), {n_err} error(s), {skipped} skipped, "
        f"{(time.time() - t_all) / 60:.1f} min")
    save_log(os.path.join(OUT_GEN, "stage1_report.txt"))
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
