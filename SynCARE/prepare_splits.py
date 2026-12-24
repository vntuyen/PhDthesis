"""
=============================================================================
prepare_splits.py  —  SynCARE  |  step 0: the train/test splits
=============================================================================
Writes N_SPLITS splits of every cohort (seeds SPLIT_BASE_SEED + i), stratified by receptor subtype x treatment x
event, with TREATED_TEST of the treated patients and the cohort's test_size of the untreated ones in the test
split (config.design_split); scenario B cuts the treated patients of each training subtype of METABRIC's splits
to 5 or 10 (config.scarcity_split).  Every later step reads these files, so all recommenders are trained and
tested on exactly the same patients, and every saved result records the fingerprint of the split it was
computed on (config.split_file_hash).

Saved splits are kept when the data file, the split count, the seed and the design are unchanged.  At the end,
the fingerprints of the splits are compared with those of the published results (input/split_fingerprints.csv):
equal fingerprints mean byte-identical split files, so the cohort files are the ones behind the published results.

  input/splits/{cohort}/split_{ii}_train.csv, split_{ii}_test.csv, meta.json

Usage:  python prepare_splits.py [--dataset DUKE METABRIC ...] [--force]
=============================================================================
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

from config import (ALL_CONFIGS, NAME_TO_CFG, DATASET_NAMES, SPLIT_BASE_SEED, N_SPLITS, SPLITS_ROOT,
                    load_and_split, log, save_log, split_file_hash, split_strata, with_tau_label)

PUBLISHED_SPLITS = os.path.join(os.path.dirname(SPLITS_ROOT), "split_fingerprints.csv")


def _design_key(cfg):
    """The split design, treatment and removed columns of a cohort as one comparable string (saved splits made
    with another are rebuilt; a rebuilt split with new contents has a new fingerprint, and everything computed
    on the old one is redone)."""
    rc = cfg.get("remove_col", ()) or ()
    key = dict(design=cfg.get("split_design"), treatment_col=cfg["treatment_col"],
               remove_col=sorted((rc,) if isinstance(rc, str) else rc))
    if cfg.get("scarcity"):
        key["scarcity"] = cfg["scarcity"]
    return json.dumps(key, sort_keys=True)


def _file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_dataset_splits(cfg, n_splits=N_SPLITS, base_seed=SPLIT_BASE_SEED, force=False):
    """Write the splits of one cohort, unless the saved ones were made with the same data and settings."""
    ds = cfg["name"]
    out_dir = os.path.join(SPLITS_ROOT, ds)
    meta_path = os.path.join(out_dir, "meta.json")
    data_md5 = _file_md5(cfg["data_file"])
    if not force and os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        same = (meta.get("n_splits") == n_splits and meta.get("base_seed") == base_seed
                and abs(float(meta.get("test_size", -1)) - float(cfg["test_size"])) < 1e-9
                and meta.get("data_md5") == data_md5 and meta.get("design_key", "") == _design_key(cfg)
                and all(os.path.exists(os.path.join(out_dir, f"split_{i:02d}_{p}.csv"))
                        for i in range(n_splits) for p in ("train", "test")))
        if same:
            log(f"  {ds}: {n_splits} splits (seeds {base_seed}-{base_seed + n_splits - 1}) already saved — kept")
            return meta
        log(f"  {ds}: saved splits differ (data file, split count, seed or design) — written again")
    os.makedirs(out_dir, exist_ok=True)
    seeds = [base_seed + i for i in range(n_splits)]
    n_tr, n_te, feat_ref, parts, df_all = [], [], None, [], None
    for i, seed in enumerate(seeds):
        df_all, tr, te, feat_cols = load_and_split(cfg, seed=seed)
        if feat_ref is None:
            feat_ref = feat_cols
        assert feat_cols == feat_ref, f"feature columns changed across seeds for {ds}"
        tr.to_csv(os.path.join(out_dir, f"split_{i:02d}_train.csv"), index=False)
        te.to_csv(os.path.join(out_dir, f"split_{i:02d}_test.csv"), index=False)
        parts.append((tr, te))
        n_tr.append(len(tr))
        n_te.append(len(te))
    meta = dict(dataset=ds, n_splits=n_splits, base_seed=base_seed, feat_cols=feat_ref, time_col=cfg["time_col"],
                event_col=cfg["event_col"], treatment_col=cfg["treatment_col"], rmst_tau=cfg["rmst_tau"],
                test_size=cfg["test_size"], split_design=cfg.get("split_design"), design_key=_design_key(cfg),
                data_md5=data_md5, split_seeds=seeds, n_train=n_tr, n_test=n_te)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log(f"  {ds}: {n_splits} splits written to {out_dir}/ (training {min(n_tr)}-{max(n_tr)}, test "
        f"{min(n_te)}-{max(n_te)} patients, {len(feat_ref)} features)")
    log_design_summary(cfg, df_all, parts)
    return meta


def log_design_summary(cfg, df_all, parts):
    """Patients and treated patients of every subtype in the cohort and, on average over the splits, in the
    training and the test split."""
    base = NAME_TO_CFG[cfg["scarcity"]["of"]] if cfg.get("scarcity") else cfg
    trt, ev = base["treatment_col"], base["event_col"]
    sub = lambda d: np.array([k.split("|")[0] for k in split_strata(d, base)])     # noqa: E731
    s_all = sub(df_all)
    log(f"    {'subtype':<11} {'patients':>8} {'treated':>8} {'treated train':>14} {'treated test':>13} "
        f"{'treated events test':>20}")
    for s in sorted(set(s_all)):
        m = s_all == s
        trn = np.mean([((sub(tr) == s) & (tr[trt].values == 1)).sum() for tr, _ in parts])
        tst = np.mean([((sub(te) == s) & (te[trt].values == 1)).sum() for _, te in parts])
        tev = np.mean([((sub(te) == s) & (te[trt].values == 1) & (te[ev].values == 1)).sum() for _, te in parts])
        log(f"    {s:<11} {int(m.sum()):>8} {int(df_all.loc[m, trt].sum()):>8} {trn:>14.1f} {tst:>13.1f} {tev:>20.1f}")


def load_splits(cfg, n_splits=None):
    """The saved splits of a cohort: [(train, test, feat_cols, split_seed), ...]."""
    out_dir = os.path.join(SPLITS_ROOT, cfg["name"])
    meta_path = os.path.join(out_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"no saved splits of {cfg['name']} in {out_dir}: run prepare_splits.py first")
    meta = json.load(open(meta_path))
    n = int(n_splits or meta["n_splits"])
    if n > meta["n_splits"]:
        raise ValueError(f"{n} splits requested, {meta['n_splits']} saved for {cfg['name']}")
    out = []
    for i in range(n):
        tr = with_tau_label(pd.read_csv(os.path.join(out_dir, f"split_{i:02d}_train.csv")), cfg)
        te = with_tau_label(pd.read_csv(os.path.join(out_dir, f"split_{i:02d}_test.csv")), cfg)
        out.append((tr, te, meta["feat_cols"], meta["split_seeds"][i]))
    return out


def load_one_split(cfg, i):
    """(train, test, feat_cols, split_seed) of one saved split, without reading the others."""
    d = os.path.join(SPLITS_ROOT, cfg["name"])
    meta = json.load(open(os.path.join(d, "meta.json")))
    tr = with_tau_label(pd.read_csv(os.path.join(d, f"split_{int(i):02d}_train.csv")), cfg)
    te = with_tau_label(pd.read_csv(os.path.join(d, f"split_{int(i):02d}_test.csv")), cfg)
    return tr, te, meta["feat_cols"], meta["split_seeds"][int(i)]


def compare_with_published(cfgs, n_splits, path=PUBLISHED_SPLITS):
    """Per cohort, how many saved splits have the fingerprint of the split behind the published results.  Equal:
    byte-identical split files.  Different: the cohort file differs from the one used (values, columns or their
    order), so the numbers can differ from the published ones.  Returns {cohort: (equal, compared)}."""
    if not os.path.exists(path):
        return {}
    ref = pd.read_csv(path, dtype={"split_hash": str})
    out = {}
    for cfg in cfgs:
        ds = cfg["name"]
        r = ref[ref["dataset"] == ds].set_index("split_idx")
        idx = [i for i in range(n_splits) if i in r.index]
        if not idx:
            continue
        same = [i for i in idx if split_file_hash(ds, i) == r.loc[i, "split_hash"]]
        out[ds] = (len(same), len(idx))
        if len(same) == len(idx):
            log(f"  {ds:<14} {len(same)} of {len(idx)} split(s) identical to the published ones")
        else:
            d = os.path.join(SPLITS_ROOT, ds)
            n = [len(pd.read_csv(os.path.join(d, f"split_{idx[0]:02d}_{p}.csv"))) for p in ("train", "test")]
            log(f"  {ds:<14} {len(same)} of {len(idx)} split(s) identical to the published ones: the cohort file "
                f"differs from the one behind the published results (values, columns or their order), so the "
                f"numbers can differ (split {idx[0]}: {n[0]} train / {n[1]} test patients here, "
                f"{int(r.loc[idx[0], 'n_train'])} / {int(r.loc[idx[0], 'n_test'])} published)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Step 0: the train/test splits of every cohort")
    ap.add_argument("--dataset", nargs="*", default=["all"], choices=DATASET_NAMES + ["all"])
    ap.add_argument("--n_splits", type=int, default=N_SPLITS)
    ap.add_argument("--force", action="store_true", help="write the splits again")
    a = ap.parse_args(argv)
    cfgs = ALL_CONFIGS if "all" in a.dataset else [NAME_TO_CFG[d] for d in a.dataset]
    # the base cohort of a scenario-B cohort first (its splits share the test split)
    cfgs = sorted(cfgs, key=lambda c: bool(c.get("scarcity")))
    log(f"Splits: {[c['name'] for c in cfgs]}, {a.n_splits} per cohort, seeds {SPLIT_BASE_SEED} onwards -> {SPLITS_ROOT}/")
    for cfg in cfgs:
        prepare_dataset_splits(cfg, n_splits=a.n_splits, force=a.force)
    if os.path.exists(PUBLISHED_SPLITS):
        log(f"Splits against the published results ({PUBLISHED_SPLITS}):")
        compare_with_published(cfgs, a.n_splits)
    save_log(os.path.join(SPLITS_ROOT, "prepare_splits.log"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
