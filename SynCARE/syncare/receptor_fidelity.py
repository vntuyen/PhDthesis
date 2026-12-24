"""
Fidelity of synthetic patients within the receptor-defined breast-cancer subtypes.  Used by
evaluate.py --part fidelity for SynCARE, its ablations and the 8 baseline generators.

Every synthetic table is labelled by one rule, from its own generated ER, PR and HER2 columns
(syncare.receptor.ReceptorRule.codes); SynCARE's intended subtype (_subtype) is not used, so no
generator is scored on labels it chose itself.  The real training split carries the cohort's published
labels (DUKE: Mol_Subtype, equal to its receptor columns).

Each synthetic table is compared with the REAL TRAINING split it was generated from, at the size of the
reference: `draws` random subsamples of n_eval = min(n_ref, rows in the file) synthetic rows (the mean
over the draws is reported), and the real held-out patients as the reference row.  The reference is the
held-out test split, or, where the test split is enriched for treated patients (config.TREATED_TEST), the
test split with its treated patients subsampled to the training split's treated share in each subtype
(evaluate.reference_subsets, passed as `subsets`).  A generator whose metrics equal the reference's
is as close to the training patients as new patients of the same cohort are.

  composition (whole table)
    prop_tv        total-variation distance between the subtype proportions             lower
    w1             mean 1-D Wasserstein distance of the covariates, scaled to [0, 1] by
                   the training range                                                    lower
  within each receptor subtype s
    cov            mean 1-D Wasserstein distance of the covariates within s (scaled
                   as w1)                                                                lower
    surv           mean |KM_real,s(t) - KM_syn,s(t)| on 100 points of [0, max time]      lower
    trt            |share treated within s, synthetic - real|                            lower
    armsurv        mean over the two arms of |KM_real,s,a - KM_syn,s,a|                   lower
    effect         |dRMST_syn(s) - dRMST_real(s)|, dRMST = RMST(tau) of the treated minus
                   the untreated within s (Kaplan-Meier, % of tau): is the relation between
                   treatment and survival within the subtype kept?                       lower
  A metric is undefined (NaN) when the real cell (subtype, or subtype x arm) has fewer than
  `min_cell` training patients (undefined for every generator alike), or when the synthetic table has
  fewer than `min_cell` rows in it (the generator failed to produce that cell: it ranks last there).
  The values per subtype are reported, and their mean over the subtypes, which is NaN when any subtype
  that the real data can score is NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fidelity import kaplan_meier, km_rmst, mean_wasserstein
from .receptor import LEVEL_NAMES, LEVELS

PER_SUBTYPE = ("cov", "surv", "trt", "armsurv", "effect")


def _scaled(tr, other, cols):
    med = tr[cols].apply(pd.to_numeric, errors="coerce").median()
    lo = tr[cols].apply(pd.to_numeric, errors="coerce").min().values.astype(float)
    hi = tr[cols].apply(pd.to_numeric, errors="coerce").max().values.astype(float)
    f = lambda d: (d[cols].apply(pd.to_numeric, errors="coerce").astype(float).fillna(med).fillna(0.0).values - lo) / (hi - lo)
    return f(tr), f(other)


def _km_gap(t_r, e_r, t_s, e_s, grid):
    return float(np.mean(np.abs(kaplan_meier(t_r, e_r, grid) - kaplan_meier(t_s, e_s, grid))))


def one_table(tr, S, c_r, c_s, cfg, feat_cols, min_cell=5):
    """Metrics of one synthetic table S (labels c_s) against the training split tr (labels c_r).
    Returns {"All": {...}, subtype name: {...}}."""
    trt, tcol, ecol, tau = cfg["treatment_col"], cfg["time_col"], cfg["event_col"], float(cfg["rmst_tau"])
    cols = [c for c in feat_cols if tr[c].nunique() > 1]
    Xr, Xs = _scaled(tr, S, cols)
    t_r, e_r = tr[tcol].values.astype(float), tr[ecol].values.astype(float)
    t_s, e_s = S[tcol].values.astype(float), S[ecol].values.astype(float)
    a_r = (tr[trt].values.astype(float) > 0.5).astype(int)
    a_s = (S[trt].values.astype(float) > 0.5).astype(int)
    grid = np.linspace(0, max(float(t_r.max()), float(t_s.max())), 100)
    L = len(LEVEL_NAMES)
    p_r = np.bincount(c_r, minlength=L)[:L] / len(c_r)
    p_s = np.bincount(c_s, minlength=L)[:L] / max(1, len(c_s))
    out = {"All": dict(prop_tv=float(0.5 * np.abs(p_r - p_s).sum()), w1=mean_wasserstein(Xr, Xs),
                       n_real=int(len(tr)), n_syn=int(len(S)), trt_real=float(a_r.mean()), trt_syn=float(a_s.mean()))}
    for k, name in enumerate(LEVELS):
        r, s = c_r == k, c_s == k
        m = {key: np.nan for key in PER_SUBTYPE}
        m.update(n_real=int(r.sum()), n_syn=int(s.sum()), share_real=float(r.mean()), share_syn=float(s.mean()))
        if r.sum() >= min_cell:
            if s.sum() >= min_cell:
                m["cov"] = mean_wasserstein(Xr[r], Xs[s])
                m["surv"] = _km_gap(t_r[r], e_r[r], t_s[s], e_s[s], grid)
                m["trt"] = float(abs(a_s[s].mean() - a_r[r].mean()))
                m.update(trt_real=float(a_r[r].mean()), trt_syn=float(a_s[s].mean()))
            # arms: only those the real data can score (>= min_cell training patients)
            arms = [a for a in (0, 1) if (r & (a_r == a)).sum() >= min_cell]
            gaps, rm_r, rm_s = [], {}, {}
            for a in arms:
                rr, ss = r & (a_r == a), s & (a_s == a)
                if ss.sum() < min_cell:
                    gaps = None
                    break
                gaps.append(_km_gap(t_r[rr], e_r[rr], t_s[ss], e_s[ss], grid))
                rm_r[a], rm_s[a] = km_rmst(t_r[rr], e_r[rr], tau), km_rmst(t_s[ss], e_s[ss], tau)
            m["n_arms_scored"] = len(arms)
            if arms and gaps is not None:
                m["armsurv"] = float(np.mean(gaps))
                if len(arms) == 2:
                    d_r = (rm_r[1] - rm_r[0]) * 100.0 / tau
                    d_s = (rm_s[1] - rm_s[0]) * 100.0 / tau
                    m.update(effect=float(abs(d_s - d_r)), drmst_real=float(d_r), drmst_syn=float(d_s))
        out[name] = m
    return out


def receptor_fidelity(tr, syn, cfg, feat_cols, c_tr, c_syn, n_eval=None, draws=5, min_cell=5, seed=0,
                      reference=False, subsets=None):
    """Per-subtype fidelity of one synthetic table (module docstring).  `c_tr`, `c_syn`: subtype codes
    of the training rows and of every synthetic row.  reference=True: `syn` is the real held-out split,
    used whole (one draw).  subsets: index sets of `syn`, one draw each, in place of the random draws (the
    real reference of a treated-enriched test split).  Returns a list of dicts, one per subtype (and
    "All"), each with the metrics averaged over the draws and the number of draws."""
    c_tr, c_syn = np.asarray(c_tr, int), np.asarray(c_syn, int)
    syn = syn.reset_index(drop=True)
    if subsets is not None:
        sets = [np.sort(np.asarray(ix, int)) for ix in subsets]
        n_eval = int(round(np.mean([len(ix) for ix in sets])))
    else:
        n_eval = len(syn) if (reference or n_eval is None) else int(min(n_eval, len(syn)))
        rng = np.random.default_rng(seed)
        sets = [np.arange(len(syn)) if n_eval >= len(syn) else
                np.sort(rng.choice(len(syn), size=n_eval, replace=False))
                for _ in range(1 if reference or n_eval >= len(syn) else int(draws))]
    runs = [one_table(tr, syn.iloc[idx].reset_index(drop=True), c_tr, c_syn[idx], cfg, feat_cols, min_cell)
            for idx in sets]
    rows = []
    for name in ["All"] + list(LEVELS):
        keys = sorted(set().union(*[r[name].keys() for r in runs]))
        row = dict(subtype=name, n_draws=len(runs), n_eval=int(n_eval))
        for key in keys:
            vals = np.array([r[name].get(key, np.nan) for r in runs], float)
            row[key] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
            if key in PER_SUBTYPE:
                row[f"{key}_undefined_draws"] = int((~np.isfinite(vals)).sum())
        rows.append(row)
    # mean over the subtypes the real data can score; NaN when the table fails one of them
    per = {r["subtype"]: r for r in rows if r["subtype"] != "All"}
    for key in PER_SUBTYPE:
        scorable = [r for r in per.values() if r.get("n_real", 0) >= min_cell and
                    (key not in ("armsurv", "effect") or r.get("n_arms_scored", 0) >= (2 if key == "effect" else 1))]
        vals = [r.get(key, np.nan) for r in scorable]
        rows[0][f"{key}_sub"] = float(np.mean(vals)) if vals and np.isfinite(vals).all() else float("nan")
        rows[0][f"{key}_sub_n"] = len(scorable)
    return rows
