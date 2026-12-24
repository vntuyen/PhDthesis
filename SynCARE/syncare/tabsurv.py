"""
TabSurv as published (Vu et al., medRxiv 2025.10.03.25337265), Stage 2 of SynCARE.

  Stage A  TabPFN regressor fitted on the UNCENSORED context rows
           (features + treatment -> observed survival time); it predicts a time
           for every censored row, and the imputed time is max(prediction, C),
           since a censored patient survived at least to C.
  Stage B  TabPFN regressor fitted on all context rows with the completed times.
           With truncate_tau=True the target is min(time, tau), so
           Stage B predicts restricted mean survival up to tau, the quantity the
           evaluation scores.
  Advice   every test patient is duplicated with treatment = 0 and = 1;
           score = mu(x, 1) - mu(x, 0) = predicted benefit of treatment;
           treatment is recommended when score > 0.

The context is the real training split, optionally plus synthetic rows
(column ``_synthetic`` = 1).  It is capped at ``max_ctx`` rows by keeping every
real row and a seeded random subset of the synthetic rows.

TabPFN reads its licence token from the environment (TABPFN_TOKEN); nothing is
hard-coded here.  SYNCARE_FAKE_TABPFN=1 swaps TabPFN for a gradient-boosting
regressor so the pipeline can be smoke-tested on a machine without TabPFN; it
prints a warning on every call and tags the run log, and must never be used
for results.
"""
from __future__ import annotations

import gc
import os
import sys

import numpy as np
import pandas as pd

FAKE_ENV = "SYNCARE_FAKE_TABPFN"


def fake_tabpfn() -> bool:
    return os.environ.get(FAKE_ENV, "").strip() == "1"


class _FakeTabPFN:
    """Stand-in for smoke tests only (SYNCARE_FAKE_TABPFN=1)."""

    def __init__(self, seed=0):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.m = HistGradientBoostingRegressor(max_iter=100, random_state=seed)

    def fit(self, X, y):
        self.m.fit(np.asarray(X, float), np.asarray(y, float))
        return self

    def predict(self, X):
        return self.m.predict(np.asarray(X, float))


def make_tabpfn_regressor(seed: int = 0):
    """TabPFNRegressor with the pipeline's device and checkpoint (config.tabpfn_kwargs)."""
    if fake_tabpfn():
        print(f"  [WARNING] {FAKE_ENV}=1: TabPFN replaced by gradient boosting "
              f"(smoke test only, NOT TabSurv results)", file=sys.stderr, flush=True)
        return _FakeTabPFN(seed)
    from tabpfn import TabPFNRegressor
    from config import tabpfn_kwargs
    return TabPFNRegressor(**tabpfn_kwargs(seed))


def batch_predict(model, X: pd.DataFrame, batch: int | None = None) -> np.ndarray:
    if batch is None:
        from config import TABPFN_BATCH
        batch = TABPFN_BATCH
    if len(X) <= batch:
        return np.asarray(model.predict(X), float)
    return np.concatenate([np.asarray(model.predict(X.iloc[s:s + batch]), float)
                           for s in range(0, len(X), batch)])


def cap_context(ctx: pd.DataFrame, max_ctx: int, seed: int = 0) -> pd.DataFrame:
    """Keep every real row and a random subset of synthetic rows, max_ctx in total."""
    if max_ctx is None or len(ctx) <= max_ctx:
        return ctx
    syn = ctx["_synthetic"].values == 1 if "_synthetic" in ctx else np.zeros(len(ctx), bool)
    real_idx, syn_idx = np.where(~syn)[0], np.where(syn)[0]
    rng = np.random.default_rng(seed)
    if len(real_idx) >= max_ctx:
        keep = np.sort(rng.choice(real_idx, size=max_ctx, replace=False))
    else:
        keep = np.sort(np.r_[real_idx, rng.choice(syn_idx, size=max_ctx - len(real_idx), replace=False)])
    return ctx.iloc[keep].reset_index(drop=True)


def tabsurv_recommend(ctx_df: pd.DataFrame, test_df: pd.DataFrame, feat_cols, cfg: dict,
                      seed: int = 0, truncate_tau: bool = True, max_ctx: int = 10000):
    """Returns (T_rec, score, info).  score = mu(x, 1) - mu(x, 0) (predicted benefit)."""
    trt, tcol, ecol, tau = cfg["treatment_col"], cfg["time_col"], cfg["event_col"], float(cfg["rmst_tau"])
    fts = list(feat_cols) + [trt]
    ctx = cap_context(ctx_df, max_ctx, seed)
    X = ctx[fts].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).fillna(0.0)
    t = ctx[tcol].values.astype(float)
    e = ctx[ecol].values.astype(float) > 0.5

    # Stage A: impute survival times of censored rows from the uncensored rows
    t_imp = t.copy()
    if (~e).any() and e.sum() >= 2:
        reg_a = make_tabpfn_regressor(seed).fit(X[e], t[e])
        t_imp[~e] = np.maximum(batch_predict(reg_a, X[~e]), t[~e])
        del reg_a
    y = np.minimum(t_imp, tau) if truncate_tau else t_imp

    # Stage B: completed (restricted) time on all rows, counterfactual advice
    reg_b = make_tabpfn_regressor(seed).fit(X, y)
    med = X.median()
    Xt = test_df[list(feat_cols)].apply(pd.to_numeric, errors="coerce").fillna(med[list(feat_cols)]).fillna(0.0)
    X1, X0 = Xt.copy(), Xt.copy()
    X1[trt], X0[trt] = 1, 0
    mu1 = batch_predict(reg_b, X1[fts])
    mu0 = batch_predict(reg_b, X0[fts])
    del reg_b
    gc.collect()
    score = mu1 - mu0
    info = dict(n_ctx=len(ctx), n_ctx_syn=int(ctx["_synthetic"].sum()) if "_synthetic" in ctx else 0,
                n_uncensored=int(e.sum()), fake_tabpfn=fake_tabpfn())
    return (score > 0).astype(int), np.asarray(score, float), info
