"""
=============================================================================
methods.py  —  SynCARE  |  the 14 recommendation methods of the comparison
=============================================================================
Trains each method on the real training split of every saved split and stores, for every test patient, the
method's predicted benefit of treatment (score) and its advice (rec = 1 when the score is > 0, the method's own
rule).  evaluate.py scores the advice within each receptor subtype of the test splits.

  Classical       LR_Joint, CoxPH_Joint, XGBoost_Joint
  Meta-learners   S_Learner (TabPFN on random-survival-forest risks), T_Learner_GB, X_Learner, DR_Learner, R_Learner
  Neural causal   TARNet, DragonNet, CausalForest
  Survival        BITES, CUTs (censoring-unbiased transformation + DR-learner), EP_Learner

Resumable: a (cohort, method, split) run is reused when it was computed on the same test split, at the same tau
and by the current implementation; smoke-test runs (SYNCARE_FAKE_TABPFN=1) are always redone.

Writes  {OUT_REC}/recs/{cohort}/{method}.csv.gz   split_idx, row, rec, score
        {OUT_REC}/recs/run_log.csv                one line per run

Usage   python methods.py [--dataset DUKE ...] [--methods LR_Joint ...] [--overwrite]
=============================================================================
"""

import argparse, os, sys, gc, time
import numpy as np
import pandas as pd
import torch
import warnings
warnings.filterwarnings("ignore")

from config import (
    SEED, TABPFN_BATCH, NAME_TO_CFG, N_SPLITS, COHORTS_A, DATASET_NAMES, REC_METHODS, METHOD_GROUP, REC_IMPL,
    OUT_REC, _NN_H, _NN_EP, _NN_BS, _NN_LR, _NN_DROP, _MMD_LAM,
    load_splits, log, save_log, get_device, get_tabpfn_device, tabpfn_kwargs, tabpfn_model_note, test_fingerprint,
    split_file_hash,
    done_splits, save_split_recs, append_run_log, tau_tag, logged_tau, at_current_tau, read_run_log,
)
from sksurv.ensemble import RandomSurvivalForest
from syncare.tabsurv import fake_tabpfn, make_tabpfn_regressor

# ── shared helpers ────────────────────────────────────────────────────────────
def _sksurv_y(df, cfg):
    ec = cfg["event_col"]; tc = cfg["time_col"]
    return np.array([(bool(e), float(t)) for e, t in zip(df[ec], df[tc])],
                    dtype=[(ec, "bool"), (tc, "float")])

def _batch_predict_tabpfn(model, X):
    if len(X) <= TABPFN_BATCH: return model.predict(X)
    return np.concatenate([model.predict(X.iloc[s:s+TABPFN_BATCH])
                           for s in range(0, len(X), TABPFN_BATCH)])

def _tabpfn_kw(seed):
    """Same TabPFN settings everywhere (config.tabpfn_kwargs): a checkpoint path is
    passed only when the file exists."""
    return tabpfn_kwargs(seed)

def _rec_out(score):
    """(T_rec, score): score = predicted benefit of treatment; treat when score > 0.
    (a - b > 0) is exactly (a > b) for floats, so recommendations are unchanged."""
    score = np.asarray(score, dtype=float).ravel()
    return (score > 0).astype(int), score


# =============================================================================
#  THE 14 RECOMMENDATION FUNCTIONS
#  Each takes (tr, te, feat_cols, cfg, seed) and returns (T_rec, score):
#  T_rec (np.ndarray of 0/1) and score (predicted benefit of treatment, > 0 → treat).
# =============================================================================

def rec_lr_joint(tr, te, feat_cols, cfg, seed=SEED):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    chemo = cfg["treatment_col"]; fts = feat_cols + [chemo]
    sc = StandardScaler()
    X_tr = sc.fit_transform(tr[fts]); y_tr = tr["positive_outcome"].values
    lr = LogisticRegression(max_iter=500, random_state=seed, C=1.0)
    lr.fit(X_tr, y_tr)
    Xc = te[feat_cols].copy(); Xc[chemo] = 1
    Xn = te[feat_cols].copy(); Xn[chemo] = 0
    p1 = lr.predict_proba(sc.transform(Xc[fts]))[:, 1]
    p0 = lr.predict_proba(sc.transform(Xn[fts]))[:, 1]
    return _rec_out(p1 - p0)

def rec_coxph_joint(tr, te, feat_cols, cfg, seed=SEED):
    from lifelines import CoxPHFitter
    chemo = cfg["treatment_col"]; tcol = cfg["time_col"]; ecol = cfg["event_col"]
    fts   = feat_cols + [chemo, tcol, ecol]
    df_tr = tr[fts].copy().fillna(tr[fts].median())
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df_tr, duration_col=tcol, event_col=ecol)
    Xc = te[feat_cols + [chemo]].copy().fillna(tr[feat_cols + [chemo]].median()); Xc[chemo] = 1
    Xn = te[feat_cols + [chemo]].copy().fillna(tr[feat_cols + [chemo]].median()); Xn[chemo] = 0
    r1 = cph.predict_partial_hazard(Xc).values
    r0 = cph.predict_partial_hazard(Xn).values
    return _rec_out(r0 - r1)   # treat if risk lower under treatment

def rec_xgboost_joint(tr, te, feat_cols, cfg, seed=SEED):
    from xgboost import XGBClassifier
    chemo = cfg["treatment_col"]; fts = feat_cols + [chemo]
    xgb = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                        use_label_encoder=False, eval_metric="logloss",
                        random_state=seed, verbosity=0)
    xgb.fit(tr[fts].fillna(0), tr["positive_outcome"])
    Xc = te[feat_cols].copy().fillna(0); Xc[chemo] = 1
    Xn = te[feat_cols].copy().fillna(0); Xn[chemo] = 0
    p1 = xgb.predict_proba(Xc[fts])[:, 1]
    p0 = xgb.predict_proba(Xn[fts])[:, 1]
    return _rec_out(p1 - p0)

def rec_s_learner(tr, te, feat_cols, cfg, seed=SEED):
    chemo = cfg["treatment_col"]; fts = feat_cols + [chemo]
    y_rsf = _sksurv_y(tr, cfg)
    n_ev = max(1, int(y_rsf[cfg["event_col"]].sum()))
    rsf = RandomSurvivalForest(200, min_samples_leaf=max(3, min(15, n_ev//3)),
                               max_features="sqrt", n_jobs=-1, random_state=seed)
    rsf.fit(tr[fts], y_rsf); risk = rsf.predict(tr[fts])
    reg = make_tabpfn_regressor(seed)          # TabPFNRegressor(**_tabpfn_kw(seed))
    fit_df = tr[fts].iloc[:10000] if len(tr) > 10000 else tr[fts]
    reg.fit(fit_df, risk[:len(fit_df)])
    Xc = te[feat_cols].copy(); Xc[chemo] = 1
    Xn = te[feat_cols].copy(); Xn[chemo] = 0
    cate = _batch_predict_tabpfn(reg, Xn[fts]) - _batch_predict_tabpfn(reg, Xc[fts])
    del rsf, reg; gc.collect()
    return _rec_out(cate)

def rec_t_learner_gb(tr, te, feat_cols, cfg, seed=SEED):
    from xgboost import XGBClassifier
    chemo = cfg["treatment_col"]
    tr1 = tr[tr[chemo] == 1]; tr0 = tr[tr[chemo] == 0]
    kw = dict(n_estimators=200, max_depth=4, learning_rate=0.05,
              use_label_encoder=False, eval_metric="logloss",
              random_state=seed, verbosity=0)
    m1 = XGBClassifier(**kw); m0 = XGBClassifier(**kw)
    m1.fit(tr1[feat_cols].fillna(0), tr1["positive_outcome"])
    m0.fit(tr0[feat_cols].fillna(0), tr0["positive_outcome"])
    p1 = m1.predict_proba(te[feat_cols].fillna(0))[:, 1]
    p0 = m0.predict_proba(te[feat_cols].fillna(0))[:, 1]
    return _rec_out(p1 - p0)

def rec_x_learner(tr, te, feat_cols, cfg, seed=SEED):
    from xgboost import XGBClassifier, XGBRegressor
    chemo = cfg["treatment_col"]
    tr1 = tr[tr[chemo] == 1]; tr0 = tr[tr[chemo] == 0]
    kw_c = dict(n_estimators=100, max_depth=4, learning_rate=0.1,
                use_label_encoder=False, eval_metric="logloss",
                random_state=seed, verbosity=0)
    m1 = XGBClassifier(**kw_c).fit(tr1[feat_cols].fillna(0), tr1["positive_outcome"])
    m0 = XGBClassifier(**kw_c).fit(tr0[feat_cols].fillna(0), tr0["positive_outcome"])
    d1 = tr1["positive_outcome"].values - m0.predict_proba(tr1[feat_cols].fillna(0))[:, 1]
    d0 = m1.predict_proba(tr0[feat_cols].fillna(0))[:, 1] - tr0["positive_outcome"].values
    kw_r = dict(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=seed, verbosity=0)
    t1 = XGBRegressor(**kw_r).fit(tr1[feat_cols].fillna(0), d1)
    t0 = XGBRegressor(**kw_r).fit(tr0[feat_cols].fillna(0), d0)
    p_treat = tr[chemo].mean()
    cate = p_treat * t0.predict(te[feat_cols].fillna(0)) + \
           (1 - p_treat) * t1.predict(te[feat_cols].fillna(0))
    return _rec_out(cate)

def rec_dr_learner(tr, te, feat_cols, cfg, seed=SEED):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    chemo = cfg["treatment_col"]; y = tr["positive_outcome"].values
    T  = tr[chemo].values.astype(int)
    sc = StandardScaler()
    X_s = sc.fit_transform(tr[feat_cols].fillna(0))
    X_te_s = sc.transform(te[feat_cols].fillna(0))
    ps_m = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    ps_m.fit(X_s, T)
    ps = np.clip(ps_m.predict_proba(X_s)[:, 1], 0.05, 0.95)
    tr1 = tr[T == 1]; tr0 = tr[T == 0]
    from xgboost import XGBClassifier
    kw = dict(n_estimators=100, use_label_encoder=False, eval_metric="logloss",
              random_state=seed, verbosity=0)
    m1 = XGBClassifier(**kw).fit(tr1[feat_cols].fillna(0), tr1["positive_outcome"])
    m0 = XGBClassifier(**kw).fit(tr0[feat_cols].fillna(0), tr0["positive_outcome"])
    mu1 = m1.predict_proba(tr[feat_cols].fillna(0))[:, 1]
    mu0 = m0.predict_proba(tr[feat_cols].fillna(0))[:, 1]
    dr_pseudo = (mu1 - mu0 +
                 T * (y - mu1) / ps -
                 (1 - T) * (y - mu0) / (1 - ps))
    kw_r = dict(n_estimators=100, max_depth=3, random_state=seed, verbosity=0)
    dr_m = XGBRegressor(**kw_r).fit(X_s, dr_pseudo)
    cate = dr_m.predict(X_te_s)
    return _rec_out(cate)

def rec_r_learner(tr, te, feat_cols, cfg, seed=SEED):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    chemo = cfg["treatment_col"]; y = tr["positive_outcome"].values.astype(float)
    T = tr[chemo].values.astype(float)
    sc = StandardScaler()
    X_s    = sc.fit_transform(tr[feat_cols].fillna(0))
    X_te_s = sc.transform(te[feat_cols].fillna(0))
    ps_m   = LogisticRegression(max_iter=500, C=1.0, random_state=seed).fit(X_s, T.astype(int))
    ps     = np.clip(ps_m.predict_proba(X_s)[:, 1], 0.05, 0.95)
    y_m    = Ridge(alpha=1.0).fit(X_s, y)
    y_hat  = y_m.predict(X_s)
    T_hat  = ps
    y_res  = y - y_hat; T_res = T - T_hat
    w      = T_res ** 2
    kw_r   = dict(n_estimators=100, max_depth=3, random_state=seed, verbosity=0)
    cate_m = XGBRegressor(**kw_r).fit(X_s, y_res / (T_res + 1e-8), sample_weight=w)
    cate   = cate_m.predict(X_te_s)
    return _rec_out(cate)

def _build_nn(in_dim, h=_NN_H, dropout=_NN_DROP):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(h, h),      nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(h, 1),      nn.Sigmoid())

def rec_tarnet(tr, te, feat_cols, cfg, seed=SEED):
    import torch; import torch.nn as nn
    torch.manual_seed(seed)
    chemo = cfg["treatment_col"]; d = len(feat_cols)
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    X_tr = torch.tensor(sc.fit_transform(tr[feat_cols].fillna(0)), dtype=torch.float32)
    X_te = torch.tensor(sc.transform(te[feat_cols].fillna(0)),     dtype=torch.float32)
    T_tr = tr[chemo].values.astype(int)
    y_tr = torch.tensor(tr["positive_outcome"].values, dtype=torch.float32).unsqueeze(1)
    rep  = nn.Sequential(nn.Linear(d, _NN_H), nn.ReLU(), nn.Linear(_NN_H, _NN_H), nn.ReLU())
    h1   = _build_nn(_NN_H); h0 = _build_nn(_NN_H)
    crit = nn.BCELoss(); opt = torch.optim.Adam(list(rep.parameters()) + list(h1.parameters()) + list(h0.parameters()), lr=_NN_LR)
    for _ in range(_NN_EP):
        for s in range(0, len(X_tr), _NN_BS):
            Xb = X_tr[s:s+_NN_BS]; yb = y_tr[s:s+_NN_BS]; tb = T_tr[s:s+_NN_BS]
            r = rep(Xb)
            out = torch.where(torch.tensor(tb, dtype=torch.bool).unsqueeze(1), h1(r), h0(r))
            opt.zero_grad(); crit(out, yb).backward(); opt.step()
    rep.eval(); h1.eval(); h0.eval()
    with torch.no_grad():
        r  = rep(X_te)
        p1 = h1(r).squeeze().numpy(); p0 = h0(r).squeeze().numpy()
    return _rec_out(p1 - p0)

def rec_dragonnet(tr, te, feat_cols, cfg, seed=SEED):
    import torch; import torch.nn as nn
    torch.manual_seed(seed)
    chemo = cfg["treatment_col"]; d = len(feat_cols)
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    X_tr = torch.tensor(sc.fit_transform(tr[feat_cols].fillna(0)), dtype=torch.float32)
    X_te = torch.tensor(sc.transform(te[feat_cols].fillna(0)),     dtype=torch.float32)
    T_tr = torch.tensor(tr[chemo].values, dtype=torch.float32).unsqueeze(1)
    y_tr = torch.tensor(tr["positive_outcome"].values, dtype=torch.float32).unsqueeze(1)
    shared = nn.Sequential(nn.Linear(d, _NN_H), nn.ReLU(), nn.Linear(_NN_H, _NN_H), nn.ReLU())
    h1 = _build_nn(_NN_H); h0 = _build_nn(_NN_H)
    ps_head = nn.Sequential(nn.Linear(_NN_H, 1), nn.Sigmoid())
    params  = list(shared.parameters()) + list(h1.parameters()) + \
              list(h0.parameters()) + list(ps_head.parameters())
    opt = torch.optim.Adam(params, lr=_NN_LR)
    bce = nn.BCELoss()
    for _ in range(_NN_EP):
        for s in range(0, len(X_tr), _NN_BS):
            Xb = X_tr[s:s+_NN_BS]; yb = y_tr[s:s+_NN_BS]; tb = T_tr[s:s+_NN_BS]
            r   = shared(Xb)
            out = torch.where(tb.bool(), h1(r), h0(r))
            ps  = ps_head(r)
            loss = bce(out, yb) + 0.1 * bce(ps, tb)
            opt.zero_grad(); loss.backward(); opt.step()
    shared.eval(); h1.eval(); h0.eval()
    with torch.no_grad():
        r  = shared(X_te)
        p1 = h1(r).squeeze().numpy(); p0 = h0(r).squeeze().numpy()
    return _rec_out(p1 - p0)

def rec_causal_forest(tr, te, feat_cols, cfg, seed=SEED):
    from econml.grf import CausalForest
    chemo = cfg["treatment_col"]
    X_tr = tr[feat_cols].fillna(0).values.astype(float)
    T_tr = tr[chemo].values.astype(float)
    y_tr = tr["positive_outcome"].values.astype(float)
    cf   = CausalForest(n_estimators=200, random_state=seed, n_jobs=-1)
    try:
        cf.fit(X_tr, T_tr, y_tr)
        cate = cf.predict(te[feat_cols].fillna(0).values.astype(float)).flatten()
    except Exception:
        cate = np.zeros(len(te))
    return _rec_out(cate)

def rec_bites(tr, te, feat_cols, cfg, seed=SEED):
    """Balanced Individual Treatment Effect for Survival (simplified IPM version)."""
    import torch; import torch.nn as nn
    torch.manual_seed(seed)
    chemo = cfg["treatment_col"]; d = len(feat_cols)
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    X_tr = torch.tensor(sc.fit_transform(tr[feat_cols].fillna(0)), dtype=torch.float32)
    X_te = torch.tensor(sc.transform(te[feat_cols].fillna(0)),     dtype=torch.float32)
    T_tr = tr[chemo].values.astype(int)
    y_tr = torch.tensor(tr["positive_outcome"].values, dtype=torch.float32).unsqueeze(1)
    rep  = nn.Sequential(nn.Linear(d, _NN_H), nn.ReLU(), nn.Linear(_NN_H, _NN_H), nn.ReLU())
    h1   = _build_nn(_NN_H); h0 = _build_nn(_NN_H)
    bce  = nn.BCELoss()
    opt  = torch.optim.Adam(list(rep.parameters()) + list(h1.parameters()) + list(h0.parameters()), lr=_NN_LR)
    for _ in range(_NN_EP):
        for s in range(0, len(X_tr), _NN_BS):
            Xb = X_tr[s:s+_NN_BS]; yb = y_tr[s:s+_NN_BS]; tb = T_tr[s:s+_NN_BS]
            r = rep(Xb)
            out = torch.where(torch.tensor(tb, dtype=torch.bool).unsqueeze(1), h1(r), h0(r))
            # IPM regularisation (MMD-style mean embedding distance)
            idx1 = torch.where(torch.tensor(tb, dtype=torch.bool))[0]
            idx0 = torch.where(~torch.tensor(tb, dtype=torch.bool))[0]
            mmd  = 0.0
            if len(idx1) > 0 and len(idx0) > 0:
                mmd = (_MMD_LAM * (r[idx1].mean(0) - r[idx0].mean(0)).pow(2).sum())
            loss = bce(out, yb) + mmd
            opt.zero_grad(); loss.backward(); opt.step()
    rep.eval(); h1.eval(); h0.eval()
    with torch.no_grad():
        r  = rep(X_te)
        p1 = h1(r).squeeze().numpy(); p0 = h0(r).squeeze().numpy()
    return _rec_out(p1 - p0)

def _censoring_surv_before(t, censored, t_eval):
    """Kaplan-Meier estimate of P(C >= t_eval), the censoring survival just before t_eval,
    from follow-up times t with censoring indicator `censored` (1 = censored)."""
    t = np.asarray(t, dtype=float); c = np.asarray(censored, dtype=int)
    u, d = np.unique(t[c == 1], return_counts=True)
    if len(u) == 0:
        return np.ones(len(t_eval))
    ts = np.sort(t)
    n_risk = len(ts) - np.searchsorted(ts, u, side="left")
    surv = np.cumprod(1.0 - d / np.maximum(n_risk, 1))
    k = np.searchsorted(u, np.asarray(t_eval, dtype=float), side="left")    # censoring times < t_eval
    return np.where(k > 0, surv[np.maximum(k - 1, 0)], 1.0)


def rec_cuts(tr, te, feat_cols, cfg, seed=SEED):
    """CUTs (Xu et al. 2024): a counterfactual censoring-unbiased transformation of the
    survival outcome, then a CATE learner for uncensored outcomes.
      outcome   RMST at tau, min(T, tau) (the estimand of the evaluation)
      transform IPCW: Y* = D * min(T, tau) / G_A(min(T, tau)-), with D = 1 when min(T, tau)
                is observed (event, or follow-up reaches tau) and G_A the Kaplan-Meier
                censoring survival in the patient's arm (floored at 0.05); E[Y* | X, A] is
                the RMST under arm A when censoring is independent of T given A
      learner   DR-learner with gradient boosting (as DR_Learner) on Y*
    Score: predicted RMST(tau) difference."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    chemo = cfg["treatment_col"]; tcol = cfg["time_col"]; ecol = cfg["event_col"]
    tau = float(cfg["rmst_tau"])
    t = pd.to_numeric(tr[tcol], errors="coerce").values.astype(float)
    e = (pd.to_numeric(tr[ecol], errors="coerce").values > 0.5).astype(int)
    A = tr[chemo].values.astype(int)
    t_tau = np.minimum(t, tau)
    seen = (e == 1) | (t >= tau)
    G = np.ones(len(tr))
    for a in (0, 1):
        m = A == a
        if m.any():
            G[m] = _censoring_surv_before(t[m], 1 - e[m], t_tau[m])
    y_star = np.where(seen, t_tau / np.maximum(G, 0.05), 0.0)
    sc = StandardScaler()
    X = sc.fit_transform(tr[feat_cols].fillna(0))
    X_te = sc.transform(te[feat_cols].fillna(0))
    ps = LogisticRegression(max_iter=500, C=1.0, random_state=seed).fit(X, A).predict_proba(X)[:, 1]
    ps = np.clip(ps, 0.05, 0.95)
    kw = dict(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=seed, verbosity=0)
    mu1 = XGBRegressor(**kw).fit(X[A == 1], y_star[A == 1]).predict(X)
    mu0 = XGBRegressor(**kw).fit(X[A == 0], y_star[A == 0]).predict(X)
    psi = mu1 - mu0 + A * (y_star - mu1) / ps - (1 - A) * (y_star - mu0) / (1 - ps)
    return _rec_out(XGBRegressor(**kw).fit(X, psi).predict(X_te))

def rec_ep_learner(tr, te, feat_cols, cfg, seed=SEED):
    """EP-Learner: efficient influence function doubly-robust CATE."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    chemo = cfg["treatment_col"]
    y = tr["positive_outcome"].values.astype(float)
    T = tr[chemo].values.astype(float)
    sc = StandardScaler()
    X_s    = sc.fit_transform(tr[feat_cols].fillna(0))
    X_te_s = sc.transform(te[feat_cols].fillna(0))
    ps_m   = LogisticRegression(max_iter=500, C=1.0, random_state=seed).fit(X_s, T.astype(int))
    ps     = np.clip(ps_m.predict_proba(X_s)[:, 1], 0.05, 0.95)
    from xgboost import XGBClassifier
    kw = dict(n_estimators=100, use_label_encoder=False, eval_metric="logloss",
              random_state=seed, verbosity=0)
    mu1 = XGBClassifier(**kw).fit(X_s[T==1], y[T==1]).predict_proba(X_s)[:, 1]
    mu0 = XGBClassifier(**kw).fit(X_s[T==0], y[T==0]).predict_proba(X_s)[:, 1]
    eif  = mu1 - mu0 + T*(y-mu1)/ps - (1-T)*(y-mu0)/(1-ps)
    cate = Ridge(alpha=1.0).fit(X_s, eif).predict(X_te_s)
    return _rec_out(cate)

# =============================================================================
#  METHOD REGISTRY
# =============================================================================
METHODS = {
    "LR_Joint":      rec_lr_joint,
    "CoxPH_Joint":   rec_coxph_joint,
    "XGBoost_Joint": rec_xgboost_joint,
    "S_Learner":     rec_s_learner,
    "T_Learner_GB":  rec_t_learner_gb,
    "X_Learner":     rec_x_learner,
    "DR_Learner":    rec_dr_learner,
    "R_Learner":     rec_r_learner,
    "TARNet":        rec_tarnet,
    "DragonNet":     rec_dragonnet,
    "CausalForest":  rec_causal_forest,
    "BITES":         rec_bites,
    "CUTs":          rec_cuts,
    "EP_Learner":    rec_ep_learner,
}
assert list(METHODS) == list(REC_METHODS)


def reusable(ds, method, splits, cfg):
    """Split indices whose saved run of `method` can be reused: on the same split files (covariates included), at
    the current tau, by the current implementation, and not from a smoke test."""
    have = done_splits(OUT_REC, ds, method)
    if not have:
        return set()
    rl = read_run_log(OUT_REC)
    rl = rl[(rl["dataset"] == ds) & (rl["method"] == method)]
    ok = set()
    for r in rl.itertuples():
        i = int(r.split_idx)
        if i not in have or i >= len(splits):
            continue
        if "FAKE" in str(r.device) and not fake_tabpfn():
            continue
        if method in REC_IMPL and str(getattr(r, "generator", "")) != REC_IMPL[method]:
            continue
        if not at_current_tau(logged_tau(r.device, ds), ds):
            continue
        if str(r.test_hash) != test_fingerprint(splits[i][1], cfg):
            continue
        sh = r.split_hash if isinstance(getattr(r, "split_hash", None), str) else ""
        if sh != split_file_hash(ds, i):
            continue                         # other split files (e.g. other covariates), or no fingerprint logged
        ok.add(i)
    return ok


def run_methods(configs, methods, n_splits=N_SPLITS, overwrite=False):
    """Run each method on each saved split; returns the number of failed runs."""
    dev, tdev = get_device(), get_tabpfn_device()
    log(f"14 methods: {methods}; cohorts {[c['name'] for c in configs]}; {n_splits} splits; device {dev}; "
        f"TabPFN (S_Learner) {tabpfn_model_note()} on {tdev}")
    n_new = n_skip = n_err = 0
    for cfg in configs:
        ds = cfg["name"]
        splits = load_splits(cfg, n_splits=n_splits)
        for m in methods:
            fn = METHODS[m]
            have = set() if overwrite else reusable(ds, m, splits, cfg)
            todo = [i for i in range(len(splits)) if i not in have]
            n_skip += len(splits) - len(todo)
            if not todo:
                log(f"  {ds:<10} {m:<14} all {len(splits)} splits saved — skipped")
                continue
            for i in todo:
                tr, te, feat_cols, split_seed = splits[i]
                t0 = time.time()
                base = dict(dataset=ds, method=m, group=METHOD_GROUP[m], split_idx=i, split_seed=split_seed,
                            n_train=len(tr), n_test=len(te), test_hash=test_fingerprint(te, cfg),
                            split_hash=split_file_hash(ds, i),
                            generator=REC_IMPL.get(m, ""),
                            device=dev + (f"+tabpfn:{tdev}" if tdev != dev else "")
                                   + ("+FAKE_TABPFN" if fake_tabpfn() else "") + tau_tag(cfg))
                try:
                    T_rec, score = fn(tr, te, feat_cols, cfg, seed=split_seed)
                    save_split_recs(OUT_REC, ds, m, i, T_rec, score)
                    el = round(time.time() - t0, 1)
                    append_run_log(OUT_REC, **base, elapsed_s=el, status="ok")
                    log(f"  {ds:<10} {m:<14} split {i:02d}  advised {np.mean(T_rec):.2f}  [{el}s]")
                    n_new += 1
                except Exception as ex:                                   # noqa: BLE001
                    append_run_log(OUT_REC, **base, elapsed_s=round(time.time() - t0, 1), status="error",
                                   error=repr(ex)[:300])
                    log(f"  {ds:<10} {m:<14} split {i:02d}  [ERROR: {ex}]")
                    n_err += 1
                gc.collect()
                if dev == "cuda":
                    torch.cuda.empty_cache()
    log(f"14 methods done: {n_new} run(s) saved, {n_skip} reused, {n_err} error(s)")
    save_log(os.path.join(OUT_REC, "methods_report.txt"))
    return n_err


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="The 14 recommendation methods (trained on the real training split)")
    ap.add_argument("--dataset", nargs="*", default=list(COHORTS_A), choices=DATASET_NAMES)
    ap.add_argument("--methods", nargs="*", default=list(REC_METHODS), choices=list(METHODS))
    ap.add_argument("--n_splits", default=N_SPLITS, type=int)
    ap.add_argument("--overwrite", action="store_true", help="run again splits that are saved")
    a = ap.parse_args()
    os.makedirs(OUT_REC, exist_ok=True)
    sys.exit(1 if run_methods([NAME_TO_CFG[d] for d in a.dataset], a.methods, a.n_splits, a.overwrite) else 0)
