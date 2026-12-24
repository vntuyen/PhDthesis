"""
SynCARE Stage 1 post-processing: two steps applied to the generated patients of each
subtype, both fitted on the real training rows of the same subtype only.

1. Subtype-wise quantile mapping of the covariates (`quantile_map`)
   The denoiser learns the joint structure well but its marginals are smooth
   approximations.  Within each subtype s, every covariate of the synthetic rows is
   replaced by the real subtype-s quantile at the row's synthetic rank:
     continuous           x -> Q_real,s( (rank(x) - 0.5) / m ), linear interpolation
                          between the real order statistics (values are interpolated,
                          not copied, except at the two ends); rounded when integer
     binary / ordinal     levels assigned by rank so the level proportions equal the
                          real subtype proportions (inverted empirical CDF)
     nominal (>= 3 levels, unordered)  left as generated: a rank has no meaning
   The map is monotone per column, so each row keeps its rank on every covariate and
   the rank correlations (and the subtype structure) of the generated rows are kept;
   only the marginal shape changes.  Ties are broken at random.  A subtype with fewer
   than `qm_min_group` real rows uses the map of the whole training split.

2. Subtype-specific survival outcome model (`outcome_model`)
   Time and event are redrawn from a model of the real subtype-s rows:
     event time   ridge-penalised Cox model on the covariate tokens, the treatment and
                  (`cox_interactions`) treatment x covariate terms; L2 penalty chosen by
                  cross-validated partial likelihood (Verweij & van Houwelingen 1994);
                  Breslow baseline cumulative hazard, linearly interpolated between
                  event times; T_e = H0^-1( E / exp(lp) ), E ~ Exp(1); T_e = infinity
                  beyond the last event time
     censoring    reverse Kaplan-Meier of the subtype's censoring times, linearly
                  interpolated; beyond the last censoring time follow-up ends at the
                  subtype's largest observed time
     observed     T = min(T_e, C), event = 1[T_e <= C], clipped to the training range
   A subtype with fewer than `cox_min_events` events uses the model of the whole split.
   Used by default for the observational sampler (Mode F); Mode R keeps the outcomes of
   its counterfactual outcome pass unless `outcome_trial` is set.

3. Treatment model (`treatment_model`; off unless set: the receptor-subtype experiment sets it)
   Mode F only, before step 2: the treatment of every synthetic row is redrawn from a
   propensity model of the real training rows, P(a = 1 | covariates, subtype): an
   L2-penalised logistic regression on the covariate tokens and the subtype indicators (so
   each subtype has its own treated share), the penalty chosen by cross-validated log loss.
   The joint pass alone pulls each subtype's treated share towards the cohort's; with this
   step the synthetic patients keep who is treated within each subtype, and step 2 then draws
   survival under the redrawn treatment.  Mode R assigns treatment 1:1 by design and ignores it.

The variant without subtype layer (A2) has one group: the whole training split.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

DEFAULT_POST = dict(
    quantile_map=True, qm_min_group=20,
    outcome_model=True, outcome_trial=False,
    cox_interactions=True, cox_l2_grid=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
    cox_folds=3, cox_min_events=15,
)
POST_CODE_VERSION = "post-1.0"


def post_settings(overrides=None):
    return {**DEFAULT_POST, **(overrides or {})}


def post_hash(settings):
    if is_noop(settings):
        return "none"
    blob = json.dumps({"s": settings, "v": POST_CODE_VERSION}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def is_noop(settings):
    return not settings.get("quantile_map") and not settings.get("outcome_model")


# --------------------------------------------------------------------------- #
#  1. quantile mapping                                                         #
# --------------------------------------------------------------------------- #
def _ranks(x, rng):
    """Ranks 0..m-1 with ties broken at random."""
    return np.lexsort((rng.random(len(x)), x)).argsort()


def _map_continuous(x, ref, rng, integer):
    ref = np.sort(ref)
    m, k = len(x), len(ref)
    u = (_ranks(x, rng) + 0.5) / m
    out = np.interp(u, (np.arange(k) + 0.5) / k, ref)
    return np.round(out) if integer else out


def _map_levels(x, ref, rng):
    levels, counts = np.unique(ref, return_counts=True)
    cdf = np.cumsum(counts) / counts.sum()
    u = (_ranks(x, rng) + 0.5) / len(x)
    return levels[np.minimum(np.searchsorted(cdf, u, side="left"), len(levels) - 1)]


def quantile_map(syn: pd.DataFrame, syn_lab, tr: pd.DataFrame, tr_lab, schema, min_group=20, seed=0):
    rng = np.random.default_rng(seed)
    out = syn.copy()
    syn_lab, tr_lab = np.asarray(syn_lab), np.asarray(tr_lab)
    for c in schema.feat_cols:
        spec = schema.cols[c]
        kind = spec["kind"]
        if kind in ("const", "nominal"):
            continue
        real_all = pd.to_numeric(tr[c], errors="coerce").values.astype(float)
        x_all = out[c].values.astype(float)
        new = x_all.copy()
        for s in np.unique(syn_lab):
            rows = np.where(syn_lab == s)[0]
            ref = real_all[(tr_lab == s) & np.isfinite(real_all)] if s >= 0 else real_all[np.isfinite(real_all)]
            if len(ref) < min_group:
                ref = real_all[np.isfinite(real_all)]
            if len(rows) < 2 or len(ref) < 2:
                continue
            x = x_all[rows]
            if kind == "continuous":
                new[rows] = _map_continuous(x, ref, rng, spec.get("integer", False))
            else:                                               # binary / ordinal
                new[rows] = _map_levels(x, ref, rng)
        out[c] = new
    return out


# --------------------------------------------------------------------------- #
#  2. ridge Cox model + censoring distribution                                 #
# --------------------------------------------------------------------------- #
def _cox_fit(X, t, d, lam, beta0=None):
    """Ridge Cox (Breslow ties) by L-BFGS.  Objective: -loglik / n + lam / 2 |beta|^2."""
    from scipy.optimize import minimize
    o = np.argsort(t, kind="mergesort")
    X, t, d = X[o], t[o], d[o]
    start = np.searchsorted(t, t, side="left")
    ev = d > 0.5
    n, p = X.shape

    def f(b):
        lp = X @ b
        c = lp.max()
        w = np.exp(lp - c)
        S0 = np.cumsum(w[::-1])[::-1][start]
        S1 = np.cumsum((w[:, None] * X)[::-1], axis=0)[::-1][start]
        ll = np.sum(lp[ev] - c - np.log(S0[ev]))
        g = np.sum(X[ev] - S1[ev] / S0[ev, None], axis=0)
        return -ll / n + 0.5 * lam * b @ b, -g / n + lam * b

    r = minimize(f, np.zeros(p) if beta0 is None else beta0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=500))
    return r.x


def _cox_loglik(b, X, t, d):
    o = np.argsort(t, kind="mergesort")
    X, t, d = X[o], t[o], d[o]
    start = np.searchsorted(t, t, side="left")
    lp = X @ b
    c = lp.max()
    S0 = np.cumsum(np.exp(lp - c)[::-1])[::-1][start]
    ev = d > 0.5
    return float(np.sum(lp[ev] - c - np.log(S0[ev])))


def _choose_l2(X, t, d, grid, folds, seed):
    """Cross-validated partial likelihood: sum_k l(b_-k; all) - l(b_-k; all but fold k)."""
    if len(grid) == 1:
        return grid[0]
    rng = np.random.default_rng(seed)
    fold = rng.permutation(np.arange(len(t)) % folds)
    best, best_s = grid[0], -np.inf
    for lam in grid:
        s = 0.0
        for k in range(folds):
            m = fold != k
            if d[m].sum() < 2:
                continue
            b = _cox_fit(X[m], t[m], d[m], lam)
            s += _cox_loglik(b, X, t, d) - _cox_loglik(b, X[m], t[m], d[m])
        if s > best_s:
            best, best_s = lam, s
    return best


class _GroupOutcome:
    """Event-time Cox model and censoring distribution of one group of real rows."""

    def __init__(self, Z, a, t, d, settings, seed):
        self.inter = bool(settings["cox_interactions"])
        D = self._design(Z, a)
        self.mu = D.mean(0)
        self.sd = D.std(0)
        self.sd[self.sd < 1e-8] = np.inf                     # constant column -> 0
        Ds = (D - self.mu) / self.sd
        self.lam = _choose_l2(Ds, t, d, tuple(settings["cox_l2_grid"]), int(settings["cox_folds"]), seed)
        self.beta = _cox_fit(Ds, t, d, self.lam)
        lp = np.clip(Ds @ self.beta, -30, 30)
        w = np.exp(lp)
        ev_t = np.unique(t[d > 0.5])
        at_risk = np.array([w[t >= u].sum() for u in ev_t])
        n_ev = np.array([np.sum((t == u) & (d > 0.5)) for u in ev_t])
        self.h_t = np.concatenate([[0.0], ev_t])
        self.h_H = np.concatenate([[0.0], np.cumsum(n_ev / at_risk)])
        # reverse Kaplan-Meier: censoring is the "event"
        c_t = np.unique(t[d <= 0.5])
        G, F = 1.0, []
        for u in c_t:
            n_r = np.sum(t >= u)
            n_c = np.sum((t == u) & (d <= 0.5))
            G *= 1 - n_c / n_r
            F.append(1 - G)
        self.c_t = np.concatenate([[0.0], c_t])
        self.c_F = np.concatenate([[0.0], np.asarray(F)])
        self.t_end = float(t.max())
        self.n, self.n_events = len(t), int(d.sum())

    def _design(self, Z, a):
        a = np.asarray(a, float)[:, None]
        return np.hstack([Z, a, a * Z]) if self.inter else np.hstack([Z, a])

    def sample(self, Z, a, rng):
        Ds = (self._design(Z, a) - self.mu) / self.sd
        lp = np.clip(Ds @ self.beta, -30, 30)
        H = rng.exponential(size=len(lp)) / np.exp(lp)
        te = np.where(H <= self.h_H[-1], np.interp(H, self.h_H, self.h_t), np.inf)
        u = rng.random(len(lp))
        if len(self.c_t) > 1:
            c = np.where(u <= self.c_F[-1], np.interp(u, self.c_F, self.c_t), self.t_end)
        else:
            c = np.full(len(lp), self.t_end)
        tt = np.minimum(te, c)
        return tt, (te <= c).astype(int)

    def describe(self):
        return dict(n=self.n, events=self.n_events, l2=self.lam,
                    n_coef=int(len(self.beta)), interactions=self.inter)


class OutcomeModel:
    """Per-group (subtype) outcome models fitted on the real training split."""

    def __init__(self, tr, tr_lab, schema, settings, seed=0):
        self.schema = schema
        Z = schema.encode_covariates(tr).astype(float)
        a = (tr[schema.treatment_col].values.astype(float) > 0.5).astype(float)
        t = np.clip(tr[schema.time_col].values.astype(float), 1e-6, None)
        d = (tr[schema.event_col].values.astype(float) > 0.5).astype(float)
        tr_lab = np.asarray(tr_lab)
        self.t_lo, self.t_hi = float(t.min()), float(t.max())
        self.integer_time = bool(np.allclose(t, np.round(t)))
        self.pooled = _GroupOutcome(Z, a, t, d, settings, seed)
        self.groups = {}
        for s in np.unique(tr_lab):
            if s < 0:
                continue
            m = tr_lab == s
            if d[m].sum() >= settings["cox_min_events"]:
                self.groups[int(s)] = _GroupOutcome(Z[m], a[m], t[m], d[m], settings, seed + 1 + int(s))

    def resample(self, syn: pd.DataFrame, syn_lab, seed=0):
        rng = np.random.default_rng(seed)
        sc = self.schema
        out = syn.copy()
        Z = sc.encode_covariates(out).astype(float)
        a = (out[sc.treatment_col].values.astype(float) > 0.5).astype(float)
        tt = np.zeros(len(out))
        ee = np.zeros(len(out), dtype=int)
        syn_lab = np.asarray(syn_lab)
        for s in np.unique(syn_lab):
            rows = np.where(syn_lab == s)[0]
            g = self.groups.get(int(s), self.pooled)
            tt[rows], ee[rows] = g.sample(Z[rows], a[rows], rng)
        tt = np.clip(tt, self.t_lo, self.t_hi)
        if self.integer_time:
            tt = np.maximum(np.round(tt), self.t_lo)
        out[sc.time_col] = tt
        out[sc.event_col] = ee
        return out

    def describe(self):
        return dict(pooled=self.pooled.describe(),
                    subtypes={str(k): v.describe() for k, v in self.groups.items()})


# --------------------------------------------------------------------------- #
#  the post-processor used by SynCAREGenerator.sample                           #
# --------------------------------------------------------------------------- #
class TreatmentModel:
    """P(treated | covariate tokens, subtype) of the real training rows (step 3 of the module
    docstring): L2-penalised logistic regression with subtype indicators, penalty by 5-fold
    cross-validated log loss."""

    C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)

    def __init__(self, tr, tr_lab, schema, seed=0):
        from sklearn.linear_model import LogisticRegressionCV
        self.schema = schema
        Z = schema.encode_covariates(tr).astype(float)
        a = (tr[schema.treatment_col].values.astype(float) > 0.5).astype(int)
        lab = np.asarray(tr_lab)
        self.levels = sorted(int(v) for v in np.unique(lab) if v >= 0)
        self.mu, self.sd = Z.mean(0), Z.std(0)
        self.sd[self.sd < 1e-8] = np.inf
        self.share = float(a.mean())
        self.group_share = {k: float(a[lab == k].mean()) for k in self.levels}
        self.clf = None
        if 0 < a.sum() < len(a):
            folds = int(max(2, min(5, a.sum(), len(a) - a.sum())))
            self.clf = LogisticRegressionCV(Cs=list(self.C_GRID), cv=folds, scoring="neg_log_loss",
                                            max_iter=2000, random_state=seed).fit(self._design(Z, lab), a)

    def _design(self, Z, lab):
        lab = np.asarray(lab)
        D = [(Z - self.mu) / self.sd]
        if len(self.levels) > 1:
            D.append(np.stack([(lab == k).astype(float) for k in self.levels], axis=1))
        return np.hstack(D)

    def prob(self, df, lab):
        if self.clf is None:
            return np.full(len(df), self.share)
        Z = self.schema.encode_covariates(df).astype(float)
        return self.clf.predict_proba(self._design(Z, lab))[:, 1]

    def resample(self, df, lab, seed=0):
        out = df.copy()
        p = self.prob(out, lab)
        out[self.schema.treatment_col] = (np.random.default_rng(seed).random(len(out)) < p).astype(int)
        return out

    def describe(self):
        return dict(levels=self.levels, real_treated_share=self.share, real_share_by_subtype=self.group_share,
                    C=float(self.clf.C_[0]) if self.clf is not None else None)


class PostProcessor:
    """Built once per (fitted generator, training split, settings); `covariates` and
    `outcome` are called by SynCAREGenerator.sample."""

    def __init__(self, gen, tr, settings, seed=0):
        self.s = dict(settings)
        self.seed = int(seed)
        self.schema = gen.schema
        self.tr = tr
        self.tr_lab = np.asarray(gen.labels)
        self.outcome_model = (OutcomeModel(tr, self.tr_lab, gen.schema, self.s, seed)
                              if self.s["outcome_model"] else None)
        if self.s.get("treatment_model") and not self.s["outcome_model"]:
            raise ValueError("treatment_model needs outcome_model: survival must be redrawn under the redrawn "
                             "treatment")
        self.treatment_model = (TreatmentModel(tr, self.tr_lab, gen.schema, seed)
                                if self.s.get("treatment_model") else None)

    def covariates(self, df, lab, seed=0):
        if not self.s["quantile_map"]:
            return df
        return quantile_map(df, lab, self.tr, self.tr_lab, self.schema, self.s["qm_min_group"],
                            seed=self.seed * 7919 + seed)

    def outcome(self, df, lab, mode, seed=0):
        if mode == "observational" and self.treatment_model is not None:   # step 3, before step 2
            df = self.treatment_model.resample(df, lab, seed=self.seed * 15485863 + seed)
        if self.outcome_model is None or (mode == "trial" and not self.s["outcome_trial"]):
            return df
        return self.outcome_model.resample(df, lab, seed=self.seed * 104729 + seed)

    def describe(self):
        d = dict(settings=self.s, hash=post_hash(self.s))
        if self.outcome_model is not None:
            d["outcome_model"] = self.outcome_model.describe()
        if self.treatment_model is not None:
            d["treatment_model"] = self.treatment_model.describe()
        return d
