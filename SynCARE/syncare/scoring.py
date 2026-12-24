"""
syncare/scoring.py  —  scoring advice within the receptor subtypes of a test split

Metric: within a cohort of test patients, the restricted mean survival time
(RMST, Kaplan-Meier, up to tau) of the patients whose received treatment matched the advice minus that of the
patients whose treatment did not, in % of tau (`drmst`).

Where treated patients have a worse prognosis (chemotherapy, radiotherapy: confounding by indication), this
unweighted difference rises as fewer patients are advised treatment, whatever their choice ("Treat none" scores
high).  So every advice is also compared with random advice to exactly as many patients of the cell (a permutation
reference with `draws` random advice vectors):  gain over random advice = drmst - mean of the reference (`excess`).

Decision rules (advise):  gt0  treat if the predicted benefit > 0 (TabSurv's rule);  gtD  treat if it exceeds D % of
tau.  Tests: Wilcoxon signed-rank over units, Holm's adjustment, the Nadeau-Bengio corrected resampled t-test.
"""
import numpy as np
import pandas as pd

MIN_N = 5                       # fewest matched (and unmatched) patients (config.MIN_N)


class Cell:
    """The test patients of one cohort (dataset x split x subtype), sorted by time with events before censorings at
    tied times, so that the Kaplan-Meier curve of any subgroup is a cumulative product over this order."""

    def __init__(self, t, e, a, tau):
        t, e, a = np.asarray(t, float), np.asarray(e, float), np.asarray(a, int)
        self.order = np.lexsort((-e, t))
        self.t, self.e, self.a = t[self.order], (e[self.order] > 0.5), a[self.order]
        self.tau = float(tau)
        self.n = len(t)
        tt = np.minimum(self.t, self.tau)
        self.widths = np.diff(np.concatenate([[0.0], tt]))
        self.tail = max(self.tau - (tt[-1] if len(tt) else 0.0), 0.0)

    def rmst(self, masks):
        """RMST(tau) of the Kaplan-Meier curve of each group, one group per row of `masks` (D x n, sorted order)."""
        M = np.atleast_2d(np.asarray(masks, bool))
        atrisk = np.cumsum(M[:, ::-1], axis=1)[:, ::-1]
        h = np.where(M & self.e[None, :], 1.0 / np.maximum(atrisk, 1), 0.0)
        S = np.cumprod(1.0 - h, axis=1)
        S0 = np.concatenate([np.ones((M.shape[0], 1)), S[:, :-1]], axis=1)
        return (S0 * self.widths[None, :]).sum(axis=1) + S[:, -1] * self.tail

    def drmst(self, rec_sorted):
        """Matched minus unmatched RMST difference (% of tau) of advice vectors (D x n, sorted order); NaN where
        either side has fewer than MIN_N patients.  Returns (drmst, n_matched)."""
        R = np.atleast_2d(np.asarray(rec_sorted, int))
        matched = R == self.a[None, :]
        n_m = matched.sum(axis=1)
        ok = (n_m >= MIN_N) & (self.n - n_m >= MIN_N)
        out = np.full(R.shape[0], np.nan)
        if ok.any():
            out[ok] = (self.rmst(matched[ok]) - self.rmst(~matched[ok])) / self.tau * 100.0
        return out, n_m

    def null(self, k, draws=1000, seed=0):
        """Random advice to exactly k of the cell's patients, `draws` times: (mean, sd, number defined)."""
        rng = np.random.default_rng([int(seed), int(self.n), int(k), 7717])
        if k <= 0 or k >= self.n:
            d, _ = self.drmst(np.full((1, self.n), int(k > 0)))
            return float(d[0]), 0.0, int(np.isfinite(d[0]))
        ranks = np.argsort(np.argsort(rng.random((draws, self.n)), axis=1), axis=1)
        d, _ = self.drmst((ranks < k).astype(int))
        f = d[np.isfinite(d)]
        if len(f) < 2:
            return np.nan, np.nan, len(f)
        return float(f.mean()), float(f.std(ddof=1)), len(f)

    def km(self, mask, grid):
        """Kaplan-Meier survival of one group (mask in sorted order) on `grid`."""
        m = np.asarray(mask, bool)
        atrisk = np.cumsum(m[::-1])[::-1]
        h = np.where(m & self.e, 1.0 / np.maximum(atrisk, 1), 0.0)
        S = np.cumprod(1.0 - h)
        idx = np.searchsorted(self.t, np.asarray(grid, float), side="right") - 1
        return np.where(idx >= 0, S[np.clip(idx, 0, None)], 1.0)


def advise(rule, score, tau):
    """(n,) advice (0/1) of a threshold rule: gt0 (benefit > 0) or gtD (benefit > D % of tau)."""
    s = np.asarray(score, float)
    if rule == "gt0":
        return (s > 0).astype(int)
    if rule.startswith("gt"):
        return (s > float(rule[2:]) / 100.0 * tau).astype(int)
    raise ValueError(f"unknown rule {rule!r}")


def score_split(ds, i, te, cfg, sub_te, policies, sparse_subtypes, draws=1000, null_cache=None, seed=0,
                km_policies=(), grid=None):
    """Rows (one per policy x cell) for one test split; cells: the whole split ("All") and each subtype.
    policies: {name: (n,) advice}; sparse_subtypes: the subtypes that had a sparse arm in this training split.
    km_policies: policies whose matched and unmatched Kaplan-Meier curves on `grid` are returned as well.
    Returns (rows, km_rows)."""
    tau = float(cfg["rmst_tau"])
    t = te[cfg["time_col"]].values.astype(float)
    e = te[cfg["event_col"]].values.astype(float)
    a = te[cfg["treatment_col"]].values.astype(int)
    labels = np.array([None if x is None else str(x) for x in sub_te], dtype=object)
    cells = [("All", np.arange(len(te)))]
    for k in [x for x in dict.fromkeys(labels) if x is not None]:
        cells.append((k, np.flatnonzero(labels == k)))
    cache = {} if null_cache is None else null_cache
    built = {k: Cell(t[idx], e[idx], a[idx], tau) for k, idx in cells}
    rows, kms = [], []
    for pol, rec in policies.items():
        rec = np.asarray(rec, int)
        for k, idx in cells:
            c = built[k]
            r_sorted = rec[idx][c.order]
            d, n_m = c.drmst(r_sorted)
            kk = int(r_sorted.sum())
            key = (ds, int(i), k, kk)
            if key not in cache:
                cache[key] = c.null(kk, draws=draws, seed=seed)
            mu, sd, nd = cache[key]
            dd = float(d[0])
            rows.append(dict(dataset=ds, split_idx=int(i), subtype=k, policy=pol, n=int(len(idx)),
                             n_treated=int(c.a.sum()), n_events=int(c.e.sum()), advised=kk,
                             share=kk / max(len(idx), 1), n_matched=int(n_m[0]), drmst=dd, null_mean=mu, null_sd=sd,
                             null_draws=nd, excess=dd - mu if np.isfinite(dd) and np.isfinite(mu) else np.nan,
                             sparse=bool(k in sparse_subtypes) if k != "All" else bool(len(sparse_subtypes))))
            if pol in km_policies and grid is not None and k != "All" and np.isfinite(dd):
                matched = r_sorted == c.a
                kms.append(pd.DataFrame(dict(dataset=ds, split_idx=int(i), subtype=k, policy=pol, t=grid,
                                             km_matched=c.km(matched, grid), km_unmatched=c.km(~matched, grid))))
    return rows, kms


# -----------------------------------------------------------------------------------------------------------------
#  Tests
# -----------------------------------------------------------------------------------------------------------------
def holm(pvals):
    """Holm-adjusted p-values, in the input order (NaN stays NaN)."""
    p = np.asarray(pvals, float)
    ok = np.flatnonzero(np.isfinite(p))
    adj = np.full(len(p), np.nan)
    order = ok[np.argsort(p[ok])]
    m, run = len(order), 0.0
    for r, j in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[j]))
        adj[j] = run
    return adj


def wilcoxon_p(x):
    """Two-sided Wilcoxon signed-rank p (zeros dropped); 1.0 when nothing is left to rank, NaN when empty."""
    from scipy import stats
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) == 0:
        return np.nan
    if np.all(x == 0):
        return 1.0
    return float(stats.wilcoxon(x, zero_method="wilcox").pvalue)


def nadeau_bengio(diffs, n_train, n_test, alpha=0.05, ndigits=4):
    """Corrected resampled t-test (Nadeau and Bengio, Machine Learning 2003) for paired per-split differences:
    repeated train/test splits share patients, so the variance of the mean is (1/J + n_test/n_train) s^2.
    Returns mean difference, t, p and the (1 - alpha) interval, rounded to `ndigits` (None: unrounded)."""
    from scipy import stats
    d = np.asarray([x for x in diffs if np.isfinite(x)], float)
    J = len(d)
    if J < 2:
        return dict(mean_diff=np.nan, t=np.nan, p=np.nan, ci_lo=np.nan, ci_hi=np.nan, n=J)
    se = np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1))
    if se == 0:
        tt, pp = (0.0, 1.0) if d.mean() == 0 else (np.inf * np.sign(d.mean()), 0.0)
    else:
        tt = d.mean() / se
        pp = float(2 * stats.t.sf(abs(tt), J - 1))
    q = stats.t.ppf(1 - alpha / 2, J - 1)
    r = (lambda v: float(v)) if ndigits is None else (lambda v: round(float(v), ndigits))
    return dict(mean_diff=r(d.mean()), t=r(tt), p=r(pp), ci_lo=r(d.mean() - q * se), ci_hi=r(d.mean() + q * se),
                n=J)


def paired(cells, a, b, metric, sparse_only=True):
    """Paired differences a - b per cell, per dataset x split unit and per dataset x subtype cohort."""
    x = cells[cells["subtype"] != "All"]
    if sparse_only:
        x = x[x["sparse"].astype(bool)]
    key = ["dataset", "split_idx", "subtype"]
    da = x[x["policy"] == a].set_index(key)[metric]
    db = x[x["policy"] == b].set_index(key)[metric]
    d = (da - db).dropna()
    return d, d.groupby(level=["dataset", "split_idx"]).mean(), d.groupby(level=["dataset", "subtype"]).mean()


def test_pair(cells, a, b, metric, sizes, sparse_only=True, alpha=0.05):
    """One comparison a - b: unit-level Wilcoxon, the Nadeau-Bengio test per dataset, the cohorts and cells."""
    d, unit, coh = paired(cells, a, b, metric, sparse_only)
    nb = {}
    for ds, u in unit.groupby(level="dataset"):
        sz = sizes[sizes["dataset"] == ds]
        nb[ds] = nadeau_bengio(u.values, float(sz["n_train"].mean()), float(sz["n_test"].mean()), alpha)
    return dict(a=a, b=b, metric=metric, units=len(unit), mean=float(unit.mean()) if len(unit) else np.nan,
                median=float(unit.median()) if len(unit) else np.nan, units_pos=int((unit > 0).sum()),
                units_neg=int((unit < 0).sum()), p=wilcoxon_p(unit.values), cohorts=len(coh),
                cohorts_pos=int((coh > 0).sum()), cells=len(d), p_cells=wilcoxon_p(d.values),
                nadeau_bengio="; ".join(f"{ds} {r['mean_diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] "
                                        f"p {r['p']:.3f}" for ds, r in nb.items()),
                nb=nb)
