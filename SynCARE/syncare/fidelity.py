"""Survival and distribution helpers of the fidelity metrics (syncare/receptor_fidelity.py)."""
from __future__ import annotations

import numpy as np


def kaplan_meier(time, event, grid) -> np.ndarray:
    """Kaplan-Meier survival evaluated on `grid` (right-continuous step function)."""
    time, event = np.asarray(time, float), np.asarray(event, float)
    ut = np.unique(time)
    at_risk = len(time) - np.searchsorted(np.sort(time), ut, side="left")
    deaths = np.array([event[time == u].sum() for u in ut])
    surv = np.cumprod(1.0 - deaths / np.maximum(at_risk, 1))
    idx = np.searchsorted(ut, np.asarray(grid, float), side="right") - 1
    return np.where(idx >= 0, surv[np.clip(idx, 0, None)], 1.0)


def mean_wasserstein(A: np.ndarray, B: np.ndarray) -> float:
    """Mean over columns of the 1-D Wasserstein distance between A and B."""
    from scipy.stats import wasserstein_distance
    return float(np.mean([wasserstein_distance(A[:, j], B[:, j]) for j in range(A.shape[1])]))


def _km_rmst_sorted(t, e, tau):
    """Kaplan-Meier RMST up to tau; t, e sorted by time with events before censorings."""
    n = len(t)
    if n == 0:
        return float("nan")
    s = np.cumprod(1.0 - e / (n - np.arange(n)))
    t0 = np.r_[0.0, t]
    s0 = np.r_[1.0, s]
    k = t0 < tau
    return float(np.sum(np.diff(np.r_[t0[k], tau]) * s0[k]))


def km_rmst(t, e, tau) -> float:
    """Kaplan-Meier RMST up to tau (exact step integral)."""
    t, e = np.asarray(t, float), np.asarray(e, float)
    o = np.lexsort((-e, t))
    return float(_km_rmst_sorted(t[o], e[o], tau))
