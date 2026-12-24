"""
Subtype layer of SynCARE Stage 1, fitted on the training split only.

  1. Covariates that define subtypes: every covariate except treatment-like,
     post-treatment or administrative columns listed in the dataset config
     (``snf_exclude``), min-max scaled to [0, 1] with the training range.
  2. Survival-informed screen (syncare.snf.cox_screen): univariate Cox p < 0.10,
     at least ``cox_min_keep`` covariates.
  3. Similarity Network Fusion over modules of correlated covariates
     (syncare.snf.snf_subtypes: 3 views, 20 neighbours, 20 iterations):
     K breast-cancer subtypes s (k-means on the spectral embedding) and the
     16-dimensional position z of every patient on the subtype manifold.

Treatment, time and event never enter the subtype input.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .snf import cox_screen, snf_subtypes


@dataclass
class SubtypeLayer:
    cols: list                      # covariates scaled for SNF (before the Cox screen)
    lo: np.ndarray
    hi: np.ndarray
    median: np.ndarray
    keep: np.ndarray                # indices into cols kept by the Cox screen
    labels: np.ndarray              # (n_train,) subtype of every training patient
    emb: np.ndarray                 # (n_train, d) position on the subtype manifold
    k_subtypes: int
    n_views: int
    snf_neighbours: int
    cox_p: np.ndarray = field(default=None)

    @property
    def kept_cols(self) -> list:
        return [self.cols[j] for j in self.keep]

    def transform(self, df: pd.DataFrame, kept_only: bool = True) -> np.ndarray:
        """Scale another table (e.g. synthetic patients) exactly as the training split."""
        X = df[self.cols].apply(pd.to_numeric, errors="coerce").astype(float).values
        X = np.where(np.isfinite(X), X, self.median[None, :])
        X = np.clip((X - self.lo) / (self.hi - self.lo), 0, 1)
        return X[:, self.keep] if kept_only else X

    def sizes(self) -> list:
        return np.bincount(self.labels, minlength=self.k_subtypes).tolist()


def fit_subtype_layer(df: pd.DataFrame, feat_cols, time_col: str, event_col: str,
                      snf_exclude=(), k_subtypes: int = 3, snf_k: int = 20, snf_t: int = 20,
                      snf_views: int = 3, emb_dim: int = 16, cox_cutoff: float = 0.10,
                      cox_min_keep: int = 20, seed: int = 0) -> SubtypeLayer:
    excl = set(snf_exclude or ())
    cols = [c for c in feat_cols if c not in excl]
    X = df[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    med = X.median().fillna(0.0)
    X = X.fillna(med)
    lo, hi = X.min().values, X.max().values
    vary = (hi - lo) > 1e-12
    cols = [c for c, v in zip(cols, vary) if v]
    lo, hi, med = lo[vary], hi[vary], med.values[vary]
    Xs = np.clip((X[cols].values - lo) / (hi - lo), 0, 1)

    time = df[time_col].values.astype(float)
    event = df[event_col].values.astype(float)
    keep, p = cox_screen(Xs, time, event, cutoff=cox_cutoff, min_keep=min(cox_min_keep, Xs.shape[1]))
    neighbours = int(min(snf_k, max(5, len(df) // 5)))
    res = snf_subtypes(Xs[:, keep], k_subtypes=k_subtypes, K=neighbours, t=snf_t,
                       n_views=snf_views, emb_dim=emb_dim, seed=seed)
    return SubtypeLayer(cols=cols, lo=lo, hi=hi, median=med, keep=np.asarray(keep),
                        labels=np.asarray(res["labels"], dtype=int),
                        emb=np.asarray(res["embedding"], dtype=float),
                        k_subtypes=k_subtypes, n_views=int(res["n_views"]),
                        snf_neighbours=neighbours, cox_p=np.asarray(p))


