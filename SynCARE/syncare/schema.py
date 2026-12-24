"""
Column schema: maps a SynCARE table (covariates, treatment, time, event) to
diffusion tokens in [-1, 1] and back.

Every covariate becomes one token, except nominal columns, which become one
+/-1 token per level ("analog bits", decoded by argmax).  Treatment, time and
event get one token each, in that order, after the covariates.

Column kinds (decided on the training split only)
  const       one value in training            -> no token, decoded as that value
  binary      two values                       -> one token, -1 / +1, decoded by sign
  nominal     listed in the dataset config     -> one token per level, argmax
  ordinal     integer, <= MAX_ORDINAL levels   -> one token, min-max, nearest level
  continuous  everything else                  -> one token, min-max (log1p first when
                                                  non-negative and skewness > LOG_SKEW),
                                                  rounded when integer-valued
  time        log1p then min-max; event and treatment: -1 / +1
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# token types (embedding ids in the denoiser)
TYPE_CONT, TYPE_DISC, TYPE_TRT, TYPE_TIME, TYPE_EVENT = 0, 1, 2, 3, 4
N_TYPES = 5

MAX_ORDINAL = 12
LOG_SKEW = 2.0


def _is_int(v: np.ndarray) -> bool:
    v = v[np.isfinite(v)]
    return len(v) > 0 and bool(np.allclose(v, np.round(v)))


class TabularSchema:
    """Fit on a training DataFrame; encode / decode token matrices."""

    def __init__(self, feat_cols, treatment_col, time_col, event_col,
                 nominal_cols=(), max_ordinal=MAX_ORDINAL, log_skew=LOG_SKEW):
        self.feat_cols = list(feat_cols)
        self.treatment_col = treatment_col
        self.time_col = time_col
        self.event_col = event_col
        self.nominal_cols = set(nominal_cols or ())
        self.max_ordinal = max_ordinal
        self.log_skew = log_skew

    # ------------------------------------------------------------------ fit --
    def fit(self, df: pd.DataFrame) -> "TabularSchema":
        self.cols = {}                   # column -> spec dict
        tokens = []                      # (column, level or None, type)
        for c in self.feat_cols:
            v = pd.to_numeric(df[c], errors="coerce").astype(float)
            med = float(v.median()) if v.notna().any() else 0.0
            x = v.fillna(med).values
            uniq = np.unique(x)
            spec = dict(median=med, lo=float(x.min()), hi=float(x.max()))
            if len(uniq) == 1:
                spec.update(kind="const", value=float(uniq[0]))
            elif c in self.nominal_cols and len(uniq) >= 3:
                spec.update(kind="nominal", levels=uniq.astype(float))
                for lev in uniq:
                    tokens.append((c, float(lev), TYPE_DISC))
            elif len(uniq) == 2:
                spec.update(kind="binary", levels=uniq.astype(float))
                tokens.append((c, None, TYPE_DISC))
            elif _is_int(x) and len(uniq) <= self.max_ordinal:
                spec.update(kind="ordinal", levels=uniq.astype(float))
                tokens.append((c, None, TYPE_CONT))
            else:
                log = bool(x.min() >= 0 and pd.Series(x).skew() > self.log_skew)
                f = np.log1p(x) if log else x
                spec.update(kind="continuous", log=log, flo=float(f.min()), fhi=float(f.max()),
                            integer=_is_int(x))
                tokens.append((c, None, TYPE_CONT))
            self.cols[c] = spec

        t = pd.to_numeric(df[self.time_col], errors="coerce").astype(float).values
        t = np.clip(t, 1e-6, None)
        lt = np.log1p(t)
        self.time_spec = dict(tmin=float(t.min()), tmax=float(t.max()),
                              lo=float(lt.min()), hi=float(lt.max()))
        self.n_cov_tokens = len(tokens)
        tokens += [(self.treatment_col, None, TYPE_TRT),
                   (self.time_col, None, TYPE_TIME),
                   (self.event_col, None, TYPE_EVENT)]
        self.tokens = tokens
        self.types = np.array([tt for _, _, tt in tokens], dtype=np.int64)
        self.cov_idx = np.arange(self.n_cov_tokens)
        self.trt_idx = self.n_cov_tokens
        self.time_idx = self.n_cov_tokens + 1
        self.event_idx = self.n_cov_tokens + 2
        # first token position of every tokenised covariate
        self._pos = {}
        for j, (c, lev, _) in enumerate(tokens[:self.n_cov_tokens]):
            self._pos.setdefault(c, []).append(j)
        return self

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    def describe(self) -> dict:
        kinds = {}
        for c, s in self.cols.items():
            kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        return dict(n_tokens=self.n_tokens, n_cov_tokens=self.n_cov_tokens, kinds=kinds)

    # --------------------------------------------------------------- encode --
    def _enc_col(self, c, x):
        s = self.cols[c]
        k = s["kind"]
        if k == "const":
            return []
        if k == "nominal":
            return [np.where(np.isclose(x, lev), 1.0, -1.0) for lev in s["levels"]]
        if k == "binary":
            return [np.where(x >= (s["levels"][0] + s["levels"][1]) / 2.0, 1.0, -1.0)]
        if k == "ordinal":
            span = max(s["hi"] - s["lo"], 1e-12)
            return [np.clip((x - s["lo"]) / span, 0, 1) * 2 - 1]
        f = np.log1p(np.clip(x, 0, None)) if s["log"] else x
        span = max(s["fhi"] - s["flo"], 1e-12)
        return [np.clip((f - s["flo"]) / span, 0, 1) * 2 - 1]

    def encode_covariates(self, df: pd.DataFrame) -> np.ndarray:
        """(n, n_cov_tokens) covariate tokens."""
        n = len(df)
        out = np.zeros((n, self.n_cov_tokens), dtype=np.float32)
        for c in self.feat_cols:
            if self.cols[c]["kind"] == "const":
                continue
            x = pd.to_numeric(df[c], errors="coerce").astype(float) \
                  .fillna(self.cols[c]["median"]).values
            for j, col in zip(self._pos[c], self._enc_col(c, x)):
                out[:, j] = col
        return out

    def encode_time(self, t) -> np.ndarray:
        s = self.time_spec
        lt = np.log1p(np.clip(np.asarray(t, float), 1e-6, None))
        return np.clip((lt - s["lo"]) / max(s["hi"] - s["lo"], 1e-12), 0, 1) * 2 - 1

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        """(n, n_tokens) token matrix: covariates, treatment, time, event."""
        X = np.zeros((len(df), self.n_tokens), dtype=np.float32)
        X[:, :self.n_cov_tokens] = self.encode_covariates(df)
        X[:, self.trt_idx] = np.where(df[self.treatment_col].values.astype(float) > 0.5, 1.0, -1.0)
        X[:, self.time_idx] = self.encode_time(df[self.time_col].values)
        X[:, self.event_idx] = np.where(df[self.event_col].values.astype(float) > 0.5, 1.0, -1.0)
        return X

    # --------------------------------------------------------------- decode --
    def decode_covariates(self, tok: np.ndarray) -> pd.DataFrame:
        tok = np.asarray(tok, float)
        n = tok.shape[0]
        out = {}
        for c in self.feat_cols:
            s = self.cols[c]
            k = s["kind"]
            if k == "const":
                out[c] = np.full(n, s["value"])
                continue
            pos = self._pos[c]
            if k == "nominal":
                out[c] = s["levels"][np.argmax(tok[:, pos], axis=1)]
            elif k == "binary":
                out[c] = np.where(tok[:, pos[0]] > 0, s["levels"][1], s["levels"][0])
            elif k == "ordinal":
                u = np.clip((tok[:, pos[0]] + 1) / 2, 0, 1)
                val = s["lo"] + u * (s["hi"] - s["lo"])
                lev = s["levels"]
                out[c] = lev[np.argmin(np.abs(val[:, None] - lev[None, :]), axis=1)]
            else:
                u = np.clip((tok[:, pos[0]] + 1) / 2, 0, 1)
                f = s["flo"] + u * (s["fhi"] - s["flo"])
                val = np.expm1(f) if s["log"] else f
                val = np.clip(val, s["lo"], s["hi"])
                out[c] = np.round(val) if s["integer"] else val
        return pd.DataFrame(out, columns=self.feat_cols)

    def decode_time(self, tok) -> np.ndarray:
        s = self.time_spec
        u = np.clip((np.asarray(tok, float) + 1) / 2, 0, 1)
        t = np.expm1(s["lo"] + u * (s["hi"] - s["lo"]))
        return np.clip(t, s["tmin"], s["tmax"])

    def decode(self, tok: np.ndarray) -> pd.DataFrame:
        df = self.decode_covariates(tok[:, :self.n_cov_tokens])
        df[self.treatment_col] = (tok[:, self.trt_idx] > 0).astype(int)
        df[self.time_col] = self.decode_time(tok[:, self.time_idx])
        df[self.event_col] = (tok[:, self.event_idx] > 0).astype(int)
        return df
