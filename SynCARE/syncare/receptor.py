"""
Receptor-defined breast-cancer subtypes as the subtypes of SynCARE Stage 1 (config.SYNCARE_HP,
subtype_source = "receptor").

The generator can also learn its subtypes by similarity network fusion (syncare/subtypes.py,
subtype_source = "snf"); SynCARE uses the three standard receptor-defined subtypes instead:

    code 0   HR+/HER2-   ER+ or PR+, HER2-
    code 1   HER2+       HER2+, any hormone receptor status (HR+/HER2+ and HR-/HER2+ merged: HR-/HER2+
                         alone has too few patients to score on a test split)
    code 2   TNBC        ER-, PR-, HER2-
    code 3   unknown     a receptor status missing (none in DUKE, METABRIC, TCGA-BRCA)

read from each cohort's receptor columns (config.SUBTYPE_SOURCES, syncare/clinical_subtypes.py; DUKE's
Mol_Subtype, which equals its ER, PR and HER2 columns for every patient).

ReceptorRule, fitted on the real training split:
  train_codes      the subtype code of every training patient (the cohort's published labels)
  codes(df)        the subtype code of every row of any table from its ER, PR and HER2 columns.  Every
                   synthetic table, SynCARE's and the baseline generators', is labelled by this one rule
  project(df, lab) rows whose receptor columns give another subtype than the intended one get the nearest
                   receptor pattern of the intended subtype (fewest receptors changed; among patterns at
                   the same distance, the one most frequent among the real training patients of that
                   subtype; only patterns seen there, when the subtype has any).  Columns that are a
                   function of the receptor pattern in the training split (config 'receptor_derived',
                   e.g. DUKE's Mol_Subtype, HR_HER2_STATUS, hormon_status) are then set from that
                   function, so every synthetic patient is a consistent patient of its subtype.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd

from .clinical_subtypes import (HER2_POS, HR_POS_HER2_NEG, TNBC, find_col, subtype_labels)

LEVELS = (HR_POS_HER2_NEG, HER2_POS, TNBC)          # codes 0, 1, 2
UNKNOWN = len(LEVELS)                               # code 3
LEVEL_NAMES = list(LEVELS) + ["unknown"]
PATTERNS = list(itertools.product((0, 1), repeat=3))   # (ER, PR, HER2)
DERIVED_PURITY = 0.99                                # a derived column must follow the pattern this often


def pattern_code(er, pr, her2):
    """Subtype code of one receptor pattern (0/1 each)."""
    if her2 == 1:
        return 1
    return 0 if (er == 1 or pr == 1) else 2


VALID = {c: [p for p in PATTERNS if pattern_code(*p) == c] for c in range(len(LEVELS))}


def code_of_label(lab):
    """Codes 0-3 from clinical_subtypes labels (strings; None = unknown)."""
    m = {k: i for i, k in enumerate(LEVELS)}
    return np.array([m.get(x, UNKNOWN) for x in lab], dtype=int)


def _receptor_frame(df, spec, ds=""):
    """(n, 3) ER, PR, HER2 as floats (NaN where missing or not 0/1)."""
    out = []
    for k in ("er", "pr", "her2"):
        c = find_col(df, spec[k]) if k in spec else None
        if c is None:
            raise KeyError(f"{ds}: receptor column {spec.get(k)!r} not found (config.SUBTYPE_SOURCES)")
        v = pd.to_numeric(df[c], errors="coerce").astype(float).values
        v = np.where(np.isin(v, (0.0, 1.0)), v, np.nan)
        out.append(v)
    return np.column_stack(out)


class ReceptorRule:
    """Receptor subtypes of one training split (see the module docstring)."""

    def __init__(self, ds, spec, derived=()):
        if spec is None or not all(k in spec for k in ("er", "pr", "her2")):
            raise ValueError(f"{ds}: receptor subtypes need ER, PR and HER2 columns (config.SUBTYPE_SOURCES)")
        self.ds = ds
        self.spec = dict(spec)
        self.derived_req = tuple(derived or ())

    # ------------------------------------------------------------------ fit --
    def fit(self, tr: pd.DataFrame) -> "ReceptorRule":
        self.cols = [find_col(tr, self.spec[k]) for k in ("er", "pr", "her2")]
        # the cohort's published labels (DUKE: Mol_Subtype, checked against ER/PR/HER2)
        self.train_codes = code_of_label(subtype_labels(self.ds, tr, "receptor", self.spec))
        R = _receptor_frame(tr, self.spec, self.ds)
        own = self._codes_from(R)
        known = (own != UNKNOWN) & (self.train_codes != UNKNOWN)
        self.agreement = float(np.mean(own[known] == self.train_codes[known])) if known.any() else float("nan")
        # pattern frequencies within each subtype (projection ties)
        self.freq = {c: {} for c in range(len(LEVELS))}
        ok = np.isfinite(R).all(axis=1)
        for row, c in zip(R[ok].astype(int), self.train_codes[ok]):
            if c in self.freq:
                p = tuple(int(x) for x in row)
                self.freq[c][p] = self.freq[c].get(p, 0) + 1
        self.n_levels = int(max(len(LEVELS), int(self.train_codes.max()) + 1)) if len(self.train_codes) else len(LEVELS)
        # derived columns: a function of the receptor pattern in the training split
        self.derived = {}
        self.derived_skipped = {}
        for name in self.derived_req:
            c = find_col(tr, name)
            if c is None or c in self.cols:
                continue
            v = pd.to_numeric(tr[c], errors="coerce").values.astype(float)
            m = ok & np.isfinite(v)
            if m.sum() == 0:
                continue
            table, hits = {}, 0
            for p in set(map(tuple, R[m].astype(int))):
                rows = m & (R == np.array(p)).all(axis=1)
                vals, cnt = np.unique(v[rows], return_counts=True)
                table[tuple(int(x) for x in p)] = float(vals[np.argmax(cnt)])
                hits += int(cnt.max())
            purity = hits / int(m.sum())
            if purity >= DERIVED_PURITY:
                self.derived[c] = table
            else:
                self.derived_skipped[c] = round(purity, 4)
                warnings.warn(f"{self.ds}: {c} follows the receptor pattern for only {100 * purity:.1f}% of the "
                              f"training patients; it is generated, not derived")
        return self

    # --------------------------------------------------------------- labels --
    @staticmethod
    def _codes_from(R):
        out = np.full(len(R), UNKNOWN, dtype=int)
        ok = np.isfinite(R).all(axis=1)
        er, pr, her2 = R[ok, 0], R[ok, 1], R[ok, 2]
        out[ok] = np.where(her2 == 1, 1, np.where((er == 1) | (pr == 1), 0, 2))
        return out

    def codes(self, df: pd.DataFrame) -> np.ndarray:
        """Subtype code of every row of `df` from its ER, PR and HER2 columns (values other than 0/1,
        e.g. an unrounded synthetic value, count as missing: code 3)."""
        R = _receptor_frame(df, self.spec, self.ds)
        return self._codes_from(R)

    def labels(self, df: pd.DataFrame) -> np.ndarray:
        """Subtype names (LEVEL_NAMES) of every row of `df`."""
        return np.array([LEVEL_NAMES[c] for c in self.codes(df)], dtype=object)

    def sizes(self, codes=None) -> list:
        c = self.train_codes if codes is None else np.asarray(codes, int)
        return np.bincount(c, minlength=self.n_levels).tolist()

    # ----------------------------------------------------------- projection --
    def _target(self, p, c):
        """Nearest receptor pattern of subtype c to pattern p (tuple of 0/1; NaN entries count as
        different from both values)."""
        seen = [q for q in VALID[c] if self.freq.get(c, {}).get(q, 0) > 0]
        cand = seen or VALID[c]

        def dist(q):
            return sum(1 for a, b in zip(p, q) if not (np.isfinite(a) and int(a) == b))
        return min(cand, key=lambda q: (dist(q), -self.freq.get(c, {}).get(q, 0), q))

    def _derived_value(self, table, p, c):
        if p in table:
            return table[p]
        # a pattern unseen in training: the nearest seen pattern of the same subtype
        seen = [q for q in table if pattern_code(*q) == c] or list(table)
        q = min(seen, key=lambda q: (sum(a != b for a, b in zip(p, q)), -self.freq.get(c, {}).get(q, 0), q))
        return table[q]

    @staticmethod
    def _put(out, c, v):
        """Write the float values v into column c, keeping an integer dtype when every value is whole."""
        dt = out[c].dtype
        if pd.api.types.is_integer_dtype(dt) and np.isfinite(v).all() and np.allclose(v, np.round(v)):
            out[c] = np.round(v).astype(dt)
        else:
            out[c] = v

    def project(self, df: pd.DataFrame, lab) -> tuple:
        """(table, share of rows changed).  Rows with intended code < 0 (no subtype) or 3 (unknown) are
        left as they are."""
        out = df.copy()
        lab = np.asarray(lab, int)
        R = _receptor_frame(out, self.spec, self.ds)
        cur = self._codes_from(R)
        bad = (cur != lab) & (lab >= 0) & (lab < len(LEVELS))
        if bad.any():
            for i in np.where(bad)[0]:
                R[i] = self._target(tuple(R[i]), int(lab[i]))
            for j, c in enumerate(self.cols):
                old = pd.to_numeric(out[c], errors="coerce").values.astype(float)
                self._put(out, c, np.where(bad & np.isfinite(R[:, j]), R[:, j], old))
        if self.derived:
            ok = np.isfinite(R).all(axis=1) & (lab >= 0) & (lab < len(LEVELS))
            for c, table in self.derived.items():
                v = pd.to_numeric(out[c], errors="coerce").values.astype(float)
                for i in np.where(ok)[0]:
                    v[i] = self._derived_value(table, tuple(int(x) for x in R[i]), int(lab[i]))
                self._put(out, c, v)
        return out, float(bad.mean()) if len(bad) else 0.0

    def describe(self) -> dict:
        return dict(levels=LEVEL_NAMES[:self.n_levels], sizes=self.sizes(), columns=self.cols,
                    agreement_with_published=self.agreement,
                    derived=sorted(self.derived), derived_skipped=self.derived_skipped,
                    patterns={LEVEL_NAMES[c]: {"".join(map(str, p)): n for p, n in sorted(f.items())}
                              for c, f in self.freq.items()})


def fit_receptor_rule(tr: pd.DataFrame, ds: str, spec: dict, derived=()) -> ReceptorRule:
    return ReceptorRule(ds, spec, derived).fit(tr)
