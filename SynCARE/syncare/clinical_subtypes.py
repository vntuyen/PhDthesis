"""
Clinical breast-cancer subtypes of the real patients: the subtypes SynCARE's Stage 1 is
conditioned on (syncare/receptor.py) and within which every recommendation is scored
(evaluate.py).

These are the published clinical / molecular subtypes of each cohort, read from columns
that are already in the saved split files (not the SNF clusters of syncare/subtypes.py).

Schemes (config.SUBTYPE_SCHEMES; SynCARE uses receptor)
-------------------------------------------------------
  receptor   main.  HR+/HER2-, HER2+ (any HR) and TNBC; HR+ = ER+ or PR+.
             GBSG2 has no HER2 measurement: HR+ / HR- only (ER or PR >= 20 fmol/mg).
             HR+/HER2+ and HR-/HER2+ are merged because HR-/HER2+ is too small to score on
             a test split (DUKE 24 patients, TCGA-BRCA 38 in the whole cohort).
  receptor4  the four IHC surrogate groups HR+/HER2-, HR+/HER2+, HR-/HER2+, TNBC (not GBSG2).
  pam50      METABRIC only: PAM50 + claudin-low (LumA, LumB, Her2, Basal, Normal,
             claudin-low; the 6 "NC" patients are left out).

Sources (checked against each cohort's public description, 1 Dec 2026)
-----------------------------------------------------------------------
  DUKE       Mol_Subtype of the Duke Breast Cancer MRI clinical table (Saha et al., BJC 2018):
             0 luminal-like (ER/PR+, HER2-), 1 ER/PR+ and HER2+, 2 HER2 (ER/PR-, HER2+),
             3 triple negative.  Matches the ER, PR and HER2 columns for all 281 patients.
  METABRIC   ER.Status, PR Status, HER2 Status (cBioPortal brca_metabric); PAM50 +
             claudin-low label-encoded in ASCII order of the cBioPortal labels:
             0 Basal 209, 1 Her2 224, 2 LumA 699, 3 LumB 475, 4 NC 6, 5 Normal 148,
             6 claudin-low 218 (counts as published; LumA/LumB are ER+, Basal mostly ER-).
  TCGA_BRCA  er_positive, pr_positive, her2_positive (clinical IHC / FISH).  No PAM50
             labels in the file and no patient IDs to merge them in.
  GBSG2      estrec, progrec in fmol/mg; positive at >= 20 fmol/mg (Sauerbrei et al.,
             BJC 1999, Table 1: ER 424 / 262, PR 417 / 269, reproduced exactly).
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

# ---- labels -------------------------------------------------------------------------------
HR_POS_HER2_NEG, HER2_POS, TNBC = "HR+/HER2-", "HER2+", "TNBC"
HR_POS_HER2_POS, HR_NEG_HER2_POS = "HR+/HER2+", "HR-/HER2+"
HR_POS, HR_NEG = "HR+", "HR-"
PAM50_LABELS = {0: "Basal", 1: "Her2", 2: "LumA", 3: "LumB", 4: "NC", 5: "Normal", 6: "claudin-low"}
PAM50_EXCLUDE = ("NC",)
DUKE_MOL = {0: HR_POS_HER2_NEG, 1: HR_POS_HER2_POS, 2: HR_NEG_HER2_POS, 3: TNBC}

# display order of every label (tables, figure)
ORDER = [HR_POS_HER2_NEG, HR_POS_HER2_POS, HR_NEG_HER2_POS, HER2_POS, TNBC, HR_POS, HR_NEG,
         "LumA", "LumB", "Her2", "Basal", "Normal", "claudin-low"]


def _norm(name):
    return re.sub(r"[^0-9a-z]", "", str(name).lower())


def find_col(df, name):
    """Column of `df` whose name matches `name` up to case, spaces, dots and underscores
    ("PR Status", "PR_Status" and "PR.Status" are the same column), or None."""
    want = _norm(name)
    for c in df.columns:
        if _norm(c) == want:
            return c
    return None


def _binary(df, name, ds):
    c = find_col(df, name)
    if c is None:
        raise KeyError(f"{ds}: column {name!r} not found (needed for the subtypes)")
    v = pd.to_numeric(df[c], errors="coerce")
    bad = v.notna() & ~v.isin([0, 1])
    if bad.any():
        raise ValueError(f"{ds}: column {c!r} is not 0/1 ({int(bad.sum())} other values)")
    return v


def _four_groups(er, pr, her2):
    """Four IHC surrogate groups from 0/1 receptor columns (NaN where a receptor is missing)."""
    hr = (er == 1) | (pr == 1)
    known = er.notna() & pr.notna() & her2.notna()
    out = np.select([hr & (her2 == 0), hr & (her2 == 1), ~hr & (her2 == 1)],
                    [HR_POS_HER2_NEG, HR_POS_HER2_POS, HR_NEG_HER2_POS], TNBC).astype(object)
    out[~known.values] = None
    return out


def _collapse_her2(four):
    return np.array([HER2_POS if x in (HR_POS_HER2_POS, HR_NEG_HER2_POS) else x for x in four], dtype=object)


def four_group_labels(ds, df, spec):
    """(n,) four-group labels of one dataset's rows, or None when the dataset has no HER2."""
    if "mol" in spec and find_col(df, spec["mol"]) is not None:
        c = find_col(df, spec["mol"])
        codes = pd.to_numeric(df[c], errors="coerce")
        lab = np.array([DUKE_MOL.get(int(x)) if np.isfinite(x) else None for x in codes], dtype=object)
        if all(k in spec for k in ("er", "pr", "her2")) and all(find_col(df, spec[k]) for k in ("er", "pr", "her2")):
            chk = _four_groups(_binary(df, spec["er"], ds), _binary(df, spec["pr"], ds), _binary(df, spec["her2"], ds))
            ok = np.array([a == b for a, b in zip(lab, chk) if a is not None and b is not None])
            if len(ok) and ok.mean() < 0.99:
                warnings.warn(f"{ds}: {spec['mol']} agrees with ER/PR/HER2 for only {100 * ok.mean():.1f}% "
                              f"of patients; check the coding in syncare/clinical_subtypes.py")
        return lab
    if all(k in spec for k in ("er", "pr", "her2")):
        return _four_groups(_binary(df, spec["er"], ds), _binary(df, spec["pr"], ds), _binary(df, spec["her2"], ds))
    return None


def hr_labels(ds, df, spec):
    """(n,) HR+ / HR- from receptor concentrations (fmol/mg) or from 0/1 ER and PR columns."""
    if "er_fmol" in spec:
        cut = float(spec.get("fmol_cutoff", 20.0))
        er = pd.to_numeric(df[find_col(df, spec["er_fmol"])], errors="coerce")
        pr = pd.to_numeric(df[find_col(df, spec["pr_fmol"])], errors="coerce")
        hr = (er >= cut) | (pr >= cut)
        known = er.notna() & pr.notna()
    else:
        er, pr = _binary(df, spec["er"], ds), _binary(df, spec["pr"], ds)
        hr = (er == 1) | (pr == 1)
        known = er.notna() & pr.notna()
    out = np.where(hr, HR_POS, HR_NEG).astype(object)
    out[~known.values] = None
    return out


def pam50_labels(ds, df, spec):
    c = find_col(df, spec["pam50"]) if "pam50" in spec else None
    if c is None:
        return None
    codes = pd.to_numeric(df[c], errors="coerce")
    lab = np.array([PAM50_LABELS.get(int(x)) if np.isfinite(x) else None for x in codes], dtype=object)
    lab[np.isin(lab, PAM50_EXCLUDE)] = None
    # the coding is checked against ER status when it is in the data: LumA / LumB are ER+
    if "er" in spec and find_col(df, spec["er"]) is not None:
        er = _binary(df, spec["er"], ds).values
        lum = np.isin(lab, ["LumA", "LumB"])
        if lum.sum() >= 20 and np.nanmean(er[lum]) < 0.9:
            warnings.warn(f"{ds}: only {100 * np.nanmean(er[lum]):.0f}% of the patients coded LumA/LumB are "
                          f"ER+; the PAM50 coding in syncare/clinical_subtypes.py may not match this file")
    return lab


def subtype_labels(ds, df, scheme, spec):
    """(n,) subtype label (str, or None = not in any subtype of the scheme) of every row of
    `df` (a saved train or test split of dataset `ds`), or None when the dataset has no
    labels for this scheme.  `spec`: config.SUBTYPE_SOURCES[ds]."""
    if spec is None:
        return None
    if scheme == "receptor":
        four = four_group_labels(ds, df, spec)
        return _collapse_her2(four) if four is not None else hr_labels(ds, df, spec)
    if scheme == "receptor4":
        return four_group_labels(ds, df, spec)
    if scheme == "pam50":
        return pam50_labels(ds, df, spec)
    raise ValueError(f"unknown subtype scheme {scheme!r}")


