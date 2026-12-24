"""Targeted contexts of SynCARE's Stage 2 (SynCARE_stage2.py settings tgt, tgtbag, rspbag).

The context is augmented only where a treatment was received by few patients of a subtype.  In each subtype the arm
with fewer real training patients is filled up to the size of the other arm, and only when it holds fewer than
`min_cell` real patients (a sparse arm); every other subtype and arm keeps exactly its real patients.  A sparse arm
is filled with the synthetic rows of that subtype and arm (generated under that arm), one disjoint slice per bagged
context (`slot`), or, with syn=None (the resampling control), with real patients of the arm drawn with replacement.
A subtype without real patients in an arm can only be filled by a generator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def subtype_keys(labels) -> np.ndarray:
    """Subtype labels as strings that match across sources: whole numbers (1, 1.0, "1") as "1",
    anything else as its text."""
    a = pd.Series(np.asarray(labels).ravel())
    num = pd.to_numeric(a, errors="coerce")
    if len(a) and num.notna().all() and np.allclose(num.to_numpy(float), np.round(num.to_numpy(float))):
        return num.round().astype(np.int64).astype(str).to_numpy()
    return a.astype(str).to_numpy()


def targeted_context(train: pd.DataFrame, syn, treatment: str, train_subtypes, syn_subtypes, min_cell: int,
                     slot: int = 0, seed=0, treated_value=1) -> tuple[pd.DataFrame, dict]:
    """Real training rows + rows for the sparse arm of each subtype (see the module docstring).

    syn            synthetic rows with the columns of `train` (generated under their own arm), or None
                   for the resampling control
    syn_subtypes   the subtype of every synthetic row (ignored when syn is None)
    slot           bagged context j: the j-th disjoint slice of each sparse cell's synthetic rows, in a
                   permutation fixed by `seed`; rows are reused (drawn with replacement) only when the
                   cell holds fewer than (slot + 1) x the rows needed
    Returns (context, info): context = the real rows, then the extra rows, with the columns of `train`;
    info: n_real, n_extra, n_generated, n_resampled, generated_share, n_reused, unfilled subtypes and,
    per subtype, the arm sizes, the sparse arm, the rows added and their source.
    """
    train = train.reset_index(drop=True)
    cols = list(train.columns)
    lab_tr = subtype_keys(train_subtypes)
    if len(lab_tr) != len(train):
        raise ValueError("one subtype label per training row is needed")
    w_tr = (train[treatment] == treated_value).to_numpy()
    if syn is not None:
        missing = [c for c in cols if c not in syn.columns]
        if missing:
            raise ValueError(f"the synthetic rows lack columns {missing}")
        syn = syn[cols].reset_index(drop=True)
        lab_syn = subtype_keys(syn_subtypes)
        if len(lab_syn) != len(syn):
            raise ValueError("one subtype label per synthetic row is needed")
        w_syn = (syn[treatment] == treated_value).to_numpy()
    seeds = [int(x) for x in np.atleast_1d(np.asarray(seed, dtype=np.int64))]
    parts, per, unfilled = [], {}, []
    n_gen = n_res = n_reused = 0
    for si, s in enumerate(sorted(set(lab_tr.tolist()))):
        in_s = lab_tr == s
        n_t, n_c = int((in_s & w_tr).sum()), int((in_s & ~w_tr).sum())
        sparse_arm = "treated" if n_t < n_c else ("control" if n_c < n_t else None)
        need = abs(n_t - n_c)
        rec = dict(n_treated=n_t, n_control=n_c, sparse_arm=sparse_arm, added=0, source="none")
        n_min = min(n_t, n_c)
        if sparse_arm is None or need == 0 or n_min >= int(min_cell):
            per[s] = rec                                   # balanced enough, or enough real patients: unchanged
            continue
        wv = sparse_arm == "treated"
        if syn is not None:
            idx = np.flatnonzero((lab_syn == s) & (w_syn == wv))
            if len(idx):
                perm = idx[np.random.default_rng(seeds + [si]).permutation(len(idx))]   # the same in every slot
                lo, hi = slot * need, (slot + 1) * need
                take = perm[lo:hi] if hi <= len(perm) else perm[lo:] if lo < len(perm) else perm[:0]
                short = need - len(take)
                if short > 0:                               # too few rows for disjoint slices: reuse
                    extra = np.random.default_rng(seeds + [si, 7, int(slot)]).choice(idx, size=short)
                    take = np.concatenate([take, extra])
                    n_reused += short
                parts.append(syn.iloc[take])
                n_gen += need
                rec.update(added=int(need), source="synthetic", synthetic_rows_available=int(len(idx)))
            else:
                unfilled.append(s)
                rec.update(source="unfilled: no synthetic row of this arm")
        else:
            pool = np.flatnonzero(in_s & (w_tr == wv))
            if len(pool):
                r2 = np.random.default_rng(seeds + [si, 11, int(slot)])
                parts.append(train.iloc[r2.choice(pool, size=need, replace=True)])
                n_res += need
                rec.update(added=int(need), source="real (resampled)")
            else:
                unfilled.append(s)
                rec.update(source="unfilled: no real patient of this arm")
        per[s] = rec
    context = pd.concat([train] + parts, ignore_index=True)
    n_extra = n_gen + n_res
    info = {"n_real": len(train), "n_extra": int(n_extra), "n_generated": int(n_gen), "n_resampled": int(n_res),
            "generated_share": float(n_gen / n_extra) if n_extra else np.nan, "n_reused": int(n_reused),
            "min_cell": int(min_cell), "slot": int(slot), "unfilled": unfilled, "subtypes": per}
    return context, info
