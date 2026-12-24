"""
=============================================================================
report.py  —  SynCARE  |  the tables, figures and numbers (CPU, seconds; saved results only)
=============================================================================
Reads evaluate.py's per-split results ({OUT_EVAL}/fidelity.csv, cells.csv, tests.csv, km.csv, design.csv,
sizes.csv) and writes into {OUT_REP}/ (report_io.py: every table as .csv, every figure as .pdf + .png + the data it
plots as .csv; INDEX.md says what each file and its columns are):

  syncare_table_cohorts      patients, treated patients and events per subtype; training and test splits; sparse
                             arms
  syncare_table_fidelity     SynCARE vs the 8 generators within the receptor subtypes; A1-A3; real reference
                             (syncare_fidelity_tests.csv: the tests behind it)
  syncare_table_rec          scenario A: every recommender (RMST difference, gain over random advice, share
                             advised)
  syncare_table_rec_cohorts  scenario A: SynCARE, TabSurv and Treat none per cohort and subtype
  syncare_table_hypotheses   H1 and H2 in scenarios A and B
  syncare_table_ablation     ablations of SynCARE (scenario A, subtypes with a sparse arm)
  syncare_table_scarcity     scenario B
  syncare_fig_fidelity, syncare_fig_rec, syncare_fig_hypotheses, syncare_fig_margin, syncare_fig_km
  syncare_numbers.csv        every number quoted in the text (key, value)
  syncare_summary.md         the results in brief and a check of the claims of the text
=============================================================================
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

from config import (OUT_EVAL, OUT_REP, COHORTS_A, COHORTS_B, BASELINE_GENERATORS, REC_METHODS, DATASET_LABEL,
                    SUBTYPE_ORDER, HYPOTHESES, PROPOSED, ALPHA, N_SPLITS, NULL_DRAWS, TA_MIN_CELL, TA_BAGS,
                    MARGIN_PCT, SPLIT_BASE_SEED, TREATED_TEST)
from report_io import write_table, write_figure, write_csv, write_text, write_index

SUB_KEY = {"HR+/HER2-": "HRpos", "HER2+": "HERtwo", "TNBC": "TNBC"}
DS_KEY = {"DUKE": "DUKE", "METABRIC": "METABRIC", "TCGA_BRCA": "TCGA", "METABRIC_sc5": "scfive",
          "METABRIC_sc10": "scten"}
GEN_LABEL = {"GaussianCopula": "Gaussian copula", "CTGAN": "CTGAN", "TVAE": "TVAE", "CTABGANPlus": "CTAB-GAN+",
             "TabDDPM": "TabDDPM", "SurvivalGAN": "SurvivalGAN", "SurvivalCTGAN": "SurvivalCTGAN", "SurVAE": "SurVAE"}
METHOD_LABEL = {"LR_Joint": "LR (joint)", "CoxPH_Joint": "Cox PH (joint)", "XGBoost_Joint": "XGBoost (joint)",
                "S_Learner": "S-learner", "T_Learner_GB": "T-learner", "X_Learner": "X-learner",
                "DR_Learner": "DR-learner", "R_Learner": "R-learner", "TARNet": "TARNet", "DragonNet": "DragonNet",
                "CausalForest": "Causal forest", "BITES": "BITES", "CUTs": "CUTs", "EP_Learner": "EP-learner"}
LABEL = {PROPOSED: "SynCARE (proposed)",
         "real|gt0": "TabSurv, real split", "real|gt2": "TabSurv, real split, 2% margin",
         "none|const": "Treat none", "all|const": "Treat all",
         "modeR|gt2": "Diffusion outcomes (no Cox outcome model)",
         "modeF|gt2": "Observational sampler instead of the target trial",
         "syncare|gt0": "No margin (benefit > 0)", "syncare|gt1": "Margin 1%", "syncare|gt5": "Margin 5%",
         "one|gt2": "One context instead of five",
         "every|gt2": "Every arm augmented (real + 5x)",
         "resample|gt2": "Sparse arms filled by resampling",
         "full|gt0": "TabSurv, whole training split", "full|gt2": "TabSurv, whole split, 2% margin",
         **{f"gen:{g}|gt2": f"TabSurv + {GEN_LABEL[g]}" for g in BASELINE_GENERATORS},
         **{f"method:{m}|own": METHOD_LABEL[m] for m in REC_METHODS}}
CODES = ("Recommenders (policy; a and b in the hypotheses) are coded context|rule. Context: syncare, SynCARE's "
         "targeted context; real, the real training split; full, the whole training split (scenario B, before the "
         "treated patients were removed); gen:X, the same targeted context filled by baseline generator X; modeR, "
         "modeF, one, every and resample, the ablations; method:X, method X of the 14; none and all, Treat none "
         "and Treat all. Rule: gtK, advice when the predicted gain in RMST exceeds K% of tau (gt2, SynCARE's "
         "margin; gt0, a predicted benefit); own, the method's own rule (its predicted benefit > 0); const, the "
         "same advice for every patient. The label column names each recommender as the text does.")
ABLATIONS = ["modeR|gt2", "modeF|gt2", "syncare|gt0", "one|gt2", "every|gt2", "resample|gt2"]
FMET = [("prop_tv", "Subtype mix", 3), ("cov", "Covariates", 3), ("surv", "Survival", 3),
        ("trt", "Treated share", 3), ("armsurv", "Survival by arm", 3), ("effect", "Arm contrast", 1)]
FROWS = ["SynCARE"] + list(BASELINE_GENERATORS)
FABL = {"A1": "A1: target-trial sampler", "A2": "A2: no subtype conditioning", "A3": "A3: no post-processing"}
FLABEL = {"SynCARE": "SynCARE (proposed)", **GEN_LABEL, **FABL, "Real": "Real held-out patients"}
INK, BLUE, ORANGE, GREY, LIGHT = "#222222", "#0072B2", "#D55E00", "#7F7F7F", "#BBBBBB"
DS_COLOR = {"DUKE": "#0072B2", "TCGA_BRCA": "#D55E00", "METABRIC": "#009E73", "METABRIC_sc5": "#56B4E9",
            "METABRIC_sc10": "#E69F00"}


# =============================================================================
#  formatting
# =============================================================================
def f(v, d=1, sign=False):
    """A number for the text ('n/a' when missing; never '-0.0')."""
    if v is None or not np.isfinite(v):
        return "n/a"
    if round(abs(v), d) == 0:
        v = 0.0
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def fp_text(p):
    """A p value for the text: 3 decimals, 4 below 0.01, scientific notation below 0.0001."""
    if p is None or not np.isfinite(p):
        return "n/a"
    if p >= 0.01:
        return f"{p:.3f}"
    if p >= 0.0001:
        return f"{p:.4f}"
    return f"{p:.0e}"


# =============================================================================
#  inputs
# =============================================================================
def load(name):
    p = os.path.join(OUT_EVAL, name)
    return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 1 else pd.DataFrame()


def cohort_means(cells):
    """Policy x dataset x subtype: means over splits; sparse = the subtype had a sparse arm in some split."""
    x = cells[cells["subtype"] != "All"]
    return x.groupby(["scenario", "policy", "dataset", "subtype"]).agg(
        drmst=("drmst", "mean"), excess=("excess", "mean"), share=("share", "mean"), n=("n", "mean"),
        n_treated=("n_treated", "mean"), splits=("drmst", "count"), sparse=("sparse", "max")).reset_index()


def policy_summary(coh, policies):
    """One row per policy: means over the cohorts (all; those with a sparse arm)."""
    out = []
    for p in policies:
        g = coh[coh["policy"] == p]
        if not len(g):
            continue
        sp = g[g["sparse"].astype(bool)]
        out.append(dict(policy=p, label=LABEL.get(p, p), cohorts=int(g["drmst"].notna().sum()),
                        drmst=g["drmst"].mean(), drmst_sparse=sp["drmst"].mean() if len(sp) else np.nan,
                        excess=g["excess"].mean(), excess_sparse=sp["excess"].mean() if len(sp) else np.nan,
                        share=100 * g["share"].mean(), share_sparse=100 * sp["share"].mean() if len(sp) else np.nan,
                        cohorts_pos=int((g["drmst"] > 0).sum()), sparse_cohorts=int(len(sp))))
    return pd.DataFrame(out).set_index("policy") if out else pd.DataFrame()


def test_row(T, name, metric=None, scenario=None):
    if not len(T):
        return None
    x = T[T["name"] == name]
    if metric:
        x = x[x["metric"] == metric]
    if scenario:
        x = x[x["scenario"] == scenario]
    return x.iloc[0].to_dict() if len(x) else None


# =============================================================================
#  tables
# =============================================================================
def _count(v):
    """A count as an integer (the same in every split), else the mean as it is."""
    return int(round(v)) if np.isfinite(v) and abs(v - round(v)) < 1e-9 else v


def cohort_table(D, N):
    """Patients and treated patients per receptor subtype (scenario A)."""
    rows = []
    for ds in COHORTS_A:
        d = D[D["dataset"] == ds]
        if not len(d):
            continue
        for s in SUBTYPE_ORDER:
            x = d[d["subtype"] == s]
            if not len(x):
                continue
            n = float((x["n_train"] + x["n_test"]).mean())
            trt = float((x["n_train_treated"] + x["n_test_treated"]).mean())
            r = dict(dataset=ds, subtype=s, n=_count(n), treated=_count(trt), n_train=x["n_train"].mean(),
                     n_train_treated=x["n_train_treated"].mean(), n_test=x["n_test"].mean(),
                     n_test_treated=x["n_test_treated"].mean(), n_test_treated_events=x["n_test_treated_events"].mean(),
                     sparse_splits=int(x["sparse"].astype(bool).sum()), splits=len(x))
            rows.append(r)
            k = f"coh.{DS_KEY[ds]}.{SUB_KEY[s]}"
            N.update({f"{k}.n": f"{n:,.0f}", f"{k}.trt": f"{trt:.0f}", f"{k}.trtr": f(r['n_train_treated'], 1),
                      f"{k}.trte": f(r['n_test_treated'], 1), f"{k}.trtev": f(r['n_test_treated_events'], 1),
                      f"{k}.sparse": f"{r['sparse_splits']}"})
        tot = d.groupby("split_idx")[["n_train", "n_test", "n_train_treated", "n_test_treated"]].sum().mean()
        N.update({f"coh.{DS_KEY[ds]}.n": f"{tot['n_train'] + tot['n_test']:,.0f}",
                  f"coh.{DS_KEY[ds]}.train": f"{tot['n_train']:.0f}", f"coh.{DS_KEY[ds]}.test": f"{tot['n_test']:.0f}",
                  f"coh.{DS_KEY[ds]}.trt": f"{tot['n_train_treated'] + tot['n_test_treated']:.0f}",
                  f"coh.{DS_KEY[ds]}.trtpct": f(100 * (tot['n_train_treated'] + tot['n_test_treated'])
                                                / (tot['n_train'] + tot['n_test']), 1),
                  f"coh.{DS_KEY[ds]}.trtr": f(tot['n_train_treated'], 1),
                  f"coh.{DS_KEY[ds]}.trtpct.train": f(100 * tot['n_train_treated'] / tot['n_train'], 1),
                  f"coh.{DS_KEY[ds]}.trtpct.test": f(100 * tot['n_test_treated'] / tot['n_test'], 1)})
    R = pd.DataFrame(rows)
    if len(R):
        sp = R[R["sparse_splits"] > 0]
        N["coh.sparse.n"] = str(len(sp))
        N["coh.sparse.all"] = str(int((R["sparse_splits"] == R["splits"]).sum()))
        N["coh.cohorts.n"] = str(len(R))
    for ds in COHORTS_B:
        d = D[D["dataset"] == ds]
        if len(d):
            N[f"coh.{DS_KEY[ds]}.train"] = f"{d.groupby('split_idx')['n_train'].sum().mean():.0f}"
            N[f"coh.{DS_KEY[ds]}.trtr"] = f(d.groupby('split_idx')['n_train_treated'].sum().mean(), 1)
    note = ("Columns: n and treated, the cohort's patients and treated patients; n_train, n_test, their treated "
            "patients and the test split's treated patients with an event, means over the splits; sparse_splits of "
            f"splits: splits in which the subtype's smaller arm held fewer than {TA_MIN_CELL} real training patients.")
    return R, note


def fid_cells(F, metric):
    """Index (dataset, split, subtype), columns = rows of the table; only cells the real training split can score."""
    if metric == "prop_tv":
        x = F[F["subtype"] == "All"]
    else:
        x = F[F["subtype"].isin(SUBTYPE_ORDER)].copy()
        ok = pd.to_numeric(x["n_real"], errors="coerce") >= 5
        if metric == "armsurv":
            ok &= pd.to_numeric(x["n_arms_scored"], errors="coerce") >= 1
        if metric == "effect":
            ok &= pd.to_numeric(x["n_arms_scored"], errors="coerce") >= 2
        x = x[ok]
    if x.empty:
        return pd.DataFrame()
    return x.drop_duplicates(["dataset", "split_idx", "subtype", "row"], keep="last") \
            .set_index(["dataset", "split_idx", "subtype", "row"])[metric].unstack("row")


def fidelity(F, N):
    from syncare.scoring import wilcoxon_p, holm
    rows = [r for r in FROWS + list(FABL) + ["Real"] if r in set(F["row"])]
    gens = [r for r in FROWS if r in rows]
    mean = pd.DataFrame(index=rows, columns=[m for m, *_ in FMET], dtype=float)
    fails = pd.DataFrame(0, index=rows, columns=[m for m, *_ in FMET])
    ranks, tests = {}, []
    for m, *_ in FMET:
        c = fid_cells(F, m)
        if c.empty:
            continue
        for r in rows:
            if r in c:
                mean.loc[r, m] = float(c[r].mean())
                fails.loc[r, m] = int(c[r].isna().sum())
        g_in = [g for g in gens if g in c]
        # ties are ties: values equal to 12 decimals (they can differ in the 17th digit, depending on how a
        # library parses the stored text) share their rank; an empty cell ranks last
        filled = c[g_in].round(12).fillna(1e300)
        ranks[m] = filled.rank(axis=1, method="average").mean()
        for fam, others in (("generators", [g for g in g_in if g != "SynCARE"]), ("ablations", list(FABL))):
            block = []
            for o in others:
                if o not in c or "SynCARE" not in c:
                    continue
                d = (c[o] - c["SynCARE"]).dropna()            # > 0: SynCARE closer
                unit = d.groupby(level=[0, 1]).mean()
                block.append(dict(metric=m, family=fam, row=o, diff=float(d.mean()) if len(d) else np.nan,
                                  wins=int((d > 1e-12).sum()), losses=int((d < -1e-12).sum()),
                                  p=wilcoxon_p(unit.values)))
            for b, q in zip(block, holm([b["p"] for b in block])):
                b["p_holm"] = q
            tests += block
    rank = pd.DataFrame(ranks).mean(axis=1)
    T = pd.DataFrame(tests)
    data = []
    best = {m: mean.loc[gens, m].astype(float).idxmin() for m, *_ in FMET if mean.loc[gens, m].notna().any()}
    for block in (gens, [a for a in FABL if a in rows], ["Real"] if "Real" in rows else []):
        for r in block:
            row = dict(row=r, label=FLABEL.get(r, r))
            for m, *_ in FMET:
                row[m] = mean.loc[r, m]
                row[f"{m}_failed_cells"] = int(fails.loc[r, m])
            row["mean_rank"] = rank.get(r, np.nan) if r in gens else np.nan
            data.append(row)
    note = ("Columns: distances of the synthetic patients from the real training split within the receptor subtypes, "
            "lower is better (means over cohort x split x subtype cells; prop_tv, the subtype mix, over cohort x "
            "split); *_failed_cells: cells the generator left empty; mean_rank: over the six metrics, among SynCARE "
            "and the generators. The tests against SynCARE (two-sided Wilcoxon over cohort x split units, Holm within "
            "the generators or the ablations) are in syncare_fidelity_tests.csv.")
    # numbers
    order = rank[gens].sort_values()
    N["fid.rank.syn"] = f(rank.get("SynCARE", np.nan), 2)
    N["fid.rank.pos"] = str(int(list(order.index).index("SynCARE") + 1)) if "SynCARE" in order else "n/a"
    nxt = [g for g in order.index if g != "SynCARE"]
    N["fid.rank.nextname"] = GEN_LABEL.get(nxt[0], nxt[0]) if nxt else "n/a"
    N["fid.rank.next"] = f(order[nxt[0]], 2) if nxt else "n/a"
    N["fid.first.n"] = str(sum(best.get(m) == "SynCARE" for m, *_ in FMET))
    N["fid.metrics.n"] = str(len(FMET))
    for m, _, dg in FMET:
        oth = mean.loc[[g for g in gens if g != "SynCARE"], m].astype(float)
        b = oth.idxmin() if oth.notna().any() else None
        N[f"fid.{m}.syn"] = f(mean.loc["SynCARE", m], dg) if "SynCARE" in mean.index else "n/a"
        N[f"fid.{m}.best"] = GEN_LABEL.get(b, b) if b else "n/a"
        N[f"fid.{m}.bestval"] = f(oth[b], dg) if b else "n/a"
        N[f"fid.{m}.ref"] = f(mean.loc["Real", m], dg) if "Real" in mean.index else "n/a"
        for a in FABL:
            N[f"fid.{m}.{a}"] = f(mean.loc[a, m], dg) if a in mean.index else "n/a"
        sig = T[(T["metric"] == m) & (T["family"] == "generators")] if len(T) else pd.DataFrame()
        N[f"fid.{m}.sig.n"] = str(int(((sig["p_holm"] < ALPHA) & (sig["diff"] > 0)).sum())) if len(sig) else "0"
    N["fid.gens.n"] = str(len(gens) - 1)
    agree = F[(F["subtype"] == "All") & (F["row"] == "SynCARE")]
    if "intended_agree" in agree and agree["intended_agree"].notna().any():
        N["fid.intended.min"] = f(100 * agree["intended_agree"].min(), 1)
    return pd.DataFrame(data), note, mean, T, rank


def rec_table(S, T, N):
    """Scenario A: every recommender, and where SynCARE was significantly better (Holm within the family)."""
    order = ([PROPOSED, "real|gt0", "real|gt2"] + [f"gen:{g}|gt2" for g in BASELINE_GENERATORS]
             + [f"method:{m}|own" for m in REC_METHODS] + ["all|const", "none|const"])

    def sig(p, metric):
        r = test_row(T, f"{PROPOSED} vs {p}", metric, "A")
        return bool(r and np.isfinite(r["p_holm"]) and r["p_holm"] < ALPHA and r["mean"] > 0)

    data = []
    for p in [p for p in order if p in S.index]:
        r = S.loc[p]
        const = p.endswith("|const")
        data.append(dict(policy=p, label=LABEL.get(p, p), **{k: r[k] for k in
                    ("drmst", "drmst_sparse", "excess", "excess_sparse", "share", "share_sparse", "cohorts_pos")},
                    sig_drmst=sig(p, "drmst") if p != PROPOSED else np.nan,
                    sig_excess=sig(p, "excess") if p != PROPOSED and not const else np.nan))
    note = ("Columns: means over the subtype cohorts of the means over the splits, over all nine cohorts or (_sparse) "
            "the six with a sparse arm, in DUKE and TCGA-BRCA; drmst: RMST difference, matched minus unmatched "
            "patients, and excess: gain over random advice to as many patients, both in % of tau; share: % of "
            "patients advised; cohorts_pos: cohorts with a positive RMST difference; sig_drmst, sig_excess: SynCARE "
            "significantly higher (two-sided Wilcoxon over cohort x split units of the sparse cohorts, Holm within "
            "the family: the generators, the methods, the other rules).")
    return pd.DataFrame(data), note


def rec_cohort_table(coh, N):
    pols = [PROPOSED, "real|gt0", "none|const"]
    data = []
    c = coh[coh["scenario"] == "A"]
    for ds in COHORTS_A:
        for s in SUBTYPE_ORDER:
            x = c[(c["dataset"] == ds) & (c["subtype"] == s)].set_index("policy")
            if not len(x) or PROPOSED not in x.index:
                continue
            g = lambda p, k: float(x.loc[p, k]) if p in x.index else np.nan          # noqa: E731
            row = dict(dataset=ds, subtype=s, sparse=bool(x["sparse"].max()))
            for p in pols:
                for k in ("drmst", "excess", "share"):
                    row[f"{p}:{k}"] = 100 * g(p, k) if k == "share" else g(p, k)
                    short = {PROPOSED: "syn", "real|gt0": "ts", "none|const": "none"}[p]
                    N[f"rec.coh.{DS_KEY[ds]}.{SUB_KEY[s]}.{short}.{k}"] = f(100 * g(p, k), 0) if k == "share" else f(g(p, k))
            data.append(row)
    note = ("Columns, means over the splits for SynCARE (syncare|gt2), TabSurv on the real split (real|gt0) and Treat "
            "none (none|const): drmst and excess in % of tau, share in % of patients advised; sparse: the subtype had "
            "a sparse arm in some split (without one, the targeted context is the real split, so SynCARE and TabSurv "
            "differ only by the margin).")
    return pd.DataFrame(data), note


def nb_exact(cells, sizes, sc, h):
    """Nadeau-Bengio mean, interval and p per cohort of one hypothesis, unrounded.  tests.csv holds them only as
    rounded text, and rounding that text again can move the last digit."""
    from syncare.scoring import paired, nadeau_bengio
    _, unit, _ = paired(cells[cells["scenario"] == sc], h["a"], h["b"], h["metric"], True)
    out = {}
    for ds, u in unit.groupby(level="dataset"):
        sz = sizes[sizes["dataset"] == ds]
        out[ds] = nadeau_bengio(u.values, float(sz["n_train"].mean()), float(sz["n_test"].mean()), ALPHA, ndigits=None)
    return out


def hypothesis_table(T, N, cells, sizes):
    data = []
    for sc in ("A", "B"):
        for h in HYPOTHESES:
            r = test_row(T, h["name"], scenario=sc)
            if r is None:
                continue
            ex = nb_exact(cells, sizes, sc, h)
            k = f"hyp.{sc}.{h['name']}"
            N.update({f"{k}.mean": f(r["mean"], 2, True), f"{k}.median": f(r["median"], 2, True),
                      f"{k}.pos": str(int(r["units_pos"])), f"{k}.neg": str(int(r["units_neg"])),
                      f"{k}.units": str(int(r["units"])), f"{k}.p": fp_text(r["p"]), f"{k}.pholm": fp_text(r["p_holm"]),
                      f"{k}.cohpos": str(int(r["cohorts_pos"])), f"{k}.coh": str(int(r["cohorts"])),
                      f"{k}.sig": "yes" if r["significant"] else "no"})
            for part in str(r["nadeau_bengio"]).split("; "):
                m = re.match(r"(\S+) ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\] p ([0-9.]+)", part)
                if m:
                    e = _nb_checked(m, ex)
                    dk = DS_KEY.get(m.group(1), m.group(1))
                    N.update({f"{k}.nb.{dk}.mean": f(e["mean_diff"], 2, True),
                              f"{k}.nb.{dk}.lo": f(e["ci_lo"], 1, True),
                              f"{k}.nb.{dk}.hi": f(e["ci_hi"], 1, True), f"{k}.nb.{dk}.p": f"{e['p']:.3f}"})
            data.append(dict(scenario=sc, **{kk: r[kk] for kk in ("name", "metric", "a", "b", "units", "mean", "median",
                                                                  "units_pos", "units_neg", "p", "p_holm",
                                                                  "significant", "cohorts_pos", "cohorts",
                                                                  "nadeau_bengio")}))
    sig = {(d["scenario"], d["name"]): d["significant"] for d in data}
    N["hyp.A.verdict"] = "confirmed" if sig.get(("A", "H1")) and sig.get(("A", "H2")) else "not confirmed"
    N["hyp.B.verdict"] = "confirmed" if sig.get(("B", "H1")) and sig.get(("B", "H2")) else "not confirmed"
    note = ("Rows: H1, SynCARE (a) minus TabSurv on the real split with its own rule (b), RMST difference; H2, "
            "SynCARE minus TabSurv on the real split with the same 2% margin, gain over random advice; in % of tau. "
            "Columns: units, cohort x split, each the mean paired difference over its subtypes with a sparse arm; mean "
            "and median over the units; units_pos, units_neg: units with a positive or negative difference; p: "
            "two-sided Wilcoxon signed-rank over the units; p_holm: Holm over H1 and H2 within each scenario; "
            "cohorts_pos of cohorts: subtypes with a sparse arm (cohort x subtype) whose mean difference over the "
            "splits is positive; nadeau_bengio: per cohort, the mean difference, its 95% interval and p, corrected "
            "for the patients that repeated splits share.")
    return pd.DataFrame(data), note


def _nb_checked(m, ex):
    """The unrounded values of one cohort's interval, checked against tests.csv's text (rounded twice, to four decimals
    and then to the text's two or three, so up to 0.00505 or 0.00055 apart)."""
    e = ex.get(m.group(1))
    if e is None:
        raise ValueError(f"Nadeau-Bengio: no unrounded values for {m.group(1)}")
    for v, j, tol in ((e["mean_diff"], 2, 0.0051), (e["ci_lo"], 3, 0.0051), (e["ci_hi"], 4, 0.0051), (e["p"], 5, 0.00056)):
        if abs(v - float(m.group(j))) > tol:
            raise ValueError(f"Nadeau-Bengio {m.group(1)}: {v} does not match tests.csv ({m.group(0)})")
    return e


def ablation_table(S, T, N):
    data = []
    for p in [PROPOSED] + ABLATIONS:
        if p not in S.index:
            continue
        r = S.loc[p]
        td, te_ = test_row(T, f"{PROPOSED} vs {p}", "drmst", "A"), test_row(T, f"{PROPOSED} vs {p}", "excess", "A")
        # differences reported as variant minus SynCARE (the tests are SynCARE minus the variant)
        dd = -td["mean"] if td else np.nan
        de = -te_["mean"] if te_ else np.nan
        key = {"modeR|gt2": "modeR", "modeF|gt2": "modeF", "syncare|gt0": "nomargin", "one|gt2": "one",
               "every|gt2": "every", "resample|gt2": "resample"}.get(p, "syn")
        N.update({f"abl.{key}.drmst": f(r["drmst_sparse"]), f"abl.{key}.excess": f(r["excess_sparse"]),
                  f"abl.{key}.share": f(r["share_sparse"], 0)})
        if td:
            N.update({f"abl.{key}.ddiff": f(dd, 2, True), f"abl.{key}.dp": fp_text(td["p_holm"]),
                      f"abl.{key}.ediff": f(de, 2, True), f"abl.{key}.ep": fp_text(te_["p_holm"]) if te_ else "n/a",
                      f"abl.{key}.dpraw": fp_text(td["p"]), f"abl.{key}.epraw": fp_text(te_["p"]) if te_ else "n/a"})
        data.append(dict(policy=p, label=LABEL.get(p, p), drmst=r["drmst_sparse"], excess=r["excess_sparse"],
                         share=r["share_sparse"], drmst_diff=dd, drmst_p_holm=td["p_holm"] if td else np.nan,
                         excess_diff=de, excess_p_holm=te_["p_holm"] if te_ else np.nan))
    if len(T) and "family" in T:
        N["abl.family.n"] = str(int(((T["family"] == "ablations") & (T["metric"] == "drmst")
                                     & (T["scenario"] == "A")).sum()))
    note = ("Columns: drmst and excess in % of tau, share in % of patients advised; drmst_diff and excess_diff: the "
            "variant minus SynCARE over cohort x split units; *_p_holm: two-sided Wilcoxon, Holm within the "
            "ablations. Each variant changes one component of SynCARE.")
    return pd.DataFrame(data), note


def scarcity_table(coh, T, N):
    pols = [PROPOSED, "real|gt0", "real|gt2", "full|gt0", "full|gt2", "none|const", "modeF|gt2", "modeR|gt2"]
    c = coh[coh["scenario"] == "B"]
    dsets = [d for d in COHORTS_B if d in set(c["dataset"])]
    data = []
    for p in pols:
        row = dict(policy=p, label=LABEL.get(p, p))
        for d in dsets:
            g = c[(c["dataset"] == d) & (c["policy"] == p)]
            dr, ex, sh = g["drmst"].mean(), g["excess"].mean(), 100 * g["share"].mean()
            row.update({f"{d}:drmst": dr, f"{d}:excess": ex, f"{d}:share": sh})
            k = {PROPOSED: "syn", "real|gt0": "ts", "real|gt2": "tstwo", "full|gt0": "full", "full|gt2": "fulltwo",
                 "none|const": "none", "modeF|gt2": "modeF", "modeR|gt2": "modeR"}[p]
            N.update({f"scar.{DS_KEY[d]}.{k}.drmst": f(dr), f"scar.{DS_KEY[d]}.{k}.excess": f(ex),
                      f"scar.{DS_KEY[d]}.{k}.share": f(sh, 0)})
        data.append(row)
    note = ("Columns, per cohort (the same test splits as METABRIC): means over the three subtypes of the means over "
            "the splits, drmst and excess in % of tau, share in % of patients advised. Rows: real, TabSurv on the "
            "scarce training split; full, TabSurv on the whole training split (before the treated patients were "
            "removed).")
    return pd.DataFrame(data), note


# =============================================================================
#  figures
# =============================================================================
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.titlelocation": "left"})
    return plt


def fig_fidelity(mean, rank):
    plt = _style()
    gens = [g for g in FROWS if g in mean.index]
    order = sorted(gens, key=lambda g: rank.get(g, np.inf))
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
    data = []
    for ax, (m, name, _) in zip(axes.ravel(), FMET):
        y = np.arange(len(order))[::-1]
        v = [mean.loc[g, m] for g in order]
        col = [BLUE if g == "SynCARE" else GREY for g in order]
        ax.scatter(v, y, c=col, s=[30 if g == "SynCARE" else 16 for g in order], zorder=3)
        if "Real" in mean.index and np.isfinite(mean.loc["Real", m]):
            ax.axvline(mean.loc["Real", m], color=INK, lw=0.8, ls=":", zorder=1)
        ax.set_title(name + (" (% of τ)" if m == "effect" else ""))
        ax.set_yticks(y)
        ax.set_yticklabels([FLABEL[g].replace(" (proposed)", "") for g in order])
        ax.grid(axis="x", color="#E5E5E5", lw=0.6)
        ax.margins(x=0.08)
        for g, val in zip(order, v):
            data.append(dict(metric=m, row=g, value=val, real_reference=mean.loc["Real", m] if "Real" in mean.index
                             else np.nan))
    for ax in axes[1]:
        ax.set_xlabel("distance (lower is closer)")
    fig.text(0.99, 0.005, "dotted line: real held-out patients", ha="right", fontsize=7, color=INK)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    return fig, data


def fig_rec(S):
    plt = _style()
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    groups = [([f"method:{m}|own" for m in REC_METHODS], LIGHT, "o", "14 recommendation methods"),
              ([f"gen:{g}|gt2" for g in BASELINE_GENERATORS], GREY, "s", "TabSurv + a baseline generator"),
              (["real|gt0"], ORANGE, "D", "TabSurv, real split"),
              (["real|gt2"], "open", "D", "TabSurv, real split, 2% margin"),
              (["none|const"], INK, "X", "Treat none"),
              ([PROPOSED], BLUE, "*", "SynCARE (proposed)")]
    data = []
    for pols, col, mk, lab in groups:
        pols = [p for p in pols if p in S.index]
        if not pols:
            continue
        x = S.loc[pols, "excess_sparse"].astype(float).fillna(0.0)    # a constant rule's gain is 0 by construction
        y = S.loc[pols, "drmst_sparse"].astype(float)
        face, edge, lw = (("white", ORANGE, 1.0) if col == "open" else
                          (col, "none" if mk == "X" else "white", 0.5))
        ax.scatter(x, y, c=face, marker=mk, s=110 if mk == "*" else 30, label=lab, zorder=4 if mk == "*" else 3,
                   edgecolors=edge, linewidths=lw)
        for p in pols:
            data.append(dict(policy=p, label=LABEL.get(p, p), excess_sparse=x[p], drmst_sparse=y[p]))
    ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=1)
    ax.axvline(0, color="#CCCCCC", lw=0.6, zorder=1)
    ax.set_xlabel("gain over random advice at the same share (% of τ)")
    ax.set_ylabel("ΔRMST, matched − unmatched (% of τ)")
    ax.margins(0.08)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, handletextpad=0.3,
              columnspacing=1.2)
    fig.tight_layout()
    _label_points(fig, ax, [(p, {PROPOSED: "SynCARE", "real|gt0": "TabSurv", "none|const": "Treat none"}[p])
                            for p in (PROPOSED, "real|gt0", "none|const") if p in S.index],
                  {d["policy"]: (float(d["excess_sparse"]), float(d["drmst_sparse"])) for d in data})
    return fig, data


def _label_points(fig, ax, items, xy):
    """Name some points of a scatter in place: for each, the first of a few positions around its marker whose label
    touches no plotted point and no earlier label and stays inside the axes (else the first position)."""
    offsets = ((7, 3, "left", "bottom"), (7, -3, "left", "top"), (-7, 3, "right", "bottom"), (-7, -3, "right", "top"),
               (0, 7, "center", "bottom"), (0, -7, "center", "top"), (10, 0, "left", "center"),
               (-10, 0, "right", "center"))
    r = fig.canvas.get_renderer()
    pix = {p: ax.transData.transform(v) for p, v in xy.items()}
    pad = 4 * fig.dpi / 72                                            # about a marker radius
    frame, done = ax.get_window_extent(r), []
    for p, text in items:
        chosen = None
        for dx, dy, ha, va in offsets:
            t = ax.annotate(text, xy[p], xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, va=va,
                            color=INK)
            bb = t.get_window_extent(r)
            clear = (frame.x0 <= bb.x0 and bb.x1 <= frame.x1 and frame.y0 <= bb.y0 and bb.y1 <= frame.y1
                     and not any(bb.x0 - pad <= x <= bb.x1 + pad and bb.y0 - pad <= y <= bb.y1 + pad
                                 for q, (x, y) in pix.items() if q != p)
                     and not any(bb.overlaps(o) for o in done))
            if clear or chosen is None:
                if chosen is not None:
                    chosen.remove()
                chosen = t
                if clear:
                    break
            else:
                t.remove()
        done.append(chosen.get_window_extent(r))


def fig_hypotheses(cells):
    from syncare.scoring import paired
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    data = []
    for ax, h, ttl in zip(axes, HYPOTHESES, ("a", "b")):
        xpos, ticks, labels = 0, [], []
        for sc in ("A", "B"):
            c = cells[cells["scenario"] == sc]
            if not len(c):
                continue
            _, unit, _ = paired(c, h["a"], h["b"], h["metric"])
            order = [d for d in (COHORTS_A if sc == "A" else COHORTS_B) if d in set(unit.index.get_level_values("dataset"))]
            for ds in order:
                u = unit[unit.index.get_level_values("dataset") == ds]
                v = u.values
                jit = np.random.default_rng(len(v)).uniform(-0.12, 0.12, len(v))
                ax.scatter(np.full(len(v), xpos) + jit, v, s=12, color=DS_COLOR.get(ds, GREY), alpha=0.85, zorder=3,
                           edgecolors="none")
                ax.plot([xpos - 0.25, xpos + 0.25], [np.mean(v)] * 2, color=INK, lw=1.4, zorder=4)
                ticks.append(xpos)
                labels.append({"TCGA_BRCA": "TCGA-\nBRCA", "METABRIC_sc5": "METABRIC\n5 treated",
                               "METABRIC_sc10": "METABRIC\n10 treated"}.get(ds, DATASET_LABEL[ds]))
                for j, val in zip(u.index.get_level_values("split_idx"), v):
                    data.append(dict(hypothesis=h["name"], scenario=sc, dataset=ds, split_idx=int(j), difference=val))
                xpos += 1
            xpos += 0.5
        ax.axhline(0, color="#999999", lw=0.7, zorder=1)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.set_ylabel(("ΔRMST difference" if h["metric"] == "drmst" else "gain difference") + " (% of τ)")
        ax.set_title(f"{h['name']}: SynCARE − " + ("TabSurv (benefit > 0)" if h["name"] == "H1"
                                                    else "TabSurv (2% margin)"))
        ax.text(-0.16, 1.04, ttl, transform=ax.transAxes, fontweight="bold", fontsize=9)
    fig.text(0.5, -0.02, "points: cohort × split units (scenario A: DUKE, TCGA-BRCA; B: METABRIC 5 / 10 treated); "
             "bars: means; > 0: SynCARE better", ha="center", fontsize=7)
    fig.tight_layout()
    return fig, data


def fig_margin(coh):
    plt = _style()
    c = coh[(coh["scenario"] == "A") & coh["sparse"].astype(bool)]
    margins = [0, 1, 2, 5]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    data = []
    for src, col, mk, lab in (("syncare", BLUE, "o", "SynCARE context"), ("real", ORANGE, "s", "real split only")):
        vals = {k: [] for k in ("share", "drmst", "excess")}
        for m in margins:
            g = c[c["policy"] == f"{src}|gt{m}"]
            for k in vals:
                vals[k].append((100 if k == "share" else 1) * g[k].mean() if len(g) else np.nan)
            data.append(dict(source=src, margin=m, share=vals["share"][-1], drmst=vals["drmst"][-1],
                             excess=vals["excess"][-1]))
        for ax, k in zip(axes, ("share", "drmst", "excess")):
            ax.plot(margins, vals[k], marker=mk, color=col, lw=1.2, ms=4, label=lab)
    for ax, ttl, yl in zip(axes, ("a", "b", "c"), ("advised (%)", "ΔRMST (% of τ)", "gain over random (% of τ)")):
        ax.set_xticks(margins)
        ax.set_xlabel("margin (% of τ)")
        ax.set_ylabel(yl)
        ax.axvline(MARGIN_PCT, color="#DDDDDD", lw=4, zorder=0)
        ax.text(-0.3, 1.04, ttl, transform=ax.transAxes, fontweight="bold", fontsize=9)
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig, data


def fig_km(km, coh):
    plt = _style()
    if not len(km):
        return None, []
    k = km.groupby(["dataset", "subtype", "policy", "t"])[["km_matched", "km_unmatched"]].mean().reset_index()
    sp = coh[(coh["scenario"] == "A") & coh["sparse"].astype(bool)][["dataset", "subtype"]].drop_duplicates()
    panels = [(d, s) for d in COHORTS_A for s in SUBTYPE_ORDER
              if ((sp["dataset"] == d) & (sp["subtype"] == s)).any() and ((k["dataset"] == d) & (k["subtype"] == s)).any()]
    if not panels:
        return None, []
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.2 * nrow), sharey=True, squeeze=False)
    data = []
    for ax, (d, s) in zip(axes.ravel(), panels):
        for p, col in ((PROPOSED, BLUE), ("real|gt0", ORANGE)):
            x = k[(k["dataset"] == d) & (k["subtype"] == s) & (k["policy"] == p)]
            if not len(x):
                continue
            ax.step(x["t"], x["km_matched"], where="post", color=col, lw=1.2)
            ax.step(x["t"], x["km_unmatched"], where="post", color=col, lw=1.0, ls="--")
            for r in x.itertuples():
                data.append(dict(dataset=d, subtype=s, policy=p, t=r.t, km_matched=r.km_matched,
                                 km_unmatched=r.km_unmatched))
        ax.set_title(f"{DATASET_LABEL[d]}, {s.replace('HER2-', 'HER2−')}")
        ax.set_xlabel("years")
    lo = min([v for r in data for v in (r["km_matched"], r["km_unmatched"]) if np.isfinite(v)] or [0.0])
    axes[0, 0].set_ylim(max(0.0, np.floor((lo - 0.05) * 10) / 10), 1.01)
    for ax in axes[:, 0]:
        ax.set_ylabel("survival")
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, lw=1.2, label="SynCARE: matched"),
               Line2D([], [], color=BLUE, lw=1.0, ls="--", label="SynCARE: unmatched"),
               Line2D([], [], color=ORANGE, lw=1.2, label="TabSurv: matched"),
               Line2D([], [], color=ORANGE, lw=1.0, ls="--", label="TabSurv: unmatched")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig, data


# =============================================================================
#  numbers of the text, claims, summary
# =============================================================================
def rec_numbers(S, SB, coh, T, N):
    for p, k in ((PROPOSED, "syn"), ("real|gt0", "ts"), ("real|gt2", "tstwo"), ("none|const", "none"),
                 ("all|const", "all")):
        if p in S.index:
            r = S.loc[p]
            N.update({f"rec.{k}.drmst": f(r["drmst"]), f"rec.{k}.drmst.sp": f(r["drmst_sparse"]),
                      f"rec.{k}.excess": f(r["excess"]), f"rec.{k}.excess.sp": f(r["excess_sparse"]),
                      f"rec.{k}.share": f(r["share"], 0), f"rec.{k}.share.sp": f(r["share_sparse"], 0),
                      f"rec.{k}.cohpos": str(int(r["cohorts_pos"])), f"rec.{k}.coh": str(int(r["cohorts"]))})
    gens = [p for p in S.index if p.startswith("gen:")]
    meths = [p for p in S.index if p.startswith("method:")]
    for fam, pols in (("gen", gens), ("meth", meths)):
        if not pols:
            continue
        for metric in ("drmst_sparse", "excess_sparse"):
            best = S.loc[pols, metric].astype(float).idxmax()
            mk = metric.split("_")[0]
            N[f"rec.{fam}.best.{mk}.name"] = LABEL.get(best, best).replace("TabSurv + ", "")
            N[f"rec.{fam}.best.{mk}"] = f(S.loc[best, metric])
            N[f"rec.{fam}.above.{mk}"] = str(int((S.loc[pols, metric] < S.loc[PROPOSED, metric] - 1e-9).sum()))
        N[f"rec.{fam}.n"] = str(len(pols))
        sig_d = sum(bool((r := test_row(T, f"{PROPOSED} vs {p}", "drmst", "A")) and r["p_holm"] < ALPHA and r["mean"] > 0)
                    for p in pols)
        sig_e = sum(bool((r := test_row(T, f"{PROPOSED} vs {p}", "excess", "A")) and r["p_holm"] < ALPHA and r["mean"] > 0)
                    for p in pols)
        N[f"rec.{fam}.sig.drmst"] = str(sig_d)
        N[f"rec.{fam}.sig.excess"] = str(sig_e)
        bx = S.loc[pols, "excess_sparse"].astype(float).idxmax()      # the highest gain over random advice
        N[f"rec.{fam}.bestx.drmst"] = f(S.loc[bx, "drmst_sparse"])
        N[f"rec.{fam}.bestx.share"] = f(S.loc[bx, "share_sparse"], 0)
        for mk, key in (("excess", "e"), ("drmst", "d")):              # SynCARE minus it, Holm within the family
            r = test_row(T, f"{PROPOSED} vs {bx}", mk, "A")
            if r:
                N[f"rec.{fam}.bestx.{key}diff"] = f(r["mean"], 2, True)
                N[f"rec.{fam}.bestx.{key}p"] = fp_text(r["p_holm"])
    all_rec = [p for p in S.index if not p.endswith("|const") and p != PROPOSED and
               (p.startswith(("gen:", "method:")) or p in ("real|gt0", "real|gt2"))]
    if all_rec:
        N["rec.rank.drmst"] = str(int((S.loc[all_rec, "drmst_sparse"] > S.loc[PROPOSED, "drmst_sparse"]).sum()) + 1)
        N["rec.rank.excess"] = str(int((S.loc[all_rec, "excess_sparse"] > S.loc[PROPOSED, "excess_sparse"]).sum()) + 1)
        N["rec.rank.n"] = str(len(all_rec) + 1)
    r = test_row(T, f"{PROPOSED} vs none|const", "drmst", "A")
    if r:
        N["rec.vsnone.diff"] = f(r["mean"], 2, True)
        N["rec.vsnone.p"] = fp_text(r["p"])
    c = coh[(coh["scenario"] == "A")]
    for ds in ("DUKE", "TCGA_BRCA", "METABRIC"):
        x = c[(c["dataset"] == ds) & (c["policy"] == PROPOSED)]
        y = c[(c["dataset"] == ds) & (c["policy"] == "real|gt0")]
        if len(x):
            N[f"rec.{DS_KEY[ds]}.syn.share.min"] = f(100 * x["share"].min(), 0)
            N[f"rec.{DS_KEY[ds]}.syn.share.max"] = f(100 * x["share"].max(), 0)
            N[f"rec.{DS_KEY[ds]}.syn.excess"] = f(x["excess"].mean())
            N[f"rec.{DS_KEY[ds]}.syn.drmst"] = f(x["drmst"].mean())
        if len(y):
            N[f"rec.{DS_KEY[ds]}.ts.share"] = f(100 * y["share"].mean(), 0)
            N[f"rec.{DS_KEY[ds]}.ts.excess"] = f(y["excess"].mean())
            N[f"rec.{DS_KEY[ds]}.ts.drmst"] = f(y["drmst"].mean())
    # margin sensitivity (sparse cohorts)
    sp = c[c["sparse"].astype(bool)]
    for src in ("syncare", "real"):
        for m in (0, 1, 2, 5):
            g = sp[sp["policy"] == f"{src}|gt{m}"]
            if len(g):
                N[f"margin.{src}.{m}.share"] = f(100 * g["share"].mean(), 0)
                N[f"margin.{src}.{m}.drmst"] = f(g["drmst"].mean())
                N[f"margin.{src}.{m}.excess"] = f(g["excess"].mean())
    for name, k in ((f"{PROPOSED} vs full|gt0", "synvsfull"), (f"{PROPOSED} vs full|gt2", "synvsfulltwo"),
                    (f"{PROPOSED} vs none|const", "synvsnone"), ("real|gt0 vs full|gt0", "tsvsfull")):
        for metric in ("drmst", "excess"):
            r = test_row(T, name, metric, "B")
            if r:
                N[f"scar.{k}.{metric}.diff"] = f(r["mean"], 2, True)
                N[f"scar.{k}.{metric}.p"] = fp_text(r["p"])
                N[f"scar.{k}.{metric}.pos"] = str(int(r["units_pos"]))
                N[f"scar.{k}.{metric}.neg"] = str(int(r["units_neg"]))
    if len(SB):
        for p, k in ((PROPOSED, "syn"), ("real|gt0", "ts"), ("full|gt0", "full"), ("full|gt2", "fulltwo"),
                     ("none|const", "none")):
            if p in SB.index:
                N[f"scar.{k}.drmst"] = f(SB.loc[p, "drmst"])
                N[f"scar.{k}.excess"] = f(SB.loc[p, "excess"])
                N[f"scar.{k}.share"] = f(SB.loc[p, "share"], 0)


def fid_gain(fid_rank, S):
    """Spearman correlation, over the baseline generators, between the mean fidelity rank (1 = closest) and the gain
    over random advice in the sparse cohorts of scenario A; and the closest generator after SynCARE."""
    from scipy import stats
    g = [x for x in BASELINE_GENERATORS if x in fid_rank.index and f"gen:{x}|gt2" in S.index]
    if len(g) < 3:
        return np.nan, None
    rk = fid_rank[g].astype(float)
    gain = S.loc[[f"gen:{x}|gt2" for x in g], "excess_sparse"].astype(float).values
    return float(stats.spearmanr(rk.values, gain).correlation), rk.idxmin()


def fid_gain_numbers(N, fid_rank, S):
    rho, nxt = fid_gain(fid_rank, S)
    if nxt is not None:
        N["fid.gain.rho"] = f(rho, 2, True)
        N["fid.gain.nextname"] = GEN_LABEL.get(nxt, nxt)
        N["fid.gain.next"] = f(S.loc[f"gen:{nxt}|gt2", "excess_sparse"])


def reuse_numbers(N):
    """How often the targeted contexts had to reuse synthetic rows (a sparse arm with too few rows of its subtype
    and arm in the file's 10x pool), per generator (scenario A, runs that added rows)."""
    from config import P_TABSURV
    if not os.path.exists(P_TABSURV):
        return pd.DataFrame()
    t = pd.read_csv(P_TABSURV)
    t = t[(t["setting"] == "tgtbag") & t["dataset"].isin(COHORTS_A)]
    if not len(t) or "tgt_reused" not in t:
        return pd.DataFrame()
    t = t[pd.to_numeric(t["tgt_extra"], errors="coerce") > 0]
    out = []
    for g, x in t.groupby("generator"):
        added = pd.to_numeric(x["tgt_generated"], errors="coerce").sum()
        reused = pd.to_numeric(x["tgt_reused"], errors="coerce").sum()
        share = 100 * reused / added if added else np.nan
        out.append(dict(generator=g, runs=len(x), rows_added=added, rows_reused=reused, reused_pct=share))
        N[f"reuse.{re.sub('[^A-Za-z]', '', g)}"] = f(share, 0)
    R = pd.DataFrame(out)
    ref = R.loc[R["generator"] == "SynCARE_coxR", "rows_added"]     # SynCARE's trial fills every sparse arm
    if len(ref) and float(ref.iloc[0]) > 0:
        R["filled_pct"] = 100 * R["rows_added"] / float(ref.iloc[0])
        N["reuse.sparse.runs"] = str(int(R.loc[R["generator"] == "SynCARE_coxR", "runs"].iloc[0]))
        low = R[R["generator"].isin(BASELINE_GENERATORS) & (R["filled_pct"] < 95)].sort_values("filled_pct")
        items = [f"{f(p, 0)}% for {GEN_LABEL.get(g, g)}" for g, p in zip(low["generator"], low["filled_pct"])]
        N["reuse.lowfill.n"] = str(len(items))
        N["reuse.lowfill.list"] = (", ".join(items[:-1]) + " and " + items[-1]) if len(items) > 1 else \
            (items[0] if items else "none")
    gens = R[R["generator"].isin(BASELINE_GENERATORS)]
    if len(gens):
        N["reuse.gens.min"] = f(gens["reused_pct"].min(), 0)
        N["reuse.gens.max"] = f(gens["reused_pct"].max(), 0)
    return R


def claims(N, S, T, fid_mean, fid_rank, coh=None, SB=None):
    """The statements of the text, checked against the numbers (syncare_summary.md lists them)."""
    out = []

    def add(text, ok):
        out.append((text, bool(ok)))

    def fm(r, m):
        return float(fid_mean.loc[r, m]) if r in fid_mean.index and np.isfinite(fid_mean.loc[r, m]) else np.nan

    if len(fid_mean):
        add("A2 (no subtypes) has a larger subtype-mix distance than SynCARE", fm("A2", "prop_tv") > fm("SynCARE", "prop_tv"))
        add("A3 (no post-processing) has a larger covariate distance than SynCARE", fm("A3", "cov") > fm("SynCARE", "cov"))
    if coh is not None and len(coh):
        c = coh[(coh["scenario"] == "A") & (coh["policy"] == PROPOSED)]
        sp = c.set_index(["dataset", "subtype"])["sparse"].astype(bool)
        add("Every DUKE and TCGA-BRCA subtype had a sparse arm, no METABRIC subtype",
            bool(sp[[k for k in sp.index if k[0] in ("DUKE", "TCGA_BRCA")]].all())
            and not bool(sp[[k for k in sp.index if k[0] == "METABRIC"]].any()))
        t = c[c["dataset"] == "TCGA_BRCA"]
        add("TCGA-BRCA: SynCARE's gain over random advice is positive in every subtype", len(t) and (t["excess"] > 0).all())
        add("TCGA-BRCA: SynCARE advises 10-90% of every subtype", len(t) and t["share"].between(0.10, 0.90).all())
        d = c[c["dataset"] == "DUKE"]
        add("DUKE: SynCARE advises fewer than 10% of every subtype", len(d) and (d["share"] < 0.10).all())
        ts = coh[(coh["scenario"] == "A") & (coh["policy"] == "real|gt0")]
        add("DUKE: SynCARE's and TabSurv's (benefit > 0) mean gains over random advice are both below one point",
            len(d) and d["excess"].mean() < 1 and ts[ts["dataset"] == "DUKE"]["excess"].mean() < 1)
        mb = c[c["dataset"] == "METABRIC"]
        add("METABRIC: the margin lowers the gain over random advice (SynCARE below TabSurv, benefit > 0)",
            len(mb) and mb["excess"].mean() < ts[ts["dataset"] == "METABRIC"]["excess"].mean())
    if "real|gt2" in S.index:
        add("TabSurv on the real split with the 2% margin has a gain over random advice of about zero (|gain| < 0.5)",
            abs(S.loc["real|gt2", "excess_sparse"]) < 0.5)
    r = test_row(T, f"{PROPOSED} vs syncare|gt0", "drmst", "A")
    if r:
        add("No margin: lower RMST difference than SynCARE, not significant (Holm)",
            r["mean"] > 0 and r["p_holm"] >= ALPHA)
    r = test_row(T, f"{PROPOSED} vs syncare|gt0", "excess", "A")
    if r:
        add("No margin: higher gain over random advice than SynCARE, not significant (Holm)",
            r["mean"] < 0 and not r["significant"])
    r = test_row(T, f"{PROPOSED} vs modeF|gt2", "drmst", "A")
    if r:
        add("Observational sampler: RMST difference not significantly different from SynCARE", not r["significant"])
    if SB is not None and len(SB) and coh is not None:
        b = coh[coh["scenario"] == "B"].groupby(["dataset", "policy"])[["drmst", "excess"]].mean()
        ok = True
        for ds in COHORTS_B:
            try:
                ok &= b.loc[(ds, PROPOSED), "drmst"] > b.loc[(ds, "real|gt0"), "drmst"]
                ok &= b.loc[(ds, PROPOSED), "excess"] > b.loc[(ds, "real|gt0"), "excess"]
            except KeyError:
                ok = False
        add("Scenario B: SynCARE's RMST difference and gain exceed TabSurv's on the scarce split in both cohorts", ok)
    h2 = test_row(T, "H2", scenario="A")
    if h2 is not None:
        m = dict(re.findall(r"(\S+) ([+-][0-9.]+) \[", str(h2["nadeau_bengio"])))
        add("H2 in scenario A: the gain is larger in TCGA-BRCA than in DUKE",
            float(m.get("TCGA_BRCA", "nan")) > float(m.get("DUKE", "nan")))

    if "SynCARE" in fid_rank.index:
        add("SynCARE has the best mean fidelity rank among the generators",
            fid_rank["SynCARE"] <= fid_rank[[g for g in FROWS if g in fid_rank.index]].min() + 1e-12)
    for sc in ("A", "B"):
        for h in HYPOTHESES:
            r = test_row(T, h["name"], scenario=sc)
            if r is not None:
                add(f"{h['name']} significant (Holm) in scenario {sc} with a positive mean", r["significant"])
    if PROPOSED in S.index and "real|gt0" in S.index:
        add("SynCARE has a higher mean RMST difference than TabSurv in the sparse cohorts",
            S.loc[PROPOSED, "drmst_sparse"] > S.loc["real|gt0", "drmst_sparse"])
        add("SynCARE advises fewer patients than TabSurv (benefit > 0) in the sparse cohorts",
            S.loc[PROPOSED, "share_sparse"] < S.loc["real|gt0", "share_sparse"])
    if "none|const" in S.index and PROPOSED in S.index:
        add("SynCARE has a higher mean RMST difference than Treat none in the sparse cohorts",
            S.loc[PROPOSED, "drmst_sparse"] > S.loc["none|const", "drmst_sparse"])
    for p in ("modeR|gt2", "resample|gt2"):
        r = test_row(T, f"{PROPOSED} vs {p}", "excess", "A")
        if r:
            add(f"SynCARE has a higher gain over random advice than '{LABEL[p]}'", r["mean"] > 0)
    r = test_row(T, f"{PROPOSED} vs modeF|gt2", "excess", "A")
    if r:
        add("The observational sampler is not significantly different from SynCARE (gain)", not r["significant"])

    def tr(p, mk):
        return test_row(T, f"{PROPOSED} vs {p}", mk, "A")

    if "modeR|gt2" in S.index and PROPOSED in S.index:
        add("Diffusion outcomes: advises treatment to more patients than SynCARE",
            S.loc["modeR|gt2", "share_sparse"] > S.loc[PROPOSED, "share_sparse"])
    rd, rx = tr("modeR|gt2", "drmst"), tr("modeR|gt2", "excess")
    if rd and rx:
        add("Diffusion outcomes: lower RMST difference, significant (Holm); gain over random advice not significantly "
            "different (Holm)", rd["mean"] > 0 and rd["p_holm"] < ALPHA and rx["p_holm"] >= ALPHA)
    if len(T) and "family" in T:
        ab = T[(T["family"] == "ablations") & (T["scenario"] == "A")]
        both = sorted(b for b, g in ab.groupby("b") if len(g) == 2 and (g["p_holm"] < ALPHA).all() and (g["mean"] > 0).all())
        add("Resampled real patients: the only ablation significantly worse than SynCARE on both metrics (Holm)",
            both == ["resample|gt2"])
    rd, rx = tr("one|gt2", "drmst"), tr("one|gt2", "excess")
    if rd and rx:
        add("One context: neither difference significant (Holm)", rd["p_holm"] >= ALPHA and rx["p_holm"] >= ALPHA)
    rd, rx = tr("every|gt2", "drmst"), tr("every|gt2", "excess")
    if rd and rx and "every|gt2" in S.index:
        add("Every arm augmented: advises fewer than 10% of the patients, lower on both metrics, not significant (Holm)",
            S.loc["every|gt2", "share_sparse"] < 10 and rd["mean"] > 0 and rx["mean"] > 0
            and rd["p_holm"] >= ALPHA and rx["p_holm"] >= ALPHA)
    for fam, label in (("gen:", "generator"), ("method:", "method")):
        pols = [p for p in S.index if p.startswith(fam)]
        if not pols:
            continue
        bx = S.loc[pols, "excess_sparse"].astype(float).idxmax()
        rx, rd = tr(bx, "excess"), tr(bx, "drmst")
        if fam == "gen:":
            try:
                add("Most generators (more than half) have a significantly lower gain than SynCARE (Holm)",
                    int(N.get("rec.gen.sig.excess", "0")) > len(pols) / 2)
            except ValueError:
                pass
        if fam == "gen:" and rx and rd:
            add("The generator with the highest gain has a lower gain and a lower RMST difference than SynCARE, neither "
                "significantly (Holm)", rx["mean"] > 0 and rd["mean"] > 0 and rx["p_holm"] >= ALPHA
                and rd["p_holm"] >= ALPHA)
        if fam == "method:":
            try:
                add("No method has a significantly lower gain over random advice than SynCARE (Holm)",
                    int(N.get("rec.meth.sig.excess", "-1")) == 0)
            except ValueError:
                pass
        if fam == "method:" and rx and rd:
            add("The method with the highest gain is not significantly different from SynCARE in gain (Holm), advises "
                "treatment to more than half of the patients and has a significantly lower RMST difference (Holm)",
                rx["p_holm"] >= ALPHA and S.loc[bx, "share_sparse"] > 50 and rd["mean"] > 0 and rd["p_holm"] < ALPHA)
    rho, _ = fid_gain(fid_rank, S) if len(fid_rank) and len(S) else (np.nan, None)
    if np.isfinite(rho):
        add("Among the baseline generators, the fidelity rank does not predict the gain (|Spearman rho| < 0.5)", abs(rho) < 0.5)
    try:
        rf = float(N.get("reuse.SynCAREF", "nan"))
    except ValueError:
        rf = np.nan
    if np.isfinite(rf):
        add("The observational sampler repeated synthetic patients in its contexts (reuse > 0%)", rf > 0)
    if "reuse.lowfill.n" in N:
        add("Some generators could fill fewer than 95% of the rows that the sparse arms needed",
            N["reuse.lowfill.n"] not in ("0", ""))
    r = test_row(T, f"{PROPOSED} vs full|gt2", "excess", "B")
    if r:
        add("Scenario B: SynCARE's gain exceeds the whole training split's under the same margin (unadjusted p < 0.05)",
            r["mean"] > 0 and r["p"] < ALPHA)
    nb_all_include_zero = True
    for sc in ("A", "B"):
        for h in HYPOTHESES:
            r = test_row(T, h["name"], scenario=sc)
            if r is None:
                continue
            for part in str(r["nadeau_bengio"]).split("; "):
                m = re.match(r"\S+ [+-][0-9.]+ \[([+-][0-9.]+), ([+-][0-9.]+)\]", part)
                if m and not (float(m.group(1)) <= 0 <= float(m.group(2))):
                    nb_all_include_zero = False
    add("Every Nadeau-Bengio interval of H1 and H2 includes zero", nb_all_include_zero)
    return out


def numbers_frame(N):
    """Every number quoted in the text, as (key, value)."""
    return pd.DataFrame({"key": sorted(N), "value": [N[k] for k in sorted(N)]})


def smoke_check(cells):
    """True when the results come from a smoke test (stand-in TabPFN or fewer splits than the design)."""
    from config import P_TABSURV
    flags = []
    if os.path.exists(P_TABSURV):
        t = pd.read_csv(P_TABSURV)
        if "fake_tabpfn" in t and t["fake_tabpfn"].astype(str).str.lower().isin(["true", "1"]).any():
            flags.append("TabPFN was replaced by gradient boosting (SYNCARE_FAKE_TABPFN=1)")
    n = cells.groupby("dataset")["split_idx"].nunique()
    if len(n) and n.min() < N_SPLITS:
        flags.append(f"fewer splits than the design ({int(n.min())} of {N_SPLITS})")
    return flags


def main(argv=None):
    ap = argparse.ArgumentParser(description="SynCARE: the tables, figures and numbers")
    ap.add_argument("--out", default=OUT_REP)
    a = ap.parse_args(argv)
    cells, T, F, km, D = load("cells.csv"), load("tests.csv"), load("fidelity.csv"), load("km.csv"), load("design.csv")
    sizes = load("sizes.csv")
    if not len(cells):
        print(f"report.py: no {OUT_EVAL}/cells.csv (run evaluate.py first)")
        return 1
    os.makedirs(a.out, exist_ok=True)
    N = {"design.splits": str(N_SPLITS), "design.seed": str(SPLIT_BASE_SEED),
         "design.seedlast": str(SPLIT_BASE_SEED + N_SPLITS - 1), "design.draws": f"{NULL_DRAWS:,}",
         "design.mincell": str(TA_MIN_CELL), "design.bags": str(TA_BAGS), "design.margin": f"{MARGIN_PCT:g}",
         "design.treatedtest": f"{100 * TREATED_TEST:.0f}"}
    coh = cohort_means(cells)
    pols_c = list(dict.fromkeys([PROPOSED, "real|gt0", "real|gt2", "none|const", "all|const"] + ABLATIONS +
                                ["syncare|gt1", "syncare|gt5", "real|gt1", "real|gt5"] +
                                [f"gen:{g}|gt2" for g in BASELINE_GENERATORS] + [f"method:{m}|own" for m in REC_METHODS]))
    S = policy_summary(coh[coh["scenario"] == "A"], pols_c)
    SB = policy_summary(coh[coh["scenario"] == "B"], [PROPOSED, "real|gt0", "real|gt2", "full|gt0", "full|gt2",
                                                      "none|const", "modeF|gt2", "modeR|gt2"])
    if len(D):
        put("syncare_table_cohorts", cohort_table(D, N), a.out)
    fid_mean, fid_rank = pd.DataFrame(), pd.Series(dtype=float)
    if len(F):
        data, note, fid_mean, fid_T, fid_rank = fidelity(F, N)
        write_table("syncare_table_fidelity", data, out=a.out, note=note)
        fig, d = fig_fidelity(fid_mean, fid_rank)
        write_figure(fig, "syncare_fig_fidelity", d, out=a.out)
        write_csv(fid_T, os.path.join(a.out, "syncare_fidelity_tests.csv"))
    if len(S):
        put("syncare_table_rec", rec_table(S, T, N), a.out)
        put("syncare_table_rec_cohorts", rec_cohort_table(coh, N), a.out)
        put("syncare_table_ablation", ablation_table(S, T, N), a.out)
        fig, d = fig_rec(S)
        write_figure(fig, "syncare_fig_rec", d, out=a.out)
        fig, d = fig_margin(coh)
        write_figure(fig, "syncare_fig_margin", d, out=a.out)
        fig, d = fig_km(km, coh)
        if fig is not None:
            write_figure(fig, "syncare_fig_km", d, out=a.out)
        S.reset_index().to_csv(os.path.join(a.out, "syncare_summary_A.csv"), index=False)
    if len(T):
        put("syncare_table_hypotheses", hypothesis_table(T, N, cells, sizes), a.out)
        fig, d = fig_hypotheses(cells)
        write_figure(fig, "syncare_fig_hypotheses", d, out=a.out)
    if len(SB):
        put("syncare_table_scarcity", scarcity_table(coh, T, N), a.out)
        SB.reset_index().to_csv(os.path.join(a.out, "syncare_summary_B.csv"), index=False)
    rec_numbers(S, SB, coh, T, N)
    if len(fid_rank) and len(S):
        fid_gain_numbers(N, fid_rank, S)
    R_reuse = reuse_numbers(N)
    if len(R_reuse):
        write_csv(R_reuse, os.path.join(a.out, "syncare_reuse.csv"))
    flags = smoke_check(cells)
    banner = ("SMOKE TEST, NOT RESULTS: " + "; ".join(flags)) if flags else ""
    write_csv(numbers_frame(N), os.path.join(a.out, "syncare_numbers.csv"))
    C = claims(N, S, T, fid_mean, fid_rank, coh, SB)
    md = ["# SynCARE results in brief (report.py)", ""]
    if banner:
        md += [f"**{banner}**", ""]
    md += [f"- Hypotheses, scenario A (primary): {N.get('hyp.A.verdict', 'n/a')}; scenario B: {N.get('hyp.B.verdict', 'n/a')}",
           f"- SynCARE, subtypes with a sparse arm: dRMST {N.get('rec.syn.drmst.sp')}, gain {N.get('rec.syn.excess.sp')}, "
           f"advised {N.get('rec.syn.share.sp')}%; TabSurv (benefit > 0): {N.get('rec.ts.drmst.sp')}, "
           f"{N.get('rec.ts.excess.sp')}, {N.get('rec.ts.share.sp')}%; Treat none dRMST {N.get('rec.none.drmst.sp')}",
           (f"- Fidelity: SynCARE mean rank {N.get('fid.rank.syn')} (next {N.get('fid.rank.nextname')} "
            f"{N.get('fid.rank.next')})" if N.get("fid.rank.syn") is not None else "- Fidelity: not computed yet"),
           "", "## Claims of the text", ""]
    md += [f"- [{'x' if ok else ' '}] {t}" for t, ok in C]
    write_text("\n".join(md), os.path.join(a.out, "syncare_summary.md"))
    write_index(a.out, banner, CODES)
    bad = [t for t, ok in C if not ok]
    print(f"report.py: {len(N)} numbers, {len(C) - len(bad)}/{len(C)} claims hold -> {a.out}/"
          + (f"   [{banner}]" if banner else ""))
    for t in bad:
        print(f"  claim does not hold: {t}")
    return 0


def put(stem, t, out):
    """Write a (data, note) table."""
    data, note = t
    write_table(stem, data, out=out, note=note)


if __name__ == "__main__":
    sys.exit(main())
