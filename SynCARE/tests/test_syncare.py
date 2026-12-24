"""Unit tests of the pieces that decide the reported numbers (python -m pytest tests)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from syncare.fidelity import km_rmst  # noqa: E402
from syncare.scoring import Cell, advise, holm, nadeau_bengio, paired, score_split, wilcoxon_p  # noqa: E402


def test_protocol_is_fixed():
    assert config.N_SPLITS == 10 and config.SPLIT_BASE_SEED == 1042
    assert config.PROPOSED == "syncare|gt2" and config.MARGIN_PCT == 2.0
    assert config.TABSURV_RUNS["syncare"][:2] == ("SynCARE_coxR", "tgtbag")
    assert config.TABSURV_RUNS["real"][:2] == ("Real_train", "real")
    assert [h["name"] for h in config.HYPOTHESES] == ["H1", "H2"]
    assert config.HYPOTHESES[0]["b"] == "real|gt0" and config.HYPOTHESES[1]["b"] == "real|gt2"
    assert set(config.tabsurv_runs("METABRIC_sc5")) == {"real", "syncare", "modeF", "modeR"}
    assert len(config.tabsurv_runs("DUKE")) == 7 + len(config.BASELINE_GENERATORS)
    assert config.NAME_TO_CFG["TCGA_BRCA"]["treatment_col"] == "radiotherapy"
    assert config.NAME_TO_CFG["TCGA_BRCA"]["rmst_tau"] == 4.0
    assert config.NAME_TO_CFG["METABRIC_sc10"]["scarcity"] == {"of": "METABRIC", "k": 10}


def _cohort(n=120, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, n)
    t = rng.exponential(3.0 + a, n)
    c = rng.exponential(6.0, n)
    return np.minimum(t, c), (t <= c).astype(int), a


def test_cell_rmst_matches_kaplan_meier():
    t, e, a = _cohort()
    cell = Cell(t, e, a, tau=4.0)
    for mask in (a == 1, a == 0, np.ones(len(a), bool)):
        got = cell.rmst(mask[cell.order][None, :])[0]
        assert got == pytest.approx(km_rmst(t[mask], e[mask], 4.0), abs=1e-10)


def test_drmst_and_random_reference():
    t, e, a = _cohort(seed=1)
    cell = Cell(t, e, a, tau=4.0)
    # advice equal to the received treatment: every patient matched, so undefined (no unmatched patients)
    d, n_m = cell.drmst(a[cell.order][None, :])
    assert np.isnan(d[0]) and n_m[0] == len(a)
    # treat none: matched = untreated, so drmst = RMST(untreated) - RMST(treated)
    d0, _ = cell.drmst(np.zeros((1, len(a)), int))
    want = (km_rmst(t[a == 0], e[a == 0], 4) - km_rmst(t[a == 1], e[a == 1], 4)) / 4 * 100
    assert d0[0] == pytest.approx(want, abs=1e-9)
    mu, sd, nd = cell.null(0, draws=50, seed=3)
    assert mu == pytest.approx(d0[0]) and sd == 0.0       # advising no one: the reference is Treat none itself
    mu, sd, nd = cell.null(30, draws=200, seed=3)
    assert nd == 200 and sd > 0


def test_advise_rules():
    s = np.array([-0.1, 0.0, 0.05, 0.08, 0.2])
    assert advise("gt0", s, 4.0).tolist() == [0, 0, 1, 1, 1]
    assert advise("gt2", s, 4.0).tolist() == [0, 0, 0, 0, 1]     # 2% of 4 years = 0.08
    with pytest.raises(ValueError):
        advise("cap", s, 4.0)


def test_score_split_rows_and_gain():
    t, e, a = _cohort(n=200, seed=2)
    te = pd.DataFrame(dict(time=t, event=e, chemotherapy=a))
    cfg = dict(time_col="time", event_col="event", treatment_col="chemotherapy", rmst_tau=4.0)
    sub = np.where(np.arange(200) < 100, "TNBC", "HER2+")
    rng = np.random.default_rng(0)
    pols = {"none|const": np.zeros(200, int), "x|gt0": rng.integers(0, 2, 200)}
    rows, kms = score_split("D", 0, te, cfg, sub, pols, {"TNBC"}, draws=100, seed=1, km_policies=("x|gt0",),
                            grid=np.linspace(0, 4, 11))
    df = pd.DataFrame(rows)
    assert set(df["subtype"]) == {"All", "TNBC", "HER2+"}
    assert df[(df["policy"] == "none|const") & (df["subtype"] != "All")]["excess"].abs().max() < 1e-12
    assert bool(df[(df["subtype"] == "TNBC")]["sparse"].all()) and not bool(df[df["subtype"] == "HER2+"]["sparse"].any())
    assert len(kms) == 2 and len(kms[0]) == 11


def test_holm_and_wilcoxon():
    adj = holm([0.01, 0.04, np.nan, 0.03])
    assert adj[0] == pytest.approx(0.03) and adj[3] == pytest.approx(0.06) and adj[1] == pytest.approx(0.06)
    assert np.isnan(adj[2])
    assert wilcoxon_p([0, 0, 0]) == 1.0 and np.isnan(wilcoxon_p([]))
    assert wilcoxon_p(np.arange(1, 21)) < 0.001


def test_nadeau_bengio_wider_than_naive():
    d = np.array([1.0, 2.0, 0.5, 1.5, 2.5, 1.0, 0.0, 1.2, 0.8, 1.9])
    r = nadeau_bengio(d, n_train=100, n_test=180)
    se_naive = d.std(ddof=1) / np.sqrt(len(d))
    assert (r["ci_hi"] - r["ci_lo"]) > 2 * 1.96 * se_naive


def test_paired_units():
    cells = pd.DataFrame([dict(dataset="D", split_idx=i, subtype=s, policy=p, drmst=v, sparse=True)
                          for i in range(3) for s in ("A", "B") for p, v in (("a", 2.0 + i), ("b", 1.0))])
    d, unit, coh = paired(cells, "a", "b", "drmst")
    assert len(d) == 6 and unit.tolist() == [1.0, 2.0, 3.0] and coh.tolist() == [2.0, 2.0]


def test_targeted_context_fills_only_sparse_arms():
    from syncare.controls import targeted_context
    tr = pd.DataFrame(dict(x=np.arange(60), trt=[1] * 4 + [0] * 26 + [1] * 15 + [0] * 15))
    lab_tr = np.array(["0"] * 30 + ["1"] * 30)
    syn = pd.DataFrame(dict(x=np.arange(1000, 1300), trt=[1] * 300))     # 200 rows of subtype 0: 5 x 22 fit
    lab_syn = np.array(["0"] * 200 + ["1"] * 100)
    seen = set()
    for slot in range(5):
        ctx, info = targeted_context(tr, syn, "trt", lab_tr, lab_syn, 15, slot=slot, seed=[1, 2029])
        assert info["subtypes"]["0"]["added"] == 22 and info["subtypes"]["1"]["added"] == 0
        added = set(ctx["x"].iloc[len(tr):])
        assert all(1000 <= v < 1200 for v in added)          # treated rows of subtype 0 only
        assert not (added & seen) and info["n_reused"] == 0  # disjoint across the five bags
        seen |= added


def test_design_split_puts_treated_in_test():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame(dict(ER=rng.integers(0, 2, n), PR=rng.integers(0, 2, n), HER2=rng.integers(0, 2, n),
                           trt=(rng.random(n) < 0.15).astype(int), event=rng.integers(0, 2, n),
                           time=rng.exponential(5, n) + 0.1))
    cfg = dict(name="TEST", treatment_col="trt", event_col="event", test_size=0.6,
               split_design=dict(strata=["treatment", "event"], treated_test=0.8))
    tr, te = config.design_split(df, cfg, 1042)
    share = te["trt"].sum() / df["trt"].sum()
    assert abs(share - 0.8) < 0.03 and abs(len(te[te["trt"] == 0]) / (df["trt"] == 0).sum() - 0.6) < 0.03


def test_outcome_columns_are_not_covariates(tmp_path):
    """pCR (an outcome of neoadjuvant therapy) never reaches DUKE's features, and removing a column rebuilds the
    saved splits: the removed columns are part of the split design's key."""
    import prepare_splits
    duke = config.NAME_TO_CFG["DUKE"]
    assert "pCR" in duke["remove_col"] and "pCR" not in duke["snf_exclude"]
    rng = np.random.default_rng(1)
    n = 200
    er, pr, her2 = rng.integers(0, 2, n), rng.integers(0, 2, n), rng.integers(0, 2, n)
    hr = (er | pr).astype(bool)
    mol = np.where(hr & (her2 == 0), 0, np.where(hr, 1, np.where(her2 == 1, 2, 3)))     # DUKE's coding
    df = pd.DataFrame(dict(ER=er, PR=pr, HER2=her2, Mol_Subtype=mol, age=rng.normal(50, 10, n), pCR=rng.integers(0, 2, n),
                           chemotherapy=rng.integers(0, 2, n), event=rng.integers(0, 2, n),
                           time=rng.exponential(5, n) + 0.1))
    f = tmp_path / "DUKE.csv"
    df.to_csv(f, index=False)
    cfg = dict(duke, data_file=str(f))
    _, tr, te, feat = config.load_and_split(cfg, 1042)
    assert "pCR" not in feat and "pCR" not in tr.columns and "pCR" not in te.columns and "age" in feat
    _, tr0, te0, feat0 = config.load_and_split(dict(cfg, remove_col=()), 1042)
    assert "pCR" in feat0 and tr.index.equals(tr0.index) and te.index.equals(te0.index)   # same patients
    assert prepare_splits._design_key(cfg) != prepare_splits._design_key(dict(cfg, remove_col=()))


def test_method_runs_need_the_same_split_files(tmp_path, monkeypatch):
    """A saved method run is reused only on the split files it was computed on; a run logged without a split
    fingerprint is redone."""
    pytest.importorskip("torch")                       # methods.py needs the main environment
    pytest.importorskip("sksurv")
    import methods
    monkeypatch.setattr(methods, "OUT_REC", str(tmp_path))
    monkeypatch.setattr(methods, "split_file_hash", lambda ds, i: "hNEW")
    te = pd.DataFrame(dict(time=[1.0, 2.0], event=[1, 0], chemotherapy=[0, 1]))
    cfg = dict(config.NAME_TO_CFG["DUKE"])
    splits = [(te, te, ["x"], 1042)]
    for ds, sh in (("DUKE", ""), ("METABRIC", ""), ("TCGA_BRCA", "hOLD"), ("METABRIC_sc5", "hNEW")):
        config.save_split_recs(str(tmp_path), ds, "LR_Joint", 0, [0, 1])
        config.append_run_log(str(tmp_path), dataset=ds, method="LR_Joint", split_idx=0, status="ok",
                              test_hash=config.test_fingerprint(te, cfg), device="cpu" + config.tau_tag(cfg),
                              split_hash=sh)
    tau_ok = {d: config.tau_tag(config.NAME_TO_CFG[d]) for d in ("DUKE", "METABRIC", "TCGA_BRCA", "METABRIC_sc5")}
    log = pd.read_csv(tmp_path / config.RECS_DIR / "run_log.csv", dtype=str, keep_default_na=False)
    for d in tau_ok:
        log.loc[log["dataset"] == d, "device"] = "cpu" + tau_ok[d]
    log.to_csv(tmp_path / config.RECS_DIR / "run_log.csv", index=False)
    got = {d: methods.reusable(d, "LR_Joint", splits, dict(config.NAME_TO_CFG[d], time_col="time",
                                                             event_col="event", treatment_col="chemotherapy"))
           for d in tau_ok}
    assert got == {"DUKE": set(), "METABRIC": set(), "TCGA_BRCA": set(), "METABRIC_sc5": {0}}


def test_tabsurv_runs_need_their_saved_predictions(tmp_path, monkeypatch):
    """A row of tabsurv_runs.csv is reused only with its saved predictions for this test split, from the same
    synthetic file, split files and kind of TabPFN: the published run log alone (a fresh copy of the repository)
    never stands in for a run."""
    import SynCARE_stage2 as S2
    monkeypatch.setattr(S2, "OUT_TABSURV", str(tmp_path))
    row = dict(source_mtime=0.0, fake_tabpfn=False, split_hash="hA")
    assert not S2.is_fresh(row, 0.0, "hA", False, S2.load_scores("DUKE", 0, "Real_train", "real", 3)[0] is not None)
    S2.save_scores("DUKE", 0, "Real_train", "real", np.array([0.1, -0.2, 0.3]), np.array([1, 0, 1]), 3, 0.0)
    saved = S2.load_scores("DUKE", 0, "Real_train", "real", 3)[0] is not None
    assert saved and S2.load_scores("DUKE", 0, "Real_train", "real", 4)[0] is None      # another test split
    assert S2.is_fresh(row, 0.0, "hA", False, saved)
    assert not S2.is_fresh(row, 0.0, "hB", False, saved)                               # other split files
    assert not S2.is_fresh(row, 0.0, "hA", True, saved)                                # stand-in TabPFN now
    assert not S2.is_fresh(row, 5.0, "hA", False, saved)                               # another synthetic file


def test_splits_are_compared_with_the_published_ones(tmp_path, monkeypatch):
    """prepare_splits.compare_with_published counts the splits whose fingerprint is the published one."""
    import prepare_splits
    ref = tmp_path / "split_fingerprints.csv"
    pd.DataFrame(dict(dataset=["DUKE", "DUKE"], split_idx=[0, 1], split_hash=["hSAME", "hPUB"],
                      n_train=[104, 102], n_test=[177, 179])).to_csv(ref, index=False)
    monkeypatch.setattr(prepare_splits, "split_file_hash", lambda ds, i: {0: "hSAME", 1: "hOTHER"}[i])
    monkeypatch.setattr(prepare_splits, "SPLITS_ROOT", str(tmp_path))
    d = tmp_path / "DUKE"
    d.mkdir()
    for part, n in (("train", 3), ("test", 2)):
        pd.DataFrame(dict(x=range(n))).to_csv(d / f"split_00_{part}.csv", index=False)
    cfgs = [config.NAME_TO_CFG["DUKE"], config.NAME_TO_CFG["TCGA_BRCA"]]
    assert prepare_splits.compare_with_published(cfgs, 2, path=str(ref)) == {"DUKE": (1, 2)}
    assert prepare_splits.compare_with_published(cfgs, 1, path=str(ref)) == {"DUKE": (1, 1)}
    assert prepare_splits.compare_with_published(cfgs, 2, path=str(tmp_path / "none.csv")) == {}


def test_report_formatting():
    import report
    assert report.f(-1.234) == "-1.2" and report.f(1.25, 2, True) == "+1.25" and report.f(np.nan) == "n/a"
    assert report.f(-0.04) == "0.0" and report.f(-0.04, 2) == "-0.04"                 # never "-0.0"
    assert report.fp_text(0.0421) == "0.042" and report.fp_text(0.0014) == "0.0014"
    assert report.fp_text(2e-5) == "2e-05" and report.fp_text(np.nan) == "n/a"
