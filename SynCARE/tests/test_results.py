"""The published results rebuild every reported table, number and claim exactly.

results/ holds the evaluation of the published run (per-cell metrics, tests, fidelity, Kaplan-Meier curves) and the
TabSurv run log, in the folders a run writes.  report.py turns them into every table, figure and number; this test
rebuilds them into a temporary folder and compares them with results/report: the numbers quoted in the text, the
summary and the index exactly, the tables and plotted data to 1e-9 (the last digits of a float in a CSV depend on
the numpy and pandas versions).  Figures (.pdf, .png) are only checked to exist: their bytes depend on the
matplotlib version and fonts.
"""
import math
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
REPORT = os.path.join(RESULTS, "report")
EXACT = ("syncare_numbers.csv",)                       # and every .md file


def _same_table(a, b):
    """Same columns and rows; numbers equal to a relative 1e-9, everything else exactly."""
    import pandas as pd
    A = pd.read_csv(a, dtype=str, keep_default_na=False)
    B = pd.read_csv(b, dtype=str, keep_default_na=False)
    if list(A.columns) != list(B.columns) or A.shape != B.shape:
        return False
    for c in A.columns:
        for x, y in zip(A[c], B[c]):
            if x == y:
                continue
            try:
                if not math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-12):
                    return False
            except ValueError:
                return False
    return True


@pytest.mark.skipif(not os.path.exists(os.path.join(RESULTS, "evaluation", "cells.csv")),
                    reason="results/evaluation/ not present")
def test_report_rebuilds_the_published_results(tmp_path):
    pytest.importorskip("matplotlib")
    env = dict(os.environ, SYNCARE_OUT_ROOT=RESULTS, MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, "report.py", "--out", str(tmp_path)], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    shipped = sorted(os.listdir(REPORT))
    assert sorted(os.listdir(tmp_path)) == shipped
    for f in shipped:
        if f.endswith(".md") or f in EXACT:
            with open(os.path.join(REPORT, f), "rb") as a, open(tmp_path / f, "rb") as b:
                assert a.read() == b.read(), f"{f} differs from results/report/{f}"
        elif f.endswith(".csv"):
            assert _same_table(os.path.join(REPORT, f), tmp_path / f), f"{f} differs from results/report/{f}"
    with open(os.path.join(REPORT, "syncare_summary.md")) as fh:
        summary = fh.read()
    assert "- [ ]" not in summary, "a claim of the text does not hold"


def test_published_split_fingerprints_match_the_results():
    """input/split_fingerprints.csv (what prepare_splits.py compares a reader's splits with) holds the split of
    every published TabSurv run."""
    pd = pytest.importorskip("pandas")
    ref_path = os.path.join(ROOT, "input", "split_fingerprints.csv")
    runs_path = os.path.join(RESULTS, "tabsurv", "tabsurv_runs.csv")
    if not os.path.exists(runs_path):
        pytest.skip("results/tabsurv/tabsurv_runs.csv not present")
    ref = pd.read_csv(ref_path, dtype={"split_hash": str})
    runs = pd.read_csv(runs_path, dtype={"split_hash": str})
    got = runs[["dataset", "split_idx", "split_hash"]].drop_duplicates()
    assert len(got) == len(ref) == 50
    m = got.merge(ref, on=["dataset", "split_idx"], suffixes=("", "_ref"))
    assert len(m) == 50 and (m["split_hash"] == m["split_hash_ref"]).all()
