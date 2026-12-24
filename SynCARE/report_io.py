"""
report_io.py  —  how every result file of report.py is written

  table    {stem}.csv                           the table, as numbers
  figure   {stem}.pdf + {stem}.png + {stem}.csv the figure, and the data it plots
  INDEX.md lists every file with what it is and what the columns of each table are, and says how the
           recommenders are coded.
"""
import os
import re

import pandas as pd

from config import OUT_REP

DESCRIPTIONS = [
    (r"^syncare_table_cohorts$", "Cohorts: patients, treated patients and events per receptor subtype; training and "
                                 "test splits; how often an arm was sparse"),
    (r"^syncare_table_fidelity$", "Stage 1: SynCARE vs the 8 baseline generators within the receptor subtypes, "
                                  "ablations A1-A3, the real held-out reference"),
    (r"^syncare_table_rec$", "Stage 2, scenario A: every recommender's RMST difference, gain over random advice and "
                             "share advised (all subtype cohorts and those with a sparse arm)"),
    (r"^syncare_table_rec_cohorts$", "Stage 2, scenario A: SynCARE, TabSurv and Treat none per cohort and subtype"),
    (r"^syncare_table_hypotheses$", "The hypotheses H1 and H2 in scenarios A and B: Wilcoxon over units, Holm, "
                                    "Nadeau-Bengio intervals per cohort"),
    (r"^syncare_table_ablation$", "Ablations of SynCARE (subtypes with a sparse arm, scenario A)"),
    (r"^syncare_table_scarcity$", "Scenario B: METABRIC with 5 or 10 treated patients per training subtype"),
    (r"^syncare_fig_fidelity$", "Stage 1: fidelity metrics per generator"),
    (r"^syncare_fig_rec$", "Stage 2: RMST difference against gain over random advice, every recommender"),
    (r"^syncare_fig_hypotheses$", "H1 and H2: paired differences per cohort x split unit"),
    (r"^syncare_fig_margin$", "Decision margin: share advised, RMST difference and gain, SynCARE vs TabSurv"),
    (r"^syncare_fig_km$", "Kaplan-Meier curves of matched and unmatched patients, SynCARE vs TabSurv"),
    (r"^syncare_fidelity_tests$", "Stage 1: each generator and ablation against SynCARE per fidelity metric "
                                  "(difference > 0: SynCARE closer; Wilcoxon over cohort x split units, Holm "
                                  "within each family)"),
    (r"^syncare_reuse$", "Stage 2, scenario A: synthetic rows added to the sparse arms and rows repeated, per "
                         "generator (TabSurv run log)"),
    (r"^syncare_summary_A$", "Stage 2, scenario A: every recommender's means over the subtype cohorts (all, and "
                             "those with a sparse arm)"),
    (r"^syncare_summary_B$", "Stage 2, scenario B: every recommender's means over the subtype cohorts"),
    (r"^syncare_numbers$", "every number quoted in the text (key, value)"),
    (r"^syncare_summary$", "the results in brief, and a check of the claims of the text"),
]


def _ensure(out):
    os.makedirs(out, exist_ok=True)
    return out


def write_csv(df, path):
    _ensure(os.path.dirname(path) or ".")
    tmp = f"{path}.{os.getpid()}.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def write_text(text, path):
    _ensure(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text if text.endswith("\n") else text + "\n")


NOTES = {}                                   # stem -> what the table's columns are (for INDEX.md)


def write_table(stem, data, out=OUT_REP, note=""):
    """{stem}.csv; the note on its columns goes into INDEX.md."""
    _ensure(out)
    write_csv(pd.DataFrame(data), os.path.join(out, f"{stem}.csv"))
    if note:
        NOTES[stem] = note


def write_figure(fig, stem, data, out=OUT_REP, dpi=300):
    """{stem}.pdf, {stem}.png and the plotted data {stem}.csv."""
    _ensure(out)
    fig.savefig(os.path.join(out, f"{stem}.pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(os.path.join(out, f"{stem}.png"), dpi=dpi, bbox_inches="tight")
    write_csv(pd.DataFrame(data), os.path.join(out, f"{stem}.csv"))


def describe(stem):
    for pat, d in DESCRIPTIONS:
        if re.search(pat, stem):
            return d
    return ""


def write_index(out=OUT_REP, banner="", footer=""):
    """INDEX.md: every file with what it is (a table also with what its columns are), then the footer; a smoke
    test says so."""
    rows = []
    for f in sorted(os.listdir(out)):
        stem, ext = os.path.splitext(f)
        if ext in (".csv", ".pdf", ".png", ".md") and f != "INDEX.md":
            d = describe(stem)
            if ext == ".csv" and NOTES.get(stem):
                d = f"{d}. {NOTES[stem]}"
            rows.append(f"| {f} | {d.replace('|', chr(92) + '|')} |")          # a | would end the cell
    head = "# SynCARE results (report.py)\n\n" + (f"**{banner}**\n\n" if banner else "")
    foot = f"\n\n{footer}" if footer else ""
    write_text(head + "| file | what it is |\n|---|---|\n" + "\n".join(rows) + foot, os.path.join(out, "INDEX.md"))
