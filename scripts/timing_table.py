"""Computational-time table of the paper (Section 5.3), for all five datasets.

Reads the timing runs of the illustrative analyses (results_experiments/leaf5/timing: seed 20260930, 30 splits,
minimum leaf size 5, one core) at 200 trees with the accuracy objective, averaged over the seven fairness metrics
and the 30 splits. Standard forest: training plus its vote. Overhead: total time minus the standard forest, i.e.
scoring the trees on the training rows, building the fronts and choosing the trees (with their votes).

Usage: python timing_table.py [RESULTS_DIR] > table.tex
"""
import glob, json, statistics, sys
from pathlib import Path

D = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "results_experiments/leaf5/timing")
NAMES = [("compas", "COMPAS"), ("adult", "Adult"), ("hmda", "HMDA"), ("lsac_new", "LSAC"), ("tcred", "TCRED")]
RULES = [("fronts", 1, "Front 1"), ("fronts", 3, "Fronts 1--3"), ("percentage", 0.1, "Top 10\\%"), ("percentage", 0.5, "Top 50\\%")]

print(r"\begin{tabular}{lrrrr}")
print(r"\toprule")
print(r"Dataset & Full forest (s) & Scoring (s) & \multicolumn{2}{c}{Overhead (\%)} \\")
print(r" & & & " + " & ".join(lab for *_, lab in RULES[::3]) + r" \\")
print(r"\midrule")
for ds, name in NAMES:
    f = glob.glob(f"{D}/results_{ds}_*.json")
    assert len(f) == 1, (ds, f)
    d = json.load(open(f[0]))
    rr = [r for r in d["results"] if r["n_trees"] == 200 and r.get("performance_metric", "accuracy") == "accuracy"]
    m = lambda rows, k: statistics.mean(r[k] for r in rows)
    rf = m(rr, "mean_time_rf_s"); sc = m(rr, "mean_time_scoring_s")
    cells = []
    for sel, lev, lab in RULES[::3]:
        rows = [r for r in rr if r["selection"] == sel and (r["n_fronts"] == lev if sel == "fronts" else r["percentage"] == lev)]
        assert len(rows) == 7, (ds, sel, lev, len(rows))
        cells.append(100 * (m(rows, "mean_time_total_s") - rf) / rf)
    print(f"{name} & {rf:.2f} & {sc:.2f} & " + " & ".join(f"{c:.1f}" for c in cells) + r" \\")
print(r"\bottomrule")
print(r"\end{tabular}")
