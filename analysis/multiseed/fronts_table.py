"""Fronts 1, 1-2, 1-3 on the tuned forest (accuracy objective, training scores, 150 splits), all 5 datasets x 7 metrics.
Holm over the 35 cells within each front level, as in the main table. Writes tables/fronts.csv and tables/fronts_table.tex.
Usage: python fronts_table.py [WORK]  (after aggregate.py)
WORK is the folder holding posthoc/ (inputs) and tables/ (outputs); default: the current folder."""
import io, contextlib, runpy, os, sys
from pathlib import Path
WORK = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
os.chdir(WORK)
sys.argv[1:] = [WORK]  # aggregate.py reads the same WORK
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(Path(__file__).resolve().parent / "aggregate.py"))
table, tr = g["table"], g["tr"]

rows = []
for L in (1.0, 2.0, 3.0):
    t = table(tr, tr, level=L)
    t["level"] = L
    rows.append(t)
a = pd.concat(rows, ignore_index=True)
a.to_csv("tables/fronts.csv", index=False)

DSN = {"compas": "COMPAS", "adult": "Adult", "hmda": "HMDA", "lsac_new": "LSAC", "tcred": "TCRED"}
LN = {1.0: "Front 1", 2.0: "Fronts 1--2", 3.0: "Fronts 1--3"}
out = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
       r"\caption{Front Strategy with one, two and three fronts on the tuned forest (accuracy objective, trees scored on training rows, 150 splits). Each row averages the 7 fairness metrics, with selection done separately for each metric. $k$: mean number of trees kept out of 200. Acc.\ cost: full-forest accuracy minus ensemble accuracy, in accuracy points. $\Delta$ viol.: mean change in violation against the full forest (negative is fairer). Lower / higher: number of the 7 metrics with a significantly lower / higher violation than the full forest ($p<0.05$, corrected resampled $t$-test, Holm correction over the 35 cells of each row group).}",
       r"\label{tab:fronts}", r"\begin{tabular}{llrrrrr}", r"\toprule",
       r"Dataset & Selection & $k$ & Acc.\ cost & $\Delta$ viol. & Lower & Higher \\", r"\midrule"]
pd.set_option("display.width", 200)
for i, ds in enumerate(DSN):
    for j, L in enumerate(LN):
        c = a[(a.dataset == ds) & (a.level == L)]
        sig = c.p_vs_rf_holm < 0.05
        lo, hi = int((sig & (c.d_vs_rf < 0)).sum()), int((sig & (c.d_vs_rf > 0)).sum())
        line = (f"{DSN[ds] if j == 0 else ''} & {LN[L]} & {c.k.mean():.1f} & {100 * -c.d_acc.mean():.2f} & "
                f"{c.d_vs_rf.mean():.4f} & {lo} & {hi} \\\\")
        out.append(line)
        print(ds, LN[L], f"k {c.k.mean():.1f} cost {100 * -c.d_acc.mean():.2f} dviol {c.d_vs_rf.mean():+.4f} lower {lo} higher {hi}",
              " per-metric d:", " ".join(f"{x:+.3f}" for x in c.d_vs_rf))
    if i < len(DSN) - 1:
        out.append(r"\midrule")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
open("tables/fronts_table.tex", "w").write("\n".join(out))
