"""Compact main-text Table 6 (tab:primary) and the per-cell appendix tables.

Every selection rule on the tuned forest (training scores), the balanced-accuracy objective, and
out-of-bag scores, each against the full forest and against random subsets of the same size.
Front 1 with the accuracy objective is the pre-registered main analysis; the other rules and the
balanced-accuracy objective are secondary. Holm correction over the 35 cells of each table.

Usage: python appendix_tables.py [WORK] [OUT_TEX]   (after aggregate.py)
WORK holds posthoc/ (inputs) and tables/ (outputs); default: the current folder.
Writes WORK/tables/rules.csv and OUT_TEX (default WORK/tables/appendix_tables.tex).
"""
import contextlib, io, os, runpy, sys
from pathlib import Path
import pandas as pd

WORK = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(WORK, "tables", "appendix_tables.tex")
os.chdir(WORK)
sys.argv[1:] = [WORK]                       # aggregate.py reads the same WORK
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(Path(__file__).resolve().parent / "aggregate.py"))
table, tr, oo = g["table"], g["tr"], g["oo"]

DSN = {"compas": "COMPAS", "adult": "Adult", "hmda": "HMDA", "lsac_new": "LSAC", "tcred": "TCRED"}
MN = {"accuracy_difference": "Acc.\\ diff.", "statistical_parity": "Stat.\\ parity",
      "equal_opportunity": "Equal opp.", "equalized_odds": "Eq.\\ odds", "fpr_difference": "FPR diff.",
      "precision_difference": "Prec.\\ diff.", "npv_difference": "NPV diff."}
MARGIN = 0.01                                # one accuracy point, the non-inferiority margin

RULES = [("fronts", 1.0, "Front~1"), ("fronts", 2.0, "Fronts 1--2"), ("fronts", 3.0, "Fronts 1--3"),
         ("percentage", 0.1, "Top 10\\%"), ("percentage", 0.3, "Top 30\\%"), ("percentage", 0.5, "Top 50\\%")]

parts = []
for sel, lv, name in RULES:
    t = table(tr, tr, selection=sel, level=lv)
    parts.append(t.assign(analysis="rule", rule=name, objective="accuracy", scores="train"))
parts.append(table(tr, tr, objective="balanced_accuracy").assign(analysis="objective", rule="Front~1",
                                                                  objective="balanced_accuracy", scores="train"))
parts.append(table(oo, tr).assign(analysis="oob", rule="Front~1", objective="accuracy", scores="oob"))
allt = pd.concat(parts, ignore_index=True)
allt.to_csv(os.path.join(WORK, "tables", "rules.csv"), index=False)


def f(x):
    return "--" if pd.isna(x) else f"{x:.3f}".replace("-0.000", "0.000")


def sig(x, p):
    return f"\\textbf{{{f(x)}}}$^{{*}}$" if p < 0.05 else f(x)


def cost(c):
    return f"\\textbf{{{100 * c:.1f}}}" if c > MARGIN else f"{100 * c:.1f}"   # accuracy points


def compact(t, caption, label, placement="table"):
    """One block per dataset: trees kept, change against the forest and against random
    subsets, and accuracy cost, with the seven metrics as columns."""
    L = [f"\\begin{{{placement}}}[htbp]", r"\centering", r"\footnotesize",
         f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         r"\begin{adjustbox}{max width=\textwidth}",
         r"\begin{tabular}{ll" + "r" * len(MN) + "}", r"\toprule",
         "Dataset & & " + " & ".join(MN.values()) + r" \\", r"\midrule"]
    for i, ds in enumerate(DSN):
        g = t[t.dataset == ds].set_index("metric").reindex(list(MN))
        L.append(f"{DSN[ds]} & $k$ & " + " & ".join(f"{v:.1f}" for v in g.k) + r" \\")
        L.append(r" & $\Delta$ vs forest & " + " & ".join(sig(r.d_vs_rf, r.p_vs_rf_holm) for _, r in g.iterrows()) + r" \\")
        L.append(r" & $\Delta$ vs random & " + " & ".join(sig(r.d_vs_rand, r.p_vs_rand_holm) for _, r in g.iterrows()) + r" \\")
        L.append(r" & Acc.\ cost & " + " & ".join(cost(-r.d_acc) for _, r in g.iterrows()) + r" \\")
        if i < len(DSN) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", f"\\end{{{placement}}}", ""]
    return "\n".join(L)


COMMON = ("Means over 150 train-test splits (5 seeds $\\times$ 30). $k$: mean number of trees kept, out of 200. "
          "$\\Delta$: selected forest minus the comparison, in absolute units, so a negative $\\Delta$ means "
          "the selected forest is fairer. Acc.\\ cost: full-forest accuracy minus selected-forest accuracy, in accuracy points. "
          "In bold: changes with $p<0.05$ in the corrected resampled $t$-test \\citep{Nadeau2003InferenceError} "
          "after Holm correction over the 35 cells of this table ($^{*}$), and accuracy costs above one point "
          "(the non-inferiority margin).")

out = []
pick = lambda a, r: allt[(allt.analysis == a) & (allt.rule == r)]
out.append(compact(pick("rule", "Front~1"),
                   "Front~1 against the full forest and against random subsets of the same size, on the tuned "
                   "forest (accuracy objective, trees scored on training rows; the main analysis). " + COMMON
                   + " Full values: Table~\\ref{tab:app_primary}.", "tab:primary"))
for name, lab in (("Fronts 1--2", "tab:app_f12"), ("Fronts 1--3", "tab:app_f13"), ("Top 10\\%", "tab:app_p10"),
                  ("Top 30\\%", "tab:app_p30"), ("Top 50\\%", "tab:app_p50")):
    out.append(compact(pick("rule", name),
                       f"{name} against the full forest and against random subsets of the same size, on the tuned "
                       f"forest (accuracy objective, trees scored on training rows; secondary analysis). " + COMMON, lab))
out.append(compact(pick("objective", "Front~1"),
                   "Front~1 with the balanced-accuracy objective against the full forest and against random subsets "
                   "of the same size, on the tuned forest (trees scored on training rows; secondary analysis). "
                   + COMMON + " The accuracy cost is in points of plain accuracy.", "tab:app_ba"))
out.append(compact(pick("oob", "Front~1"),
                   "Front~1 with trees scored on their out-of-bag rows, against the full forest and against random "
                   "subsets of the same size, on the same tuned forests and splits as Table~\\ref{tab:primary} "
                   "(accuracy objective). " + COMMON, "tab:primary_oob"))
Path(OUT).write_text("\n".join(out), encoding="utf-8")

print("written", OUT)
summary = (allt.assign(sig_rf=(allt.p_vs_rf_holm < 0.05) & (allt.d_vs_rf < 0),
                       worse_rf=(allt.p_vs_rf_holm < 0.05) & (allt.d_vs_rf > 0),
                       sig_rand=(allt.p_vs_rand_holm < 0.05) & (allt.d_vs_rand < 0),
                       worse_rand=(allt.p_vs_rand_holm < 0.05) & (allt.d_vs_rand > 0),
                       over_margin=-allt.d_acc > MARGIN)
           .groupby(["analysis", "rule"], sort=False)[["k", "sig_rf", "worse_rf", "sig_rand", "worse_rand", "over_margin"]]
           .agg({"k": ["min", "max"], "sig_rf": "sum", "worse_rf": "sum", "sig_rand": "sum", "worse_rand": "sum", "over_margin": "sum"}))
print(summary.to_string())
for (a, r), grp in allt.groupby(["analysis", "rule"], sort=False):
    s = grp[(grp.p_vs_rf_holm < 0.05) & (grp.d_vs_rf < 0)]
    print(a, r, "fairer than forest:", ", ".join(f"{d}/{m}" for d, m in zip(s.dataset, s.metric)))
