"""LaTeX tables for the draft results section, straight from the aggregate.py CSV files (no hand-typed numbers).
Usage: python make_tables.py TABLES_DIR OUT_TEX"""
import sys, os
import numpy as np, pandas as pd

T, OUT = sys.argv[1], sys.argv[2]
DSN = {"compas": "COMPAS", "adult": "Adult", "hmda": "HMDA", "lsac_new": "LSAC", "tcred": "TCRED"}
MN = {"accuracy_difference": "Accuracy diff.", "statistical_parity": "Statistical parity",
      "equal_opportunity": "Equal opportunity", "equalized_odds": "Equalised odds",
      "fpr_difference": "FPR diff.", "precision_difference": "Precision diff.", "npv_difference": "NPV diff."}
SET = {"none": "No limit", "leaf5": "Leaf 5", "leaf25": "Leaf 25", "leaf100": "Leaf 100", "depth3": "Depth 3",
       "depth5": "Depth 5", "depth10": "Depth 10", "depth5_leaf5": "Depth 5, leaf 5"}
ORDER = list(SET)


def star(p):
    return "$^{*}$" if p < 0.05 else ""


def f(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}".replace("-0." + "0" * d, "0." + "0" * d)


def sig(x, p):
    """A change, in bold with a star when significant after correction."""
    return f"\\textbf{{{f(x)}}}{star(p)}" if p < 0.05 else f(x)


MARGIN = 0.01   # the one-point non-inferiority margin for accuracy, fixed in advance


def cost(c):
    """Accuracy cost, in bold when it is above the one-point margin."""
    return f"\\textbf{{{100 * c:.1f}}}" if c > MARGIN else f"{100 * c:.1f}"   # accuracy points


out = []
# ---- Table 1: primary cells (training scores); same layout for out-of-bag scores
for fname, rows_txt, lab, extra in (
        ("primary.csv", "trees scored on training rows", "tab:primary", ""),
        ("primary_oob.csv", "trees scored on their out-of-bag rows", "tab:primary_oob",
         " The forests and splits are the same as in Table~\\ref{tab:primary}; only the rows used to score the trees differ.")):
    if not os.path.exists(os.path.join(T, fname)):
        continue
    p = pd.read_csv(os.path.join(T, fname))
    L = [r"\begin{table*}[htbp]", r"\centering", r"\small",
         f"\\caption{{Front~1 against the full forest and against random subsets of the same size, on the tuned forest (accuracy objective, {rows_txt}). Means over 150 train-test splits (5 seeds $\\times$ 30 splits). Violations and accuracy are in absolute units; $\\Delta$ is Front~1 minus the comparison, so a negative $\\Delta$ violation means Front~1 is fairer. $^{{*}}$: $p<0.05$ in the corrected resampled $t$-test \\citep{{Nadeau2003InferenceError}} after Holm correction over the 35 cells. Acc.\\ cost: full-forest accuracy minus Front~1 accuracy, in accuracy points. $k$: mean number of trees kept by Front~1, out of 200. In bold: significant changes, and accuracy costs above one point (the non-inferiority margin).{extra}}}",
         f"\\label{{{lab}}}",
         r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r"Dataset & Fairness measure & $k$ & Forest viol. & Front~1 viol. & $\Delta$ vs forest & $\Delta$ vs random & Forest acc. & Acc.\ cost \\",
         r"\midrule"]
    for i, ds in enumerate(DSN):
        g = p[p.dataset == ds]
        for j, (_, r) in enumerate(g.iterrows()):
            L.append(f"{DSN[ds] if j == 0 else ''} & {MN[r.metric]} & {r.k:.1f} & {f(r.rf_v)} & {f(r.f1_v)} & "
                     f"{sig(r.d_vs_rf, r.p_vs_rf_holm)} & {sig(r.d_vs_rand, r.p_vs_rand_holm)} & "
                     f"{f(r.rf_acc)} & {cost(-r.d_acc)} \\\\")
        if i < len(DSN) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out += L

# ---- Table 2: baselines
b = pd.read_csv(os.path.join(T, "s3_baselines.csv"))
BN = {"hardt_oob": "Group thresholds", "reweigh": "Reweighing"}
b = b[b.baseline.isin(BN)]
L = [r"\begin{table*}[htbp]", r"\centering", r"\small",
     r"\caption{Front~1 against two established methods on the same tuned forest and the same splits (accuracy objective). Group thresholds: \citet{Hardt2016EqualityLearning}, fitted on out-of-bag vote shares, available for four measures. Reweighing: \citet{Kamiran2012DataPreprocessing}, same bootstrap samples and tree seeds. Dominates: share of splits where Front~1 is at least as good on both accuracy and violation and better on one; Dominated: the reverse.}",
     r"\label{tab:baselines}",
     r"\begin{tabular}{lllrrrrrr}", r"\toprule",
     r"Dataset & Fairness measure & Method & Front~1 acc. & Method acc. & Front~1 viol. & Method viol. & Dominates & Dominated \\",
     r"\midrule"]
for i, ds in enumerate(DSN):
    g = b[b.dataset == ds]
    first = True
    for m in MN:
        for _, r in g[g.metric == m].sort_values("baseline").iterrows():
            L.append(f"{DSN[ds] if first else ''} & {MN[m]} & {BN[r.baseline]} & {f(r.f1_acc)} & {f(r.base_acc)} & "
                     f"{f(r.f1_v)} & {f(r.base_v)} & {r.f1_dominates:.2f} & {r.f1_dominated:.2f} \\\\")
            first = False
    if i < len(DSN) - 1:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
out += L

# ---- Appendix tables: every fixed tree setting, Front 1, accuracy objective
a = pd.read_csv(os.path.join(T, "appendix_all_cells.csv"))
a = a[(a.objective == "accuracy") & (a.selection == "fronts") & (a.level == 1.0)]
for col, pcol, title, lab in (("d_vs_rf", "p_vs_rf_bh", "the full forest", "tab:app_vs_forest"),
                              ("d_vs_rand", "p_vs_rand_bh", "random subsets of the same size", "tab:app_vs_random")):
    L = [r"\begin{table*}[htbp]", r"\centering", r"\footnotesize",
         f"\\caption{{Sensitivity to the tree setting: test violation of Front~1 minus that of {title} (accuracy objective, trees scored on training rows, 150 splits per cell). Negative values favour Front~1. $^{{*}}$: $p<0.05$ in the corrected resampled $t$-test after Benjamini and Hochberg correction over all 3360 cells of the full grid (8 settings, 2 objectives, 6 selection rules, 5 datasets, 7 metrics).}}",
         f"\\label{{{lab}}}",
         r"\begin{tabular}{ll" + "r" * len(ORDER) + "}", r"\toprule",
         "Dataset & Measure & " + " & ".join(SET[s] for s in ORDER) + r" \\", r"\midrule"]
    for i, ds in enumerate(DSN):
        for j, m in enumerate(MN):
            cells = []
            for s in ORDER:
                r = a[(a.dataset == ds) & (a.metric == m) & (a.setting == s)].iloc[0]
                cells.append(f"{r[col]:.3f}{star(r[pcol])}")
            L.append(f"{DSN[ds] if j == 0 else ''} & {MN[m]} & " + " & ".join(cells) + r" \\")
        if i < len(DSN) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    out += L

# ---- tuned setting counts
tu = pd.read_csv(os.path.join(T, "tuned_setting.csv"))
c = tu.groupby("dataset").setting.value_counts().unstack(fill_value=0).reindex(columns=ORDER, fill_value=0)
L = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
     r"\caption{Tree setting chosen by the tuning rule (highest out-of-bag accuracy of the standard forest), as the number of the 150 splits per dataset.}",
     r"\label{tab:tuned}", r"\begin{tabular}{l" + "r" * len(ORDER) + "}", r"\toprule",
     "Dataset & " + " & ".join(SET[s] for s in ORDER) + r" \\", r"\midrule"]
for ds in DSN:
    L.append(f"{DSN[ds]} & " + " & ".join(str(int(c.loc[ds, s])) for s in ORDER) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
out += L

open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(out))
print("written", OUT)
