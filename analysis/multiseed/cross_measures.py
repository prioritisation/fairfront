"""Change in every fairness measure when the forest is selected for one of them (exploratory).
Usage: python cross_measures.py WORK
Reads WORK/posthoc/diag (diagnostics.py), WORK/tables/tuned_setting.csv and WORK/tables/rules.csv; writes
WORK/tables/cross_measures.csv and WORK/tables/cross_measures.tex (Tables S12 and S13 of the Supplementary Material).
Stops if the targeted cells differ from rules.csv (Table 6 and Table S5). Test: corrected resampled t-test, with a
Holm correction over the 35 targeted cells (from rules.csv) or over the 210 untargeted cells of each rule."""
import glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

W = os.path.abspath(sys.argv[1])
KEY = ["dataset", "seed", "sim"]
DATASETS = [("compas", "COMPAS"), ("adult", "Adult"), ("hmda", "HMDA"), ("lsac_new", "LSAC"), ("tcred", "TCRED")]
MEASURES = [("accuracy_difference", r"Acc.\ diff."), ("statistical_parity", r"Stat.\ parity"), ("equal_opportunity", "Equal opp."),
            ("equalized_odds", r"Eq.\ odds"), ("fpr_difference", "FPR diff."), ("precision_difference", r"Prec.\ diff."),
            ("npv_difference", "NPV diff.")]
RULES = [("front1", "Front~1", "Table 6 of the paper", "tab:cross_f1"), ("fronts13", "Fronts~1--3", r"Table~\ref{tab:app_f13}", "tab:cross_f13")]
ms = [m for m, _ in MEASURES]

x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(W + "/posthoc/diag/*.csv.gz")) if ".part" not in f], ignore_index=True)
tuned = pd.read_csv(W + "/tables/tuned_setting.csv")[KEY + ["setting"]]
r = x[x.part == "rates"].merge(tuned, on=KEY + ["setting"])
r["target"] = r.target.fillna("").replace({"recall_difference": "npv_difference"})
base = r[r.rule == "constant"][KEY + ["base0", "base1"]]
r = r[r.rule != "constant"].drop(columns=["base0", "base1"]).merge(base, on=KEY)
for g in "01":                                            # every measure follows from base rate, TPR and FPR
    p, tpr, fpr = r["base" + g], r["tpr" + g], r["fpr" + g]
    r["pr" + g] = p * tpr + (1 - p) * fpr
    r["ppv" + g] = p * tpr / r["pr" + g]
    r["npv" + g] = (1 - p) * (1 - fpr) / (1 - r["pr" + g])
    r["acc" + g] = p * tpr + (1 - p) * (1 - fpr)
gap = lambda c: (r[c + "1"] - r[c + "0"]).abs()
values = [gap("acc"), gap("pr"), gap("tpr"), np.maximum(gap("tpr"), gap("fpr")), gap("fpr"), gap("ppv"), gap("npv")]
for m, v in zip(ms, values):
    r[m] = v
assert not r[ms].isna().any().any()
full = r[r.rule == "full"].set_index(KEY)[ms].sort_index()
fmean = full.groupby("dataset").mean()
stored = pd.read_csv(W + "/tables/rules.csv")
stored = stored[(stored.objective == "accuracy") & (stored.scores == "train")]
stored = stored.assign(rule=stored.rule.str.replace(" ", "~"))

out, tex = [], []
for rule, name, where, label in RULES:
    rows = []
    for (ds, tg), h in r[r.rule == rule].groupby(["dataset", "target"]):
        h = h.set_index(KEY)[ms].sort_index()
        d = h - full.loc[h.index]
        n = len(d)
        assert n == 150
        for m in ms:
            se = np.sqrt(d[m].var(ddof=1) * (1 / n + 0.25))
            rows.append((name, ds, tg, m, fmean.loc[ds, m], d[m].mean(), 2 * tdist.sf(abs(d[m].mean() / se), n - 1)))
    o = pd.DataFrame(rows, columns=["rule", "dataset", "selected_for", "measure", "forest_v", "delta", "p"])
    s = stored[stored.rule == name].set_index(["dataset", "metric"])
    on = o.selected_for == o.measure
    ref = s.loc[list(zip(o[on].dataset, o[on].measure))]
    assert on.sum() == 35 and np.allclose(o[on].delta, ref.d_vs_rf, atol=1e-9) and np.allclose(o[on].p, ref.p_vs_rf, atol=1e-9)
    o.loc[on, "p_holm"] = ref.p_vs_rf_holm.values
    off = o[~on].sort_values("p")
    k = len(off)
    assert k == 210
    o.loc[off.index, "p_holm"] = np.minimum(1, np.maximum.accumulate(off.p.values * (k - np.arange(k))))
    u = o[~on]
    print(f"{name}: untargeted cells {k}, significantly lower {((u.p_holm < .05) & (u.delta < 0)).sum()}, higher {((u.p_holm < .05) & (u.delta > 0)).sum()}")
    out.append(o)
    cell = {(a.dataset, a.selected_for, a.measure): (a.delta, a.p_holm) for a in o.itertuples()}
    L = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
         r"\caption{Change in each fairness measure when " + name + (" is" if rule == "front1" else " are") + " selected for one of them, against the full forest (tuned forest, accuracy "
         r"objective, trees scored on training rows, means over 150 splits; exploratory). Rows: the measure used for selection; the first row of each "
         r"dataset gives the violation of the full forest. Columns: the measure evaluated. Negative values are fairer. Shaded: the targeted measure, as in "
         + where + r". In bold with $^{*}$: $p<0.05$ in the corrected resampled $t$-test, after Holm correction over the 35 targeted cells or the 210 untargeted cells.}",
         r"\label{" + label + "}", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         "Dataset & Selected for & " + " & ".join(l for _, l in MEASURES) + r" \\"]
    for ds, dname in DATASETS:
        L += [r"\midrule", dname + " & Full forest & " + " & ".join(f"{fmean.loc[ds, m]:.3f}" for m in ms) + r" \\"]
        for tg, l in MEASURES:
            c = []
            for m in ms:
                d, p = cell[ds, tg, m]
                t = f"{d:.3f}".replace("-0.000", "0.000")
                t = r"\textbf{" + t + "}$^{*}$" if p < 0.05 else t
                c.append(r"\cellcolor{gray!15}" + t if tg == m else t)
            L.append(" & " + l + " & " + " & ".join(c) + r" \\")
    tex.append("\n".join(L + [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]))
pd.concat(out).to_csv(W + "/tables/cross_measures.csv", index=False)
open(W + "/tables/cross_measures.tex", "w", encoding="utf-8").write("\n\n".join(tex) + "\n")
