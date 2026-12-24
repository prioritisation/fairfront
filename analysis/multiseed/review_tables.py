"""Supplementary tables from results already computed.
Usage: python review_tables.py [WORK]   (after aggregate.py, extra_summary.py and diagnostics_summary.py)
WORK holds posthoc/train and tables/. Outputs: tables/controls.csv, tables/seed_replication.csv,
tables/extra_summary_table.csv, tables/agreement_bins.csv, tables/front_size.csv and tables/supp_review.tex
(five LaTeX tables for the Supplementary Material).

1. Front 1 against the same-size controls (most accurate trees, fairest trees, random subsets): mean
   violation and accuracy cost against the full forest, per cell (tuned forest, accuracy objective).
2. Replication across the five base seeds: mean difference of Front 1 from the full forest and from random
   subsets within each seed (30 splits), and the number of seeds with a negative mean (Front 1 fairer).
3. Further comparisons of Section 5.8 (extra_cells.csv): per method and parameter, mean difference from
   Front 1 in violation and accuracy over the cells, and the number of cells significantly fairer or less
   fair than Front 1 (Holm over the cells of each method and parameter).
4. Agreement between training and held-out tree scores (diag_check.csv, 280 cases): the gain of Front 1 on
   one half of the test rows, by the agreement measured on the other half.
5. Mean number of trees in Front 1 by tree setting and dataset (appendix_all_cells.csv, accuracy objective,
   mean over the seven measures).
"""
import glob, os, sys
WORK = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
os.chdir(WORK)
import numpy as np, pandas as pd

DS = ["compas", "adult", "hmda", "lsac_new", "tcred"]
FAIR = ["accuracy_difference", "statistical_parity", "equal_opportunity", "equalized_odds",
        "fpr_difference", "precision_difference", "recall_difference"]
NAME = {"compas": "COMPAS", "adult": "Adult", "hmda": "HMDA", "lsac_new": "LSAC", "tcred": "TCRED"}
MNAME = {"accuracy_difference": "Accuracy diff.", "statistical_parity": "Statistical parity",
         "equal_opportunity": "Equal opportunity", "equalized_odds": "Equalised odds", "fpr_difference": "FPR diff.",
         "precision_difference": "Precision diff.", "recall_difference": "NPV diff.", "npv_difference": "NPV diff."}
ORDER = ["none", "leaf5", "leaf25", "leaf100", "depth3", "depth5", "depth10", "depth5_leaf5"]
SNAME = {"none": "No limit", "leaf5": "Leaf 5", "leaf25": "Leaf 25", "leaf100": "Leaf 100", "depth3": "Depth 3",
         "depth5": "Depth 5", "depth10": "Depth 10", "depth5_leaf5": "Depth 5, leaf 5"}
KEY = ["dataset", "seed", "sim"]


def load(pattern):
    parts = []
    for f in sorted(glob.glob(pattern)):
        if os.path.getsize(f) <= 30:
            continue
        try:
            parts.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:
            pass
    return pd.concat(parts, ignore_index=True)


def table(caption, label, colspec, header, rows):
    return "\n".join([r"\begin{table}[htbp]", r"\centering", r"\small", r"\caption{" + caption + "}", r"\label{" + label + "}",
                      r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{" + colspec + "}", r"\toprule",
                      header + r" \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""])


tr = load("posthoc/train/*.csv.gz")
tu = pd.read_csv("tables/tuned_setting.csv")
K4 = KEY + ["setting"]
pa = tr[(tr.method == "pareto") & (tr.objective == "accuracy") & (tr.selection == "fronts") & np.isclose(tr.level, 1)].merge(tu, on=K4)
rf = tr[tr.method == "rf"].merge(tu, on=K4)
pa = pa.merge(rf[KEY + ["accuracy"] + FAIR], on=KEY, suffixes=("", "_rf"))
pa["v"] = [r[t] for _, r in pa.iterrows() for t in [r.target]]
pa["v_rf"] = [r[t + "_rf"] for _, r in pa.iterrows() for t in [r.target]]
tex = []

# ---- 1. same-size controls
g = pa.groupby(["dataset", "target"]).agg(
    rf_v=("v_rf", "mean"), f1_v=("v", "mean"), topperf_v=("topperf_target", "mean"), topfair_v=("topfair_target", "mean"),
    rand_v=("rand_target", "mean"), rf_acc=("accuracy_rf", "mean"), f1_acc=("accuracy", "mean"),
    topperf_acc=("topperf_accuracy", "mean"), topfair_acc=("topfair_accuracy", "mean"), rand_acc=("rand_accuracy", "mean")).reset_index()
for c in ("f1", "topperf", "topfair", "rand"):
    g[c + "_cost"] = 100 * (g.rf_acc - g[c + "_acc"])
g.to_csv("tables/controls.csv", index=False)
rows = []
for i, ds in enumerate(DS):
    if i:
        rows.append(r"\midrule")
    for j, fm in enumerate(FAIR):
        r = g[(g.dataset == ds) & (g.target == fm)].iloc[0]
        rows.append(f"{NAME[ds] if j == 0 else ''} & {MNAME[fm]} & {r.rf_v:.3f} & {r.f1_v:.3f} & {r.topperf_v:.3f} & {r.topfair_v:.3f} & {r.rand_v:.3f} & "
                    f"{r.f1_cost:.1f} & {r.topperf_cost:.1f} & {r.topfair_cost:.1f} & {r.rand_cost:.1f} \\\\")
tex.append(table(
    r"Front~1 against same-size controls on the tuned forest (accuracy objective, means over 150 splits): the same number of trees with the best accuracy score (Most acc.), with the best fairness score (Fairest) and drawn at random (Random, mean of 100 draws per split). Violation: targeted fairness violation on the test rows. Cost: full-forest accuracy minus the accuracy of the forest, in accuracy points.",
    "tab:controls", "llrrrrrrrrr",
    r"Dataset & Fairness measure & \multicolumn{5}{c}{Violation} & \multicolumn{4}{c}{Accuracy cost (points)} \\ & & Full & Front~1 & Most acc. & Fairest & Random & Front~1 & Most acc. & Fairest & Random",
    rows))
print("controls: Front 1 fairer than most accurate in", int((g.f1_v < g.topperf_v).sum()), "of 35; fairest fairer than Front 1 in",
      int((g.topfair_v < g.f1_v).sum()), "| HMDA random-subset cost", g[g.dataset == "hmda"].rand_cost.round(2).tolist())

# ---- 2. replication across seeds
pa["d_rf"] = pa.v - pa.v_rf
pa["d_rand"] = pa.v - pa.rand_target
s = pa.groupby(["dataset", "target", "seed"]).agg(d_rf=("d_rf", "mean"), d_rand=("d_rand", "mean")).reset_index()
s.to_csv("tables/seed_replication.csv", index=False)
prim = pd.read_csv("tables/primary.csv")
rows = []
for i, ds in enumerate(DS):
    if i:
        rows.append(r"\midrule")
    for j, fm in enumerate(FAIR):
        q = s[(s.dataset == ds) & (s.target == fm)]
        lab = "npv_difference" if fm == "recall_difference" else fm
        p = prim[(prim.dataset == ds) & (prim.metric.isin([fm, lab]))].iloc[0]
        star_rf = "$^{*}$" if (p.p_vs_rf_holm < 0.05 and p.d_vs_rf < 0) else ""
        star_rd = "$^{*}$" if (p.p_vs_rand_holm < 0.05 and p.d_vs_rand < 0) else ""
        rows.append(f"{NAME[ds] if j == 0 else ''} & {MNAME[fm]} & {p.d_vs_rf:.3f}{star_rf} & {int((q.d_rf < 0).sum())} & "
                    f"{q.d_rf.min():.3f} to {q.d_rf.max():.3f} & {p.d_vs_rand:.3f}{star_rd} & {int((q.d_rand < 0).sum())} & "
                    f"{q.d_rand.min():.3f} to {q.d_rand.max():.3f} \\\\")
tex.append(table(
    r"Replication of the main comparison across the five base seeds (Front~1, tuned forest, accuracy objective, 30 splits per seed). $\Delta$: Front~1 minus the comparison, over all 150 splits ($^{*}$: significant after Holm correction, as in Table~6 of the paper). Seeds: number of the 5 seeds with a negative mean difference (Front~1 fairer). Range: smallest and largest mean difference over the seeds.",
    "tab:seeds", "llrrrrrr",
    r"Dataset & Fairness measure & $\Delta$ vs full & Seeds & Range & $\Delta$ vs random & Seeds & Range",
    rows))
sig = prim[(prim.p_vs_rand_holm < 0.05) & (prim.d_vs_rand < 0)]
n5 = 0
for _, p in sig.iterrows():
    fm = "recall_difference" if p.metric == "npv_difference" else p.metric
    n5 += int((s[(s.dataset == p.dataset) & (s.target == fm)].d_rand < 0).sum() == 5)
print("seeds: of", len(sig), "cells significant against random,", n5, "are negative in all five seeds;",
      "cells negative vs random in all 5 seeds overall:", int((s.groupby(["dataset", "target"]).d_rand.apply(lambda x: (x < 0).sum()) == 5).sum()), "of 35")

# ---- 3. further comparisons of Section 5.8
ex = pd.read_csv("tables/extra_cells.csv")
NAMEX = {"rank": "Weighted score, $w={}$", "greedy": r"Greedy selection, $\lambda={}$", "dthr": r"Deterministic thresholds, $\varepsilon={}$"}
summ = (ex.groupby(["method", "param"]).apply(lambda d: pd.Series(dict(
    cells=len(d), dv=d.d_v_f1.mean(), dacc=100 * d.d_acc_f1.mean(),
    fairer=int(((d.p_v_f1_holm < 0.05) & (d.d_v_f1 < 0)).sum()), less_fair=int(((d.p_v_f1_holm < 0.05) & (d.d_v_f1 > 0)).sum()))),
    include_groups=False).reset_index())
summ.to_csv("tables/extra_summary_table.csv", index=False)
rows = []
for meth in ("rank", "greedy", "dthr"):
    t = summ[summ.method == meth].sort_values("param")
    if meth != "rank":
        rows.append(r"\midrule")
    for _, r in t.iterrows():
        par = f"{r.param:g}"
        rows.append(f"{NAMEX[meth].format(par)} & {int(r.cells)} & {r.dv:.4f} & {r.dacc:.2f} & {int(r.fairer)} & {int(r.less_fair)} \\\\")
tex.append(table(
    r"Further comparisons of Section~5.8 of the paper, against Front~1 on the same tuned forests and splits (accuracy objective; exploratory). Weighted score: trees ranked by $(1-w)\,a_k - w\,f_k$ on scaled scores, as many trees as Front~1. Greedy selection: forward selection of the subset with the best training accuracy minus $\lambda$ times its training violation, as many trees as Front~1. Deterministic thresholds: one threshold per group on the vote share, chosen on out-of-bag vote shares for the highest accuracy with a violation of at most $\varepsilon$ (cells where no pair of thresholds meets $\varepsilon$ are left out). $\Delta$ viol.\ and $\Delta$ acc.: mean over the cells of the method minus Front~1 (accuracy in points). Fairer, less fair: cells significantly fairer or less fair than Front~1 (corrected resampled $t$-test, Holm over the cells of each row).",
    "tab:extra", "lrrrrr", r"Method & Cells & $\Delta$ viol. & $\Delta$ acc. & Fairer & Less fair", rows))

# ---- 4. agreement bins (split-half analysis)
dc = pd.read_csv("tables/diag_check.csv")
bins = [(-1.0, 0.1, r"$\le 0.1$"), (0.1, 0.3, "0.1 to 0.3"), (0.3, 0.6, "0.3 to 0.6"), (0.6, 1.01, r"$> 0.6$")]
rows, out = [], []
for lo, hi, lab in bins:
    d = dc[(dc.rho_A > lo) & (dc.rho_A <= hi)]
    out.append(dict(bin=lab, cases=len(d), fairer=int((d.gain_full_B < 0).sum()), mean_change=d.gain_full_B.mean(),
                    mean_change_vs_random=d.gain_rand_B.mean()))
    rows.append(f"{lab} & {len(d)} & {int((d.gain_full_B < 0).sum())} & {d.gain_full_B.mean():.3f} & {d.gain_rand_B.mean():.3f} \\\\")
pd.DataFrame(out).to_csv("tables/agreement_bins.csv", index=False)
tex.append(table(
    r"Agreement between training and held-out tree scores and the gain of Front~1, over 5 datasets, 8 tree settings and 7 measures (280 cases; means over 150 splits; exploratory). The test rows of each split are divided into two halves: agreement is the rank correlation, over the 200 trees, between the violation of each tree on the training rows and on half A; the change is that of Front~1 against the full forest and against random subsets of the same size on half B (negative is fairer).",
    "tab:agreement", "lrrrr", r"Agreement (half A) & Cases & Front~1 fairer than full & Mean change vs full & Mean change vs random", rows))
print("agreement bins:", out)

# ---- 5. size of Front 1 by tree setting
ap = pd.read_csv("tables/appendix_all_cells.csv")
ap = ap[(ap.objective == "accuracy") & (ap.selection == "fronts") & np.isclose(ap.level, 1)]
fs = ap.groupby(["setting", "dataset"]).k.mean().unstack().reindex(index=ORDER, columns=DS)
fs.to_csv("tables/front_size.csv")
rows = [f"{SNAME[st]} & " + " & ".join(f"{fs.loc[st, ds]:.1f}" for ds in DS) + r" \\" for st in ORDER]
tex.append(table(
    r"Mean number of trees in Front~1, out of 200, by tree setting and dataset (accuracy objective, trees scored on training rows, mean over the 7 measures and 150 splits).",
    "tab:frontsize", "lrrrrr", "Tree setting & " + " & ".join(NAME[d] for d in DS), rows))
print(fs.round(1).to_string())

open("tables/supp_review.tex", "w").write("\n".join(tex))
print("wrote tables/supp_review.tex")
