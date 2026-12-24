"""Comparison of the fairlearn ExponentiatedGradient baseline (fairlearn_eg.py) with the full forest,
Front 1, group thresholds and reweighing, on the same tuned forests and splits (accuracy objective).
Exploratory: not in the analysis plan.

Usage: python fairlearn_summary.py [WORK]
WORK holds posthoc/train, posthoc/reweigh (as for aggregate.py), results_fairlearn/ (run_fairlearn.sh)
and tables/tuned_setting.csv (aggregate.py). Output: tables/fairlearn_cells.csv and a printed summary.

For each dataset, fairness measure (the five that fairlearn supports) and fairlearn prediction
(eg_det: deterministic, positive when the probability of a positive is at least 0.5; eg_rand: the
randomised classifier that the method returns), per split: accuracy and the targeted violation of
fairlearn, the full forest, Front 1, group thresholds (out-of-bag fit, where available) and reweighing.
Reported: means over splits, differences with the corrected resampled t-test (Nadeau and Bengio), Holm
over the 25 cells of each prediction, and the share of splits in which one method dominates the other.
"""
import glob, os, sys
WORK = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy import stats

DS = ["compas", "adult", "hmda", "lsac_new", "tcred"]
FAIR5 = ["accuracy_difference", "statistical_parity", "equal_opportunity", "equalized_odds", "fpr_difference"]
RATIO = 0.25          # n_test / n_train, as in aggregate.py
MARGIN = 0.01         # non-inferiority margin for accuracy, as in aggregate.py
KEY = ["dataset", "seed", "sim"]


def load(pattern):
    fs = [f for f in sorted(glob.glob(pattern)) if os.path.getsize(f) > 30]
    parts = []
    for f in fs:
        try:
            parts.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:   # as in aggregate.py
            pass
    return pd.concat(parts, ignore_index=True)


def corrected_t(d, alternative="two-sided", null=0.0):
    d = np.asarray(d, float); n = len(d); sd = d.std(ddof=1)
    if sd == 0:
        return 1.0
    t = (d.mean() - null) / np.sqrt((1 / n + RATIO) * sd ** 2)
    if alternative == "greater":
        return float(stats.t.sf(t, n - 1))
    return float(2 * stats.t.sf(abs(t), n - 1))


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def dominates(a_acc, a_v, b_acc, b_v):
    return float(((a_acc >= b_acc) & (a_v <= b_v) & ((a_acc > b_acc) | (a_v < b_v))).mean())


tr = load("posthoc/train/*.csv.gz")
rw = load("posthoc/reweigh/*.csv.gz")
fl = load("results_fairlearn/*.csv.gz")
tuned = pd.read_csv("tables/tuned_setting.csv")
print("rows: train", len(tr), "reweigh", len(rw), "fairlearn", len(fl), "tuned splits", len(tuned))


def on_tuned(df):
    return df.merge(tuned, on=KEY + ["setting"], how="inner")


# fairlearn must sit on the tuned setting of every split
chk = fl.merge(tuned, on=KEY, suffixes=("", "_tuned"))
assert len(chk) == len(fl) and (chk.setting == chk.setting_tuned).all(), "fairlearn not on the tuned setting"
assert len(fl) == 750 * 10, f"expected 7500 fairlearn rows, got {len(fl)}"

rft = on_tuned(tr[tr.method == "rf"])
f1 = on_tuned(tr[(tr.method == "pareto") & (tr.objective == "accuracy") & (tr.selection == "fronts") & np.isclose(tr.level, 1)])
hd = on_tuned(tr[(tr.method == "hardt_oob") & (tr.objective == "accuracy")])
rwt = on_tuned(rw)

rows = []
for pred in ("eg_det", "eg_rand"):
    for ds in DS:
        for fm in FAIR5:
            e = fl[(fl.dataset == ds) & (fl.method == pred) & (fl.target == fm)][KEY + ["accuracy", fm, "n_forests_used"]]
            others = {"rf": rft[rft.dataset == ds], "f1": f1[(f1.dataset == ds) & (f1.target == fm)],
                      "hardt": hd[(hd.dataset == ds) & (hd.target == fm)], "reweigh": rwt[rwt.dataset == ds]}
            r = dict(prediction=pred, dataset=ds, metric=fm, n=len(e), eg_acc=e.accuracy.mean(), eg_v=e[fm].mean(),
                     eg_forests=e.n_forests_used.mean())
            for name, o in others.items():
                if not len(o):
                    continue
                m = e.merge(o[KEY + ["accuracy", fm]], on=KEY, suffixes=("", "_o"))
                assert len(m) == len(e) == 150, (pred, ds, fm, name, len(m))
                dv, da = m[fm] - m[fm + "_o"], m.accuracy - m.accuracy_o
                r.update({f"{name}_acc": m.accuracy_o.mean(), f"{name}_v": m[fm + "_o"].mean(),
                          f"dv_vs_{name}": dv.mean(), f"p_v_vs_{name}": corrected_t(dv),
                          f"da_vs_{name}": da.mean(), f"p_a_vs_{name}": corrected_t(da),
                          f"eg_dominates_{name}": dominates(m.accuracy, m[fm], m.accuracy_o, m[fm + "_o"]),
                          f"{name}_dominates_eg": dominates(m.accuracy_o, m[fm + "_o"], m.accuracy, m[fm])})
                if name == "rf":
                    r["p_noninf_acc_vs_rf"] = corrected_t(da, "greater", -MARGIN)
            rows.append(r)
out = pd.DataFrame(rows)
for pred in ("eg_det", "eg_rand"):
    i = out.prediction == pred
    for c in ("p_v_vs_rf", "p_v_vs_f1"):
        out.loc[i, c + "_holm"] = holm(out.loc[i, c])
os.makedirs("tables", exist_ok=True)
out.to_csv("tables/fairlearn_cells.csv", index=False)

pd.set_option("display.width", 250)
for pred in ("eg_det", "eg_rand"):
    t = out[out.prediction == pred]
    print(f"\n==== {pred}: means over 150 splits (accuracy in points, v = targeted violation)")
    show = pd.DataFrame({"dataset": t.dataset, "metric": t.metric,
                         "rf_acc": 100 * t.rf_acc, "eg_dacc": 100 * t.da_vs_rf, "f1_dacc": 100 * (t.f1_acc - t.rf_acc),
                         "rf_v": t.rf_v, "eg_v": t.eg_v, "f1_v": t.f1_v, "hardt_v": t.hardt_v, "rw_v": t.reweigh_v,
                         "p_eg_vs_rf": t.p_v_vs_rf_holm, "p_eg_vs_f1": t.p_v_vs_f1_holm,
                         "eg_dom_f1": t.eg_dominates_f1, "f1_dom_eg": t.f1_dominates_eg})
    print(show.round(3).to_string(index=False))
    print(f"cells where {pred} is fairer than the full forest (Holm p<0.05):",
          int(((t.p_v_vs_rf_holm < 0.05) & (t.dv_vs_rf < 0)).sum()), "of", len(t),
          "| fairer than Front 1:", int(((t.p_v_vs_f1_holm < 0.05) & (t.dv_vs_f1 < 0)).sum()),
          "| less fair than Front 1:", int(((t.p_v_vs_f1_holm < 0.05) & (t.dv_vs_f1 > 0)).sum()),
          "| accuracy non-inferior to the full forest (1 point):", int((t.p_noninf_acc_vs_rf < 0.05).sum()))


# ---- The forests that one training run offers the decision maker, against the one forest of the
# reductions approach. For each split and measure, FairFront's set is the six selection rules of the
# paper on the accuracy objective (Fronts 1, 1-2, 1-3; Top 10%, 30%, 50%); the full forest is not counted
# Each split is classed as: the reductions model is strictly dominated by a
# forest of the set (at least as accurate and as fair, and better on one); it is fairer than every forest in
# the set; or neither. Also reported: the share of splits where the reductions model strictly dominates the
# full forest, and where it strictly dominates at least one forest of the set.
RULES = [("fronts", 1.0), ("fronts", 2.0), ("fronts", 3.0), ("percentage", 0.1), ("percentage", 0.3), ("percentage", 0.5)]
sel = on_tuned(tr[(tr.method == "pareto") & (tr.objective == "accuracy")])
sel = sel[[any((sel_ == s) & np.isclose(lv, l) for s, l in RULES) for sel_, lv in zip(sel.selection, sel.level)]]
srows = []
for pred in ("eg_det", "eg_rand"):
    for ds in DS:
        for fm in FAIR5:
            e = fl[(fl.dataset == ds) & (fl.method == pred) & (fl.target == fm)].set_index(["seed", "sim"])
            opts = sel[(sel.dataset == ds) & (sel.target == fm)][KEY + ["accuracy", fm]]
            rfi = rft[rft.dataset == ds].set_index(["seed", "sim"])
            n_opts, dom, beyond, between, eg_dom_any, eg_dom_rf, spread_v, spread_a = [], 0, 0, 0, 0, 0, [], []
            for (seed, sim), g in opts.groupby(["seed", "sim"]):
                a, v = e.loc[(seed, sim), "accuracy"], e.loc[(seed, sim), fm]
                ga, gv = g.accuracy.values, g[fm].values
                n_opts.append(len(np.unique(np.round(np.c_[ga, gv], 12), axis=0)))
                spread_v.append(gv.max() - gv.min()); spread_a.append(ga.max() - ga.min())
                ra, rv = rfi.loc[(seed, sim), "accuracy"], rfi.loc[(seed, sim), fm]
                eg_dom_rf += int((a >= ra) and (v <= rv) and ((a > ra) or (v < rv)))
                if ((ga >= a) & (gv <= v) & ((ga > a) | (gv < v))).any():
                    dom += 1
                elif v < gv.min():
                    beyond += 1
                else:
                    between += 1
                eg_dom_any += int(((a >= ga) & (v <= gv) & ((a > ga) | (v < gv))).any())
            n = dom + beyond + between
            assert n == 150, (pred, ds, fm, n)
            srows.append(dict(prediction=pred, dataset=ds, metric=fm, n=n, ff_distinct_forests=np.mean(n_opts),
                              ff_violation_range=np.mean(spread_v), ff_accuracy_range=np.mean(spread_a),
                              share_dominated_by_set=dom / n, share_fairer_than_set=beyond / n,
                              share_between=between / n, share_eg_dominates_some=eg_dom_any / n,
                              share_eg_dominates_full=eg_dom_rf / n,
                              eg_forests_fitted=e.n_iter.mean()))
st = pd.DataFrame(srows)
st.to_csv("tables/fairlearn_set.csv", index=False)
for pred in ("eg_det", "eg_rand"):
    t = st[st.prediction == pred]
    print(f"\n==== {pred} against the set of forests from one FairFront run (share of 150 splits)")
    print(t.drop(columns=["prediction", "n"]).round(3).to_string(index=False))
    print("overall: dominated by the set", round(t.share_dominated_by_set.mean(), 3),
          "| fairer than every forest in the set", round(t.share_fairer_than_set.mean(), 3),
          "| between", round(t.share_between.mean(), 3),
          "| reductions strictly dominates the full forest", round(t.share_eg_dominates_full.mean(), 3))


# ---- Supplementary Table S14 (LaTeX): tables/fairlearn_table.tex
NAME = {"compas": "COMPAS", "adult": "Adult", "hmda": "HMDA", "lsac_new": "LSAC", "tcred": "TCRED"}
MNAME = {"accuracy_difference": "Accuracy diff.", "statistical_parity": "Statistical parity",
         "equal_opportunity": "Equal opportunity", "equalized_odds": "Equalised odds", "fpr_difference": "FPR diff."}
VNAME = {"eg_det": "Det.", "eg_rand": "Rand."}
tab = out.merge(st, on=["prediction", "dataset", "metric"])
lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
         r"\caption{The reductions approach of Agarwal et al. (2018), \texttt{fairlearn} exponentiated gradient, "
         r"against the set of forests that one FairFront run offers for the same measure, on the same tuned forest "
         r"and splits (accuracy objective, means over 150 splits; exploratory). Det.: deterministic version "
         r"(positive when the probability of a positive is at least 0.5); Rand.: the randomised model that the method "
         r"returns. Constraint bound 0.01 (the \texttt{fairlearn} default), at most 50 iterations. Fitted: forests "
         r"fitted by the reductions approach for one model. Set: distinct forests in FairFront's set (Fronts~1, 1--2 "
         r"and 1--3, Top~10\%, 30\% and 50\%; the full forest is not counted), from one run with no further fitting. "
         r"Acc.\ and viol.: accuracy and targeted violation of the full forest and of the reductions model. "
         r"Dominated: share of splits where a forest in the set is strictly better than the reductions model "
         r"(at least as accurate and as fair, and better on one); Fairer: share where the reductions model is fairer "
         r"than every forest in the set; Between: the rest. Red.\ $>$ full: share of splits where the reductions "
         r"model strictly dominates the full forest.}",
         r"\label{tab:fairlearn}", r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{lllrrrrrrrrrr}",
         r"\toprule",
         r"Dataset & Fairness measure & Version & Fitted & Set & Full acc. & Full viol. & Red.\ acc. & Red.\ viol. "
         r"& Dominated & Fairer & Between & Red.\ $>$ full \\", r"\midrule"]
for i, ds in enumerate(DS):
    if i:
        lines.append(r"\midrule")
    first = True
    for fm in FAIR5:
        for pred in ("eg_det", "eg_rand"):
            r = tab[(tab.dataset == ds) & (tab.metric == fm) & (tab.prediction == pred)].iloc[0]
            lines.append(f"{NAME[ds] if first else ''} & {MNAME[fm] if pred == 'eg_det' else ''} & {VNAME[pred]} & "
                         f"{r.eg_forests_fitted:.1f} & {r.ff_distinct_forests:.1f} & {r.rf_acc:.3f} & {r.rf_v:.3f} & "
                         f"{r.eg_acc:.3f} & {r.eg_v:.3f} & {r.share_dominated_by_set:.2f} & "
                         f"{r.share_fairer_than_set:.2f} & {r.share_between:.2f} & {r.share_eg_dominates_full:.2f} \\\\")
            first = False
lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
open("tables/fairlearn_table.tex", "w").write("\n".join(lines) + "\n")
print("\nwrote tables/fairlearn_table.tex,", len(lines), "lines")
