"""Summaries of extra_baselines.py (exploratory, not in the analysis plan).

Usage: python extra_summary.py WORK
Reads WORK/posthoc/extra/*.csv.gz and WORK/posthoc/train (full forest per split, tuned setting) and writes
WORK/tables/extra_cells.csv (one row per dataset, metric and method/parameter: means and corrected tests
against Front 1 and against the full forest), WORK/tables/extra_reliability.csv, and prints the summaries.
Tests: corrected resampled t-test (Nadeau and Bengio), n_test/n_train = 0.25, Holm over the 35 cells of each
method and parameter, as in the main comparison.
"""
import glob, os, sys
import numpy as np
import pandas as pd
from scipy import stats

WORK = os.path.abspath(sys.argv[1])
RATIO = 0.25
KEY = ["dataset", "seed", "sim"]
ORDER = ["none", "leaf5", "leaf25", "leaf100", "depth3", "depth5", "depth10", "depth5_leaf5"]
LABEL = {"recall_difference": "npv_difference"}


def load(pattern):
    parts = []
    for f in sorted(glob.glob(os.path.join(WORK, pattern))):
        try:
            parts.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:      # a file with no split tuned to its setting
            pass
    d = pd.concat(parts, ignore_index=True)
    d["seed"] = d["seed"].astype(int)
    return d


def ct(d):
    d = np.asarray(d, float); n = len(d); sd = d.std(ddof=1)
    if sd == 0:
        return 1.0
    t = d.mean() / np.sqrt((1 / n + RATIO) * sd ** 2)
    return float(2 * stats.t.sf(abs(t), n - 1))


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


x = load("posthoc/extra/*.csv.gz")
tr = load("posthoc/train/*.csv.gz")
rf = tr[tr.method == "rf"].copy()
rf["order"] = rf.setting.map(ORDER.index)
tuned = rf.sort_values(["oob_accuracy", "order"], ascending=[False, True]).groupby(KEY, as_index=False).first()
rfk = tuned[KEY + ["accuracy"] + [c for c in tr.columns if c in LABEL or c in
            ("accuracy_difference", "statistical_parity", "equal_opportunity", "equalized_odds",
             "fpr_difference", "precision_difference")]]
n_splits = x[x.method == "f1"][KEY].drop_duplicates().groupby("dataset").size()
print("splits per dataset:", n_splits.to_dict())
assert (n_splits == 150).all()

f1 = x[x.method == "f1"][KEY + ["target", "accuracy", "v", "k", "tie_share"]].rename(
    columns={"accuracy": "acc_f1", "v": "v_f1"})
rows = []
for (meth, par), g in x[x.method.isin(["rank", "greedy", "dthr"])].groupby(["method", "param"]):
    for (ds, tgt), c in g.groupby(["dataset", "target"]):
        m = c.merge(f1, on=KEY + ["target"]).merge(rfk, on=KEY, suffixes=("", "_rf"))
        if len(m) < 150:          # deterministic thresholds may have no feasible pair at e = 0
            continue
        v_rf = m[tgt].to_numpy()
        rows.append(dict(method=meth, param=par, dataset=ds, metric=LABEL.get(tgt, tgt), n=len(m),
                         v=m.v.mean(), acc=m.accuracy.mean(), v_f1=m.v_f1.mean(), acc_f1=m.acc_f1.mean(),
                         v_rf=v_rf.mean(), acc_rf=m.accuracy_rf.mean(),
                         d_v_f1=(m.v - m.v_f1).mean(), p_v_f1=ct(m.v - m.v_f1),
                         d_acc_f1=(m.accuracy - m.acc_f1).mean(), p_acc_f1=ct(m.accuracy - m.acc_f1),
                         d_v_rf=(m.v - v_rf).mean(), p_v_rf=ct(m.v - v_rf),
                         d_acc_rf=(m.accuracy - m.accuracy_rf).mean()))
cells = pd.DataFrame(rows)
for c in ("p_v_f1", "p_acc_f1", "p_v_rf"):
    cells[c + "_holm"] = cells.groupby(["method", "param"])[c].transform(lambda s: holm(s.to_numpy()))
os.makedirs(os.path.join(WORK, "tables"), exist_ok=True)
cells.to_csv(os.path.join(WORK, "tables", "extra_cells.csv"), index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print("\n== Against Front 1 (35 cells unless noted; Holm within method and parameter)")
s = cells.assign(fairer=(cells.p_v_f1_holm < .05) & (cells.d_v_f1 < 0), lessfair=(cells.p_v_f1_holm < .05) & (cells.d_v_f1 > 0),
                 more_acc=(cells.p_acc_f1_holm < .05) & (cells.d_acc_f1 > 0), less_acc=(cells.p_acc_f1_holm < .05) & (cells.d_acc_f1 < 0),
                 rf_fairer=(cells.p_v_rf_holm < .05) & (cells.d_v_rf < 0), rf_lessfair=(cells.p_v_rf_holm < .05) & (cells.d_v_rf > 0))
print(s.groupby(["method", "param"]).agg(cells=("n", "size"), fairer_than_F1=("fairer", "sum"), less_fair_than_F1=("lessfair", "sum"),
                                         more_acc_than_F1=("more_acc", "sum"), less_acc_than_F1=("less_acc", "sum"),
                                         mean_dv_vs_F1=("d_v_f1", "mean"), mean_dacc_vs_F1_pts=("d_acc_f1", lambda v: 100 * v.mean()),
                                         fairer_than_forest=("rf_fairer", "sum"), less_fair_than_forest=("rf_lessfair", "sum")).round(4).to_string())

print("\n== Deterministic thresholds, equalised odds: change against the full forest (points, violation)")
dt = cells[(cells.method == "dthr") & (cells.metric == "equalized_odds")]
print(dt.assign(dacc_pts=100 * dt.d_acc_rf)[["dataset", "param", "dacc_pts", "d_v_rf"]].round(4).to_string(index=False))

print("\n== Vote ties with Front 1 (share of test rows), by dataset")
print(f1.groupby("dataset").tie_share.agg(["mean", "max"]).round(4).to_string())

rel = x[x.method == "rel"].merge(tuned[KEY + ["setting"]], on=KEY, suffixes=("", "_t"))
relt = rel.groupby(["dataset", "setting", "target"])[["rho_acc_train", "rho_v_train", "rho_acc_oob", "rho_v_oob"]].mean().reset_index()
relt.to_csv(os.path.join(WORK, "tables", "extra_reliability.csv"), index=False)
print("\n== Reliability of single-tree scores (mean Spearman correlation with the test score over 200 trees)")
print(rel.groupby("dataset")[["rho_acc_train", "rho_v_train", "rho_acc_oob", "rho_v_oob"]].mean().round(3).to_string())
print(rel.groupby("setting")[["rho_acc_train", "rho_v_train", "rho_acc_oob", "rho_v_oob"]].mean().round(3).to_string())
