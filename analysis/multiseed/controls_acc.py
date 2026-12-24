"""Accuracy and violation of the same-size controls on the tuned forest, primary cells (Front 1, accuracy objective).
Usage: python controls_acc.py [WORK]  (after aggregate.py)
WORK is the folder holding posthoc/ (inputs) and tables/ (outputs); default: the current folder.
"""
import glob, pandas as pd
import os as _os, sys as _sys
WORK = _os.path.abspath(_sys.argv[1]) if len(_sys.argv) > 1 else _os.getcwd()
_os.chdir(WORK)
tr = pd.concat([pd.read_csv(f) for f in glob.glob("posthoc/train/*.csv.gz")], ignore_index=True)
tu = pd.read_csv("tables/tuned_setting.csv")
K = ["dataset", "seed", "sim", "setting"]
pa = tr[(tr.method == "pareto") & (tr.objective == "accuracy") & (tr.selection == "fronts") & (tr.level == 1)].merge(tu, on=K)
rf = tr[tr.method == "rf"].merge(tu, on=K)[["dataset", "seed", "sim", "accuracy"]].rename(columns={"accuracy": "rf_acc"})
m = pa.merge(rf, on=["dataset", "seed", "sim"])
m["v"] = m.apply(lambda r: r[r.target], axis=1)
g = m.groupby(["dataset", "target"]).agg(f1_v=("v", "mean"), topperf_v=("topperf_target", "mean"), topfair_v=("topfair_target", "mean"),
    rand_v=("rand_target", "mean"), f1_cost=("accuracy", lambda x: 0), rf_acc=("rf_acc", "mean"), f1_acc=("accuracy", "mean"),
    topperf_acc=("topperf_accuracy", "mean"), topfair_acc=("topfair_accuracy", "mean"), rand_acc=("rand_accuracy", "mean")).reset_index()
g = g.drop(columns="f1_cost")
for c in ("f1", "topperf", "topfair", "rand"):
    g[c + "_cost_pts"] = 100 * (g.rf_acc - g[c + "_acc"])
pd.set_option("display.width", 250)
print(g[["dataset", "target", "f1_v", "topperf_v", "topfair_v", "rand_v", "f1_cost_pts", "topperf_cost_pts", "topfair_cost_pts", "rand_cost_pts"]].round(3).to_string(index=False))
print("\ncells where Front 1 fairer than accuracy-only top-k:", int((g.f1_v < g.topperf_v).sum()), "of", len(g),
      "| fairness-only top-k fairer than Front 1:", int((g.topfair_v < g.f1_v).sum()))
