"""Summaries of diagnostics.py (exploratory). Usage: python diagnostics_summary.py WORK
Reads WORK/posthoc/diag and the tuned setting per split (WORK/tables/tuned_setting.csv); writes
WORK/tables/diag_rates.csv (tuned forest) and WORK/tables/diag_check.csv (dataset x setting x metric)."""
import glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

W = os.path.abspath(sys.argv[1])
KEY = ["dataset", "seed", "sim"]
x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(W + "/posthoc/diag/*.csv.gz")) if ".part" not in f], ignore_index=True)
x["target"] = x.target.fillna("").replace({"recall_difference": "npv_difference"})
n = x[KEY + ["setting"]].drop_duplicates().groupby(["dataset", "setting"]).size().unstack()
print("splits per dataset and setting:\n", n.to_string())
tuned = pd.read_csv(W + "/tables/tuned_setting.csv")[KEY + ["setting"]]
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 30)

r = x[x.part == "rates"].merge(tuned, on=KEY + ["setting"])
num = ["k", "accuracy", "balanced_accuracy", "share_pos", "tpr0", "tpr1", "fpr0", "fpr1", "base0", "base1", "n0", "n1"]
t = r.groupby(["dataset", "rule", "target"])[num].mean().reset_index()
t.to_csv(W + "/tables/diag_rates.csv", index=False)
print("\n== Full forest and constant rule (tuned forest)")
print(t[t.rule.isin(["full", "constant"])].drop(columns="target").round(4).to_string(index=False))
print("\n== Selected forests on LSAC and Adult")
print(t[t.dataset.isin(["lsac_new", "adult"]) & ~t.rule.isin(["full", "constant"])][["dataset", "rule", "target"] + num[:8]].round(4).to_string(index=False))

c = x[x.part == "check"]
g = c.groupby(["dataset", "setting", "target"])[["rho_test", "rho_A", "gain_rand_B", "gain_full_B"]].mean().reset_index()
g.to_csv(W + "/tables/diag_check.csv", index=False)
print("\n== rho_test by dataset and setting (mean of 7 measures)")
print(g.pivot_table(index="dataset", columns="setting", values="rho_test").round(2).to_string())
print("\n== gain against random subsets on half B, by dataset and setting (negative is fairer)")
print(g.pivot_table(index="dataset", columns="setting", values="gain_rand_B").round(4).to_string())
ct = c.merge(tuned, on=KEY + ["setting"]).groupby(["dataset", "target"])[["rho_test", "rho_A", "gain_rand_B", "gain_full_B"]].mean()
print("\n== tuned forest, by dataset\n", ct.groupby("dataset").mean().round(4).to_string())
for a in ("gain_rand_B", "gain_full_B"):
    print(f"\n{a}: rank correlation with rho_A over {len(g)} dataset-setting-measure cells:", round(spearmanr(g.rho_A, g[a])[0], 3),
          "| tuned, 35 cells:", round(spearmanr(ct.rho_A, ct[a])[0], 3))
    print("  within dataset:", {d: round(spearmanr(h.rho_A, h[a])[0], 2) for d, h in g.groupby("dataset")})
    b = pd.cut(g.rho_A, [-1, .1, .2, .3, .4, .5, .6, 1])
    print(g.groupby(b, observed=True)[a].agg(["size", "mean", lambda v: (v < 0).mean(), lambda v: (v < -0.01).mean()]).round(4)
          .set_axis(["cells", "mean", "share fairer", "share fairer by 0.01"], axis=1).to_string())
s = c.dropna(subset=["rho_A"])
print("\nsingle splits: rank correlation of rho_A with gain_rand_B:", round(spearmanr(s.rho_A, s.gain_rand_B)[0], 3), "n", len(s))
