"""Tables for the main analysis, whose plan was fixed in advance. 
Usage: python aggregate.py [WORK]
WORK is the folder holding posthoc/ (inputs) and tables/ (outputs); default: the current folder.

Inputs: posthoc/train/*.csv.gz (posthoc.py on the training-score grid), posthoc/oob/*.csv.gz
(posthoc.py --scores oob --no-hardt on the out-of-bag grid), posthoc/reweigh/*.csv.gz.
Output: printed tables and tables/*.csv.
"""
import glob, os
import os as _os, sys as _sys
WORK = _os.path.abspath(_sys.argv[1]) if len(_sys.argv) > 1 else _os.getcwd()
_os.chdir(WORK)
import numpy as np, pandas as pd
from scipy import stats

os.makedirs("tables", exist_ok=True)
ORDER = ["none", "leaf5", "leaf25", "leaf100", "depth3", "depth5", "depth10", "depth5_leaf5"]
DS = ["compas", "adult", "hmda", "lsac_new", "tcred"]
FAIR = ["accuracy_difference", "statistical_parity", "equal_opportunity", "equalized_odds",
        "fpr_difference", "precision_difference", "recall_difference"]
LABEL = {"recall_difference": "npv_difference"}
RATIO = 0.25          # n_test / n_train for the corrected resampled t-test
MARGIN = 0.01         # non-inferiority margin for accuracy
KEY = ["dataset", "seed", "sim"]


def load(pattern):
    fs = [f for f in sorted(glob.glob(pattern)) if os.path.getsize(f) > 30]
    parts = []
    for f in fs:
        try:
            parts.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:
            pass
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def corrected_t(d, alternative="two-sided", null=0.0):
    """Nadeau and Bengio corrected resampled t-test on paired differences d."""
    d = np.asarray(d, float); n = len(d)
    sd = d.std(ddof=1)
    if sd == 0:
        return 1.0
    t = (d.mean() - null) / np.sqrt((1 / n + RATIO) * sd ** 2)
    if alternative == "greater":
        return float(stats.t.sf(t, n - 1))
    if alternative == "less":
        return float(stats.t.cdf(t, n - 1))
    return float(2 * stats.t.sf(abs(t), n - 1))


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def bh(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)[::-1]
    adj = np.empty(m); run = 1.0
    for i, j in enumerate(o):
        run = min(run, p[j] * m / (m - i)); adj[j] = run
    return adj


tr = load("posthoc/train/*.csv.gz")
oo = load("posthoc/oob/*.csv.gz")
rw = load("posthoc/reweigh/*.csv.gz")
for d in (tr, oo, rw):
    if len(d):
        d["seed"] = d["seed"].astype(int)
print("rows: train", len(tr), "oob", len(oo), "reweigh", len(rw))

# Distinct splits: split seed = seed + sim must be unique within a dataset.
rf = tr[tr.method == "rf"].copy()
rf["split_seed"] = rf.seed + rf.sim
u = rf.groupby("dataset").apply(lambda g: (g.split_seed.nunique(), len(g[["seed", "sim"]].drop_duplicates())), include_groups=False)
print("distinct split seeds vs splits per dataset:", u.to_dict())
assert all(a == b for a, b in u), "overlapping split seeds"
print("settings x splits available:", rf.groupby("dataset").setting.value_counts().unstack().reindex(columns=ORDER).to_string())

# ---- Tuning rule: per split, best OOB accuracy of the standard forest; ties to the earliest setting.
rf["order"] = rf.setting.map(ORDER.index)
tuned = (rf.sort_values(["oob_accuracy", "order"], ascending=[False, True])
           .groupby(KEY, as_index=False).first()[KEY + ["setting"]])
print("\nTuned setting chosen (count of splits):")
print(tuned.groupby("dataset").setting.value_counts().unstack(fill_value=0).reindex(columns=ORDER, fill_value=0).to_string())
tuned.to_csv("tables/tuned_setting.csv", index=False)


def on_tuned(df):
    return df.merge(tuned, on=KEY + ["setting"], how="inner")


def cell_stats(pa, rfr, extra=None):
    """pa: pareto rows of one cell (one per split) with target metric column 'v'; rfr: rf rows."""
    m = pa.merge(rfr, on=KEY, suffixes=("", "_rf"))
    d_rf = m.v - m.v_rf
    d_rand = m.v - m.rand_target
    d_acc = m.accuracy - m.accuracy_rf
    out = dict(n=len(m), k=m.k.mean(), rf_v=m.v_rf.mean(), f1_v=m.v.mean(), rand_v=m.rand_target.mean(),
               d_vs_rf=d_rf.mean(), p_vs_rf=corrected_t(d_rf),
               d_vs_rand=d_rand.mean(), p_vs_rand=corrected_t(d_rand),
               share_better_than_rand=float((d_rand < 0).mean()),
               d_vs_topperf=(m.v - m.topperf_target).mean(), p_vs_topperf=corrected_t(m.v - m.topperf_target),
               d_vs_topfair=(m.v - m.topfair_target).mean(), p_vs_topfair=corrected_t(m.v - m.topfair_target),
               rf_acc=m.accuracy_rf.mean(), d_acc=d_acc.mean(),
               p_noninf=corrected_t(d_acc, "greater", -MARGIN),
               gain_pct=(100 * (m.v_rf.mean() - m.v.mean()) / m.v_rf.mean()) if m.v_rf.mean() > 0.02 else np.nan)
    return out


def table(src, rfsrc, objective="accuracy", selection="fronts", level=1.0, tuned_only=True, setting=None):
    rows = []
    for ds in DS:
        for fm in FAIR:
            pa = src[(src.method == "pareto") & (src.dataset == ds) & (src.objective == objective)
                     & (src.selection == selection) & np.isclose(src.level, level) & (src.target == fm)]
            rfr = rfsrc[(rfsrc.method == "rf") & (rfsrc.dataset == ds)]
            if setting is not None:
                pa, rfr = pa[pa.setting == setting], rfr[rfr.setting == setting]
            if tuned_only:
                pa, rfr = on_tuned(pa), on_tuned(rfr)
            pa = pa.assign(v=pa[fm])[KEY + ["v", "accuracy", "rand_target", "topperf_target", "topfair_target", "k"]]
            rfr = rfr.assign(v=rfr[fm])[KEY + ["v", "accuracy"]]
            rows.append(dict(dataset=ds, metric=LABEL.get(fm, fm), **cell_stats(pa, rfr)))
    t = pd.DataFrame(rows)
    for c in ("p_vs_rf", "p_vs_rand", "p_noninf"):
        t[c + "_holm"] = holm(t[c])
    return t


pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
SHOW = ["dataset", "metric", "k", "rf_v", "f1_v", "rand_v", "d_vs_rf", "p_vs_rf_holm", "d_vs_rand", "p_vs_rand_holm",
        "share_better_than_rand", "d_vs_topperf", "d_vs_topfair", "rf_acc", "d_acc", "p_noninf_holm", "gain_pct"]

print("\n==== P1 and P2: tuned forest, Front 1, accuracy objective, training scores (150 splits per cell)")
main = table(tr, tr)
main.to_csv("tables/primary.csv", index=False)
print(main[SHOW].round(4).to_string(index=False))

if len(oo):
    print("\n==== S2: same, trees scored on out-of-bag rows (forests identical, paired by split)")
    t_oob = table(oo, tr)
    t_oob.to_csv("tables/primary_oob.csv", index=False)
    print(t_oob[SHOW].round(4).to_string(index=False))
    # paired OOB minus training selection, same cell and split
    a = on_tuned(tr[(tr.method == "pareto") & (tr.objective == "accuracy") & (tr.selection == "fronts") & np.isclose(tr.level, 1)])
    b = on_tuned(oo[(oo.method == "pareto") & (oo.objective == "accuracy") & (oo.selection == "fronts") & np.isclose(oo.level, 1)])
    m = a.merge(b, on=KEY + ["target"], suffixes=("_tr", "_oob"))
    rows = []
    for (ds, fm), g in m.groupby(["dataset", "target"]):
        d = g[fm + "_oob"] - g[fm + "_tr"]
        rows.append(dict(dataset=ds, metric=LABEL.get(fm, fm), d_viol_oob_minus_train=d.mean(), p=corrected_t(d),
                         d_acc_oob_minus_train=(g.accuracy_oob - g.accuracy_tr).mean()))
    s2 = pd.DataFrame(rows); s2["p_bh"] = bh(s2.p)
    print(s2.round(4).to_string(index=False)); s2.to_csv("tables/s2_oob_vs_train.csv", index=False)

# ---- S3 baselines on the tuned forest: Hardt (OOB fit primary, training fit), reweighing
print("\n==== S3: baselines on the tuned forest, accuracy objective (means over splits; dominance per split)")
rows = []
f1 = on_tuned(tr[(tr.method == "pareto") & (tr.objective == "accuracy") & (tr.selection == "fronts") & np.isclose(tr.level, 1)])
rft = on_tuned(tr[tr.method == "rf"])
hd = on_tuned(tr[tr.method.str.startswith("hardt") & (tr.objective == "accuracy")]) if len(tr) else tr
rwt = on_tuned(rw) if len(rw) else rw
for ds in DS:
    for fm in FAIR:
        a = f1[(f1.dataset == ds) & (f1.target == fm)][KEY + ["accuracy", fm]]
        r0 = rft[rft.dataset == ds][KEY + ["accuracy", fm]]
        base = {"rf": r0}
        for meth in ("hardt_oob", "hardt_train"):
            h = hd[(hd.dataset == ds) & (hd.method == meth) & (hd.target == fm)]
            if len(h):
                base[meth] = h[KEY + ["accuracy", fm]]
        if len(rwt):
            base["reweigh"] = rwt[rwt.dataset == ds][KEY + ["accuracy", fm]]
        for name, b in base.items():
            m = a.merge(b, on=KEY, suffixes=("_f1", "_b"))
            if not len(m):
                continue
            af, ab, vf, vb = m.accuracy_f1, m.accuracy_b, m[fm + "_f1"], m[fm + "_b"]
            dom = ((af >= ab) & (vf <= vb) & ((af > ab) | (vf < vb))).mean()
            domd = ((ab >= af) & (vb <= vf) & ((ab > af) | (vb < vf))).mean()
            rows.append(dict(dataset=ds, metric=LABEL.get(fm, fm), baseline=name, n=len(m),
                             f1_acc=af.mean(), base_acc=ab.mean(), f1_v=vf.mean(), base_v=vb.mean(),
                             p_v=corrected_t(vf - vb), p_acc=corrected_t(af - ab),
                             f1_dominates=dom, f1_dominated=domd))
s3 = pd.DataFrame(rows)
s3.to_csv("tables/s3_baselines.csv", index=False)
print(s3.round(4).to_string(index=False))

# ---- Appendix: every fixed setting, every rule and objective, BH across all cells
print("\n==== Appendix: fixed settings (no tuning), all rules and objectives; BH-adjusted p across all cells")
app = []
for st in ORDER:
    for obj in ("accuracy", "balanced_accuracy"):
        for sel, lvl in (("fronts", 1.0), ("fronts", 2.0), ("fronts", 3.0), ("percentage", 0.1), ("percentage", 0.3), ("percentage", 0.5)):
            t = table(tr, tr, objective=obj, selection=sel, level=lvl, tuned_only=False, setting=st)
            app.append(t.assign(setting=st, objective=obj, selection=sel, level=lvl))
app = pd.concat(app, ignore_index=True)
for c in ("p_vs_rf", "p_vs_rand"):
    app[c + "_bh"] = bh(app[c])
app.to_csv("tables/appendix_all_cells.csv", index=False)
sub = app[(app.objective == "accuracy") & (app.selection == "fronts") & (app.level == 1.0)]
print("Front 1, accuracy objective: violation difference vs random subsets of the same size (negative = selection better)")
print(sub.pivot_table(index=["setting"], columns=["dataset", "metric"], values="d_vs_rand").reindex(ORDER).round(4).T.to_string())
print("\nShare of all", len(app), "cells where selection beats random subsets after BH (p<0.05, d<0):",
      round(float(((app.p_vs_rand_bh < 0.05) & (app.d_vs_rand < 0)).mean()), 3),
      "| worse than random:", round(float(((app.p_vs_rand_bh < 0.05) & (app.d_vs_rand > 0)).mean()), 3))
