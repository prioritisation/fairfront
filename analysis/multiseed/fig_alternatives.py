"""Paper figure: the alternatives one trained forest offers, per dataset, against two established methods.

For one fairness metric (default equalised odds) and the tuned forest of each split (accuracy objective,
trees scored on training rows), each point is the mean change against the full forest of the same split
over the 150 splits: accuracy in points (x) and violation (y; below zero is fairer). Error bars are 95%
intervals from the corrected resampled t-test (Nadeau and Bengio, n_test / n_train = 0.25), the test
used throughout the main comparison. Front strategy: Front 1, Fronts 1-2, Fronts 1-3 joined by a line;
Percentage strategy: Top 10%, 30%, 50% joined by a dashed line; group thresholds fitted on out-of-bag
vote shares; reweighing refitted on the same bootstrap samples. Each panel has its own scales.

Usage: python fig_alternatives.py WORK OUT_PDF [METRIC [EXTRA_CELLS_CSV]]
WORK holds posthoc/train and posthoc/reweigh (see README). Also writes OUT_PDF with .csv instead of
.pdf: the plotted means and intervals. If matplotlib is missing, only the CSV is written; then
    python fig_alternatives.py RESULT.csv OUT_PDF [METRIC]
draws the figure from that CSV on another machine. With EXTRA_CELLS_CSV (extra_summary.py), the figure
also shows deterministic group thresholds for tolerances 0.01 to 0.2 as a dotted curve (exploratory).
"""
import glob, os, sys
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
import numpy as np
import pandas as pd
from scipy import stats

WORK, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
METRIC = sys.argv[3] if len(sys.argv) > 3 else "equalized_odds"
ORDER = ["none", "leaf5", "leaf25", "leaf100", "depth3", "depth5", "depth10", "depth5_leaf5"]
DS = [("compas", "COMPAS"), ("adult", "Adult"), ("hmda", "HMDA"), ("lsac_new", "LSAC"), ("tcred", "TCRED")]
KEY = ["dataset", "seed", "sim"]
RATIO = 0.25
NAMES = {"equalized_odds": "Equalised odds", "statistical_parity": "Statistical parity",
         "equal_opportunity": "Equal opportunity", "fpr_difference": "FPR difference",
         "accuracy_difference": "Accuracy difference", "precision_difference": "Precision difference",
         "recall_difference": "NPV difference"}


def load(pattern):
    parts = []
    for f in sorted(glob.glob(os.path.join(WORK, pattern))):
        if os.path.getsize(f) > 30:
            try:
                parts.append(pd.read_csv(f))
            except pd.errors.EmptyDataError:
                pass
    d = pd.concat(parts, ignore_index=True)
    d["seed"] = d["seed"].astype(int)
    return d


def ci(d):
    d = np.asarray(d, float); n = len(d)
    h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) * np.sqrt(1 / n + RATIO)
    return d.mean(), h, n


OPTS = [("Front Strategy", "fronts", [1.0, 2.0, 3.0], ["1", "1–2", "1–3"]),
        ("Percentage Strategy", "percentage", [0.1, 0.3, 0.5], ["10%", "30%", "50%"])]


def compute():
    """Means and intervals of the change against the full forest, on the tuned forest of each split."""
    tr = load("posthoc/train/*.csv.gz")
    rw = load("posthoc/reweigh/*.csv.gz")
    rf = tr[tr.method == "rf"].copy()
    rf["order"] = rf.setting.map(ORDER.index)
    tuned = (rf.sort_values(["oob_accuracy", "order"], ascending=[False, True])
               .groupby(KEY, as_index=False).first()[KEY + ["setting"]])

    def on_tuned(d):
        return d.merge(tuned, on=KEY + ["setting"], how="inner")

    rft = on_tuned(rf)[KEY + ["accuracy", METRIC]]

    def change(rows):
        m = on_tuned(rows)[KEY + ["accuracy", METRIC]].merge(rft, on=KEY, suffixes=("", "_rf"))
        a = ci(100 * (m.accuracy - m.accuracy_rf))
        v = ci(m[METRIC] - m[METRIC + "_rf"])
        return dict(acc=a[0], acc_h=a[1], v=v[0], v_h=v[1], n=a[2])

    out = []
    for ds, _ in DS:
        pa = tr[(tr.method == "pareto") & (tr.dataset == ds) & (tr.objective == "accuracy") & (tr.target == METRIC)]
        for name, sel, levels, labs in OPTS:
            for lev, lab in zip(levels, labs):
                r = pa[(pa.selection == sel) & np.isclose(pa.level, lev)]
                out.append(dict(dataset=ds, option=name, level=lab, **change(r)))
        h = tr[(tr.method == "hardt_oob") & (tr.dataset == ds) & (tr.objective == "accuracy") & (tr.target == METRIC)]
        if len(h):
            out.append(dict(dataset=ds, option="Group thresholds", level="", **change(h)))
        w = rw[rw.dataset == ds]
        if len(w):
            out.append(dict(dataset=ds, option="Reweighing", level="", **change(w)))
    res = pd.DataFrame(out)
    assert (res.n == 150).all(), res[res.n != 150]
    res.to_csv(OUT[:-4] + ".csv", index=False)
    return res


if WORK.endswith(".csv"):
    res = pd.read_csv(WORK, keep_default_na=False)
else:
    res = compute()
res["option"] = res.option.replace({"Front strategy": "Front Strategy", "Percentage strategy": "Percentage Strategy"})
EXTRA = sys.argv[4] if len(sys.argv) > 4 else None   # tables/extra_cells.csv (extra_summary.py): deterministic thresholds
if plt is None:
    print(res.round(4).to_string(index=False))
    print("matplotlib missing: wrote", OUT[:-4] + ".csv")
    sys.exit(0)

STYLE = {"Front Strategy": ("#f59e0b", "o", "-"), "Percentage Strategy": ("#0891b2", "s", "--"),
         "Group thresholds": ("#8b5cf6", "^", ""), "Reweighing": ("#ef4444", "D", "")}
fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.6))
axes = axes.ravel()
for ax, (ds, title) in zip(axes, DS):
    r = res[res.dataset == ds]
    ax.axhline(0, color="#9ca3af", lw=0.8, zorder=0); ax.axvline(0, color="#9ca3af", lw=0.8, zorder=0)
    ax.plot([0], [0], marker="*", ms=12, color="#111827", ls="", zorder=5, label="Full forest")
    for opt, (col, mk, ls) in STYLE.items():
        s = r[r.option == opt]
        if not len(s):
            continue
        ax.errorbar(s.acc, s.v, xerr=s.acc_h, yerr=s.v_h, fmt="none", ecolor=col, elinewidth=0.8, alpha=0.6, zorder=2)
        if ls:
            ax.plot(s.acc, s.v, color=col, ls=ls, lw=1.4, zorder=3)
        ax.plot(s.acc, s.v, ls="", marker=mk, ms=6, color=col, markeredgecolor="white", markeredgewidth=0.6,
                zorder=4, label="Group thresholds (randomised)" if opt == "Group thresholds" else opt)
        if opt == "Front Strategy":
            q = s[s.level == "1"].iloc[0]
            ax.annotate("Front 1", (q.acc, q.v), textcoords="offset points", xytext=(-3, -11), ha="right", fontsize=7, color="#374151")
    if EXTRA:
        x = pd.read_csv(EXTRA)
        x = x[(x.method == "dthr") & (x.metric == METRIC) & (x.dataset == ds) & (x.param > 0) & (x.param < 1)].sort_values("param")
        ax.plot(100 * x.d_acc_rf, x.d_v_rf, color="#8b5cf6", ls=":", lw=1.2, marker="^", ms=4, mfc="white",
                zorder=3, label="Deterministic thresholds")
    ax.set_title(title, fontsize=10)
    ax.grid(True, color="#f0f0f0"); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)
for i in (0, 3):
    axes[i].set_ylabel(f"{NAMES[METRIC]} change", fontsize=9)
for i in (2, 3, 4):
    axes[i].set_xlabel("Accuracy change (points)", fontsize=9)
axes[5].axis("off")
h, l = axes[0].get_legend_handles_labels()
axes[5].legend(h, l, loc="center", frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))
print("saved", OUT)
