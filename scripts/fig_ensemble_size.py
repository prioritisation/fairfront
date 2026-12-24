"""Paper figure for Section 5.2: change from the full forest as the forest grows (COMPAS, illustrative runs).

Reads the per-simulation file of the Sections 5.2-5.3 runs (seed 20260930, 30 splits, minimum leaf
size 5, no depth limit, accuracy objective, equalised odds) and draws, for forests of 20 to 200 trees,
the mean change of each selection rule against the full forest of the same split: accuracy in points
(top row) and equalised odds violation (bottom row), with 95% intervals from the corrected resampled
t-test of Nadeau and Bengio (n_test / n_train = 0.25), the same test as the main comparison.
Left column: Front strategy; right column: Percentage strategy. Below zero in the bottom row is fairer.

Usage: python fig_ensemble_size.py PERSIM_NPZ OUT_PDF
Replaces the four line figures of 9 October 2026, whose drawing script was not kept.
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import style  # noqa: E402

NPZ, OUT = sys.argv[1], sys.argv[2]
z = np.load(NPZ, allow_pickle=True)
keys = [tuple(json.loads(k)) for k in z["keys"]]
idx = {k: i for i, k in enumerate(keys)}
sizes = sorted({k[0] for k in keys})
PERF, METRIC, RATIO = "accuracy", "equalized_odds", 0.25

def summary(sel, level, field_ens, field_rf, scale):
    mean, lo, hi = [], [], []
    for n in sizes:
        i = idx[(n, sel, level, PERF, METRIC)]
        d = scale * (z[field_ens][i] - z[field_rf][i])
        J = len(d)
        se = d.std(ddof=1) * np.sqrt(1 / J + RATIO)
        h = stats.t.ppf(0.975, J - 1) * se
        mean.append(d.mean()); lo.append(d.mean() - h); hi.append(d.mean() + h)
    return np.array(mean), np.array(lo), np.array(hi)

COLS = [("fronts", [1, 2, 3], "Front Strategy"), ("percentage", [0.1, 0.3, 0.5], "Percentage Strategy")]
ROWS = [("ens_perf", "rf_perf", 100.0, "Accuracy change\n(points)"),
        ("ens_fair", "rf_fair", 1.0, "Equalised odds change")]
MARKERS, STYLES = ["o", "s", "^"], ["-", "--", ":"]

fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex=True, sharey="row")
for r, (fe, fr, scale, ylab) in enumerate(ROWS):
    for c, (sel, levels, title) in enumerate(COLS):
        ax = axes[r, c]
        ax.axhline(0, color=style.RF_COLOR, lw=1.2, zorder=1)
        for j, lev in enumerate(levels):
            m, lo, hi = summary(sel, lev, fe, fr, scale)
            col = style.SERIES_COLORS[j]
            ax.fill_between(sizes, lo, hi, color=col, alpha=0.12, lw=0, zorder=2)
            ax.plot(sizes, m, color=col, lw=2, ls=STYLES[j], marker=MARKERS[j], ms=5,
                    markeredgecolor="white", markeredgewidth=0.6, label=style.series_label(sel, lev), zorder=3)
        ax.grid(True, color="#f0f0f0"); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if r == 0:
            ax.set_title(title, fontsize=10)
        if r == 1:
            ax.set_xlabel("Number of trees in the forest")
        if c == 0:
            ax.set_ylabel(ylab)
        ax.set_xticks([20, 60, 100, 140, 180])
    axes[r, 1].annotate(" Full forest", (sizes[-1], 0), color=style.RF_COLOR, fontsize=8,
                        ha="left", va="center", annotation_clip=False)

for c in range(2):
    axes[1, c].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False,
                      fontsize=8.5, handlelength=2.6)
fig.tight_layout(rect=(0, 0, 0.96, 1))
fig.savefig(OUT, bbox_inches="tight")

for sel, levels, _ in COLS:
    for lev in levels:
        ma, la, ha = summary(sel, lev, "ens_perf", "rf_perf", 100.0)
        mf, lf, hf = summary(sel, lev, "ens_fair", "rf_fair", 1.0)
        print(f"{style.series_label(sel, lev):11s} 200 trees: acc {ma[-1]:+.2f} [{la[-1]:+.2f},{ha[-1]:+.2f}] pts;"
              f" eqodds {mf[-1]:+.4f} [{lf[-1]:+.4f},{hf[-1]:+.4f}];"
              f" eqodds CI excludes 0 at {sum((hf < 0) | (lf > 0))} of {len(sizes)} sizes;"
              f" acc CI below 0 at {sum(ha < 0)} sizes")
print("saved", OUT)
