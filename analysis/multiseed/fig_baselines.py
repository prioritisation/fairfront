"""Paper figure: Front 1, group thresholds and reweighing against the full forest, on the same cells.

Each point is one dataset and fairness metric, on the tuned forest (accuracy objective, means over
150 splits): accuracy change in points (x) against change in violation (y), both relative to the
full forest of the same split. Only the 4 metrics that group thresholds support are drawn, so the
three methods are compared on the same 20 cells.

Usage: python fig_baselines.py [TABLES_DIR] [OUT_PDF]
Reads primary.csv and s3_baselines.csv (aggregate.py); writes OUT_PDF (default TABLES_DIR/fig_baselines.pdf).
"""
import os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import style  # noqa: E402  (series colours shared with the other paper figures)

T = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "tables")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(T, "fig_baselines.pdf")
p = pd.read_csv(os.path.join(T, "primary.csv")).set_index(["dataset", "metric"])
b = pd.read_csv(os.path.join(T, "s3_baselines.csv"))
cells = b[b.baseline == "hardt_oob"][["dataset", "metric"]].drop_duplicates()
assert len(cells) == 20, len(cells)

def changes(acc, viol, keys):
    rf = p.loc[keys]
    return 100 * (acc.to_numpy() - rf.rf_acc.to_numpy()), viol.to_numpy() - rf.rf_v.to_numpy()

keys = list(zip(cells.dataset, cells.metric))
f1 = p.loc[keys]
series = [("Front 1", *changes(f1.rf_acc + f1.d_acc, f1.f1_v, keys), "o")]
for base, name, marker in (("hardt_oob", "Group thresholds", "^"), ("reweigh", "Reweighing", "s")):
    sub = b[b.baseline == base].set_index(["dataset", "metric"]).loc[keys]
    series.append((name, *changes(sub.base_acc, sub.base_v, keys), marker))

colours = style.as_dict()["series_colors"]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.axhline(0, color="0.6", lw=0.8, ls="--", zorder=0)
ax.axvline(0, color="0.6", lw=0.8, ls="--", zorder=0)
for i, (name, x, y, marker) in enumerate(series):
    ax.scatter(x, y, s=38, marker=marker, color=colours[i], edgecolor="white", linewidth=0.6, label=name, zorder=3)
ax.set_xlabel("Change in accuracy against the full forest (points)")
ax.set_ylabel("Change in violation against the full forest")
ax.legend(frameon=False, loc="lower left")
ax.text(0.98, 0.02, "lower is fairer", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.35")
ax.grid(True, color="0.92", lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT)
print("written", OUT)
for name, x, y, _ in series:
    print(f"{name:17s} accuracy change {x.min():+.2f} to {x.max():+.2f} points; violation change {y.min():+.3f} to {y.max():+.3f}")
