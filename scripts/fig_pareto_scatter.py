"""
Paper figure: every tree of one forest in the performance-fairness space,
coloured by Pareto front, with the standard forest as a star.

All points, the star included, use training-set scores: the fronts are
peeled on training scores, so that is the space the selection works in.
The style is set in src/style.py.

Paper version : the first forest of the Section 5.2
runs, i.e. 200 trees, minimum leaf size 5, no depth limit, seed 20260930 and
the same stratified 80/20 split as simulation 0 of src/experiment.py:

    python scripts/fig_pareto_scatter.py --dataset compas --metric equalized_odds \
        --perf accuracy --n-trees 200 --max-depth 0 --min-samples-leaf 5 \
        --seed 20260930 --stratify --out fig_pareto_compas.svg

Earlier version (100 trees, max depth 5, seed 42, unstratified split):

    python scripts/fig_pareto_scatter.py --dataset compas --metric equalized_odds \
        --perf accuracy --n-trees 100 --max-depth 5 --seed 42 --out fig_pareto_compas.svg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import load_dataset                      # noqa: E402
from src.ensemble import FairTreeEnsemble         # noqa: E402
from src.pareto import ParetoFrontier             # noqa: E402
from src.style import (OTHER_TREES_COLOR, RF_COLOR, RF_LABEL,  # noqa: E402
                       SERIES_COLORS)

METRIC_LABELS = {
    "accuracy_difference": "Accuracy Difference",
    "statistical_parity": "Positive Classification Difference",
    "equal_opportunity": "TPR Difference",
    "equalized_odds": "Equalised odds",
    "fpr_difference": "FPR Difference",
    "precision_difference": "Precision Difference",
}
FOREST_LABEL = "Full forest"   # the paper's name for the standard forest of all trees
PERF_LABELS = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced Accuracy"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="compas")
    ap.add_argument("--metric", default="equalized_odds")
    ap.add_argument("--perf", default="accuracy")
    ap.add_argument("--n-trees", type=int, default=100)
    ap.add_argument("--max-depth", type=int, default=5, help="0 = no depth limit")
    ap.add_argument("--min-samples-leaf", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stratify", action="store_true",
                    help="stratify the split by the label, as src/experiment.py does")
    ap.add_argument("--out", default="fig_pareto_compas.svg")
    a = ap.parse_args()
    max_depth = a.max_depth or None

    ds = load_dataset(a.dataset, ROOT / "data")
    X_tr, X_te, y_tr, y_te, i_tr, i_te = train_test_split(
        ds.X, ds.y, np.arange(len(ds.y)), test_size=0.2, random_state=a.seed,
        stratify=ds.y if a.stratify else None)
    fte = FairTreeEnsemble(n_trees=a.n_trees, random_state=a.seed, max_depth=max_depth,
                           min_samples_leaf=a.min_samples_leaf)
    fte.fit(X_tr, y_tr)
    s = fte.evaluate(X_tr, y_tr, ds.sensitive[i_tr], X_te, y_te, ds.sensitive[i_te],
                     fairness_metrics=[a.metric], performance_metrics=[a.perf],
                     n_fronts_list=[1, 2, 3])

    pts = s.per_tree_scores[:, [0, 1]]
    front = np.zeros(a.n_trees, dtype=int)
    seen: set[int] = set()
    for nf in (1, 2, 3):
        sel = set(ParetoFrontier.get_front_indices(pts, nf).tolist())
        for i in sel - seen:
            front[i] = nf
        seen = sel

    rf_x = s.rf_performance_train[a.perf]
    rf_y = s.rf_fairness_train[a.metric]

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    grey = front == 0
    ax.scatter(pts[grey, 0], pts[grey, 1], s=22, color=OTHER_TREES_COLOR, alpha=0.5,
               label="Beyond front 3", zorder=1)
    for nf in (3, 2, 1):
        m = front == nf
        ax.scatter(pts[m, 0], pts[m, 1], s=48 if nf == 1 else 36, color=SERIES_COLORS[nf - 1],
                   edgecolors="white", linewidths=0.6, label=f"Front {nf}", zorder=2 + (3 - nf))
    ax.scatter([rf_x], [rf_y], marker="*", s=260, color=RF_COLOR, edgecolors="white",
               linewidths=0.8, label=FOREST_LABEL, zorder=6)
    ax.annotate(" " + FOREST_LABEL, (rf_x, rf_y), color=RF_COLOR, fontsize=9,
                ha="left", va="bottom", zorder=7)

    ax.set_xlabel(f"{PERF_LABELS.get(a.perf, a.perf)} (training set)")
    ax.set_ylabel(f"{METRIC_LABELS.get(a.metric, a.metric)} violation (training set)")
    ax.grid(True, color="#f0f0f0")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in ("Front 1", "Front 2", "Front 3", "Beyond front 3", FOREST_LABEL)]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(a.out, bbox_inches="tight")

    print(f"{a.dataset} {a.n_trees} trees, max_depth={max_depth}, "
          f"min_samples_leaf={a.min_samples_leaf}, seed={a.seed}, stratify={a.stratify}")
    print(f"forest (train): {a.perf}={rf_x:.4f}, {a.metric}={rf_y:.4f}")
    print(f"forest (test):  {a.perf}={s.rf_performance[a.perf]:.4f}, "
          f"{a.metric}={s.rf_fairness[a.metric]:.4f}")
    print(f"trees (train): {a.perf} {pts[:, 0].min():.4f} to {pts[:, 0].max():.4f}, "
          f"{a.metric} {pts[:, 1].min():.4f} to {pts[:, 1].max():.4f}")
    print("front sizes:", [int((front == k).sum()) for k in (1, 2, 3)])
    print("saved", a.out)


if __name__ == "__main__":
    main()
