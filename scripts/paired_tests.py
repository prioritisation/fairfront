"""Paired significance summary for a result set.

    python scripts/paired_tests.py results                       # the main set
    python scripts/paired_tests.py results_persim/leaf25 --perf accuracy

For every cell (dataset, forest size, strategy, fairness measure) at one
objective, tests whether the ensemble is fairer than the standard forest
across the simulations (paired, test data), adjusts the p-values over all cells
in the table, and prints how many cells are significantly fairer, significantly
LESS fair, or neither, per dataset. Needs result files that have a
.persim.npz sidecar.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import persim, stats  # noqa: E402


def latest(dirpath: str, dataset: str) -> str | None:
    files = sorted(glob.glob(f"{dirpath}/results_{dataset}_*.json"))
    return files[-1] if files else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--perf", default="accuracy", help="performance objective of the cells (default accuracy)")
    ap.add_argument("--n-trees", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.05, help="FDR level (default 0.05)")
    ap.add_argument("--test", choices=["t", "wilcoxon"], default="t")
    ap.add_argument("--datasets", nargs="+", default=["compas", "adult", "lsac_new", "hmda", "tcred"])
    args = ap.parse_args()

    rows = []   # (dataset, key, result)
    for ds in args.datasets:
        f = latest(args.results_dir, ds)
        if f is None:
            continue
        for key, v in persim.load(f).items():
            if key[0] == args.n_trees and key[3] == args.perf:
                rows.append((ds, key, stats.paired_test(v["rf_fair"], v["ens_fair"])))
    if not rows:
        sys.exit("no cells found (missing .persim.npz sidecars, or wrong --perf / --n-trees?)")

    key_p = "p_t" if args.test == "t" else "p_wilcoxon"
    q = stats.benjamini_hochberg(np.array([r[2][key_p] for r in rows]))
    print(f"{args.results_dir}: objective {args.perf}, {args.n_trees} trees, paired {args.test}-test on test-set violation, "
          f"BH false-discovery rate {args.alpha:.0%} over {len(rows)} cells")
    print("%-9s %6s %16s %16s %10s %18s" % ("dataset", "cells", "fairer (sig.)", "LESS fair (sig.)", "neither", "mean rel. gain"))
    for ds in args.datasets:
        idx = [i for i, r in enumerate(rows) if r[0] == ds]
        if not idx:
            continue
        better = sum(1 for i in idx if q[i] < args.alpha and rows[i][2]["mean_diff"] > 0)
        worse = sum(1 for i in idx if q[i] < args.alpha and rows[i][2]["mean_diff"] < 0)
        rel = np.nanmean([rows[i][2]["relative_gain"] for i in idx])
        print("%-9s %6d %16d %16d %10d %+17.1f%%" % (ds, len(idx), better, worse, len(idx) - better - worse, 100 * rel))
    tb = sum(1 for i, r in enumerate(rows) if q[i] < args.alpha and r[2]["mean_diff"] > 0)
    tw = sum(1 for i, r in enumerate(rows) if q[i] < args.alpha and r[2]["mean_diff"] < 0)
    print("%-9s %6d %16d %16d %10d" % ("all", len(rows), tb, tw, len(rows) - tb - tw))


if __name__ == "__main__":
    main()
