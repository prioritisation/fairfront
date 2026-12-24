"""
Run the experiment on the datasets of the paper and save the results to results/.

Run from the repository root:
    python scripts/precompute_results.py
    python scripts/precompute_results.py --datasets adult compas

Every (performance, fairness) pair gets its own Pareto fronts, and the run is
seeded (--seed) so it reproduces exactly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.experiment import Experiment, ExperimentConfig

DATASETS = ["adult", "compas", "lsac_new", "tcred", "hmda"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets", nargs="+", default=DATASETS,
        help="Datasets to run. Defaults to the five datasets of the paper.",
    )
    parser.add_argument(
        "--n-sims", type=int, default=30,
        help="Number of Monte Carlo simulations per dataset (default: 30).",
    )
    parser.add_argument(
        "--n-trees-max", type=int, default=200,
        help="Maximum number of trees (default: 200, step=20).",
    )
    parser.add_argument(
        "--n-jobs", type=int, default=-1,
        help="Parallel jobs for tree fitting. -1 = all cores (default). "
             "1 = sequential (useful for profiling or debugging).",
    )
    parser.add_argument(
        "--results-dir", default="results",
        help="Where to write results. "
             "so e.g. results/timing keeps a timing-only run out of the charts.",
    )
    parser.add_argument(
        "--seed", type=int, default=ExperimentConfig.__dataclass_fields__["seed"].default,
        help="Base seed; simulation i uses seed+i for its split and forest, so a "
             "rerun with the same seed reproduces every number. Use --seed -1 for "
             "an unseeded run (not reproducible).",
    )
    parser.add_argument(
        "--perf-metrics", nargs="+", default=None,
        help="Performance objectives to pair with every fairness metric. "
             "Defaults to all of metrics.PERFORMANCE_METRICS.",
    )
    parser.add_argument(
        "--max-depth", type=int, default=None,
        help="Cap tree depth (default: unlimited, the standard forest).",
    )
    parser.add_argument(
        "--min-samples-leaf", type=int, default=1,
        help="Smallest leaf size (default 1, the standard forest). Larger values "
             "regularise the trees so they cannot memorise their bootstrap sample.",
    )
    parser.add_argument(
        "--selection-scores", choices=["train", "oob"], default="train",
        help="Where the per-tree selection scores are measured: 'train' (all training "
             "rows, the standard) or 'oob' (each tree on its own out-of-bag rows).",
    )
    parser.add_argument(
        "--save-trees", action="store_true",
        help="Also save per-tree, per-simulation data (<result>.trees.npz): split, "
             "every tree's predictions, scores, depth and leaf count.",
    )
    parser.add_argument(
        "--set-label", default=None,
        help="Write a SET.json into --results-dir with this label, to record what the folder holds.",
    )
    parser.add_argument(
        "--set-note", default="",
        help="One-line description for SET.json (what was changed and why).",
    )
    args = parser.parse_args()
    seed = None if args.seed < 0 else args.seed
    if args.set_label:
        import json
        Path(args.results_dir).mkdir(parents=True, exist_ok=True)
        Path(args.results_dir, "SET.json").write_text(json.dumps({
            "label": args.set_label, "note": args.set_note,
            "changes": {k: v for k, v in (("max_depth", args.max_depth),
                                          ("min_samples_leaf", args.min_samples_leaf),
                                          ("selection_scores", args.selection_scores))
                        if v not in (None, 1, "train")},
        }, indent=1))

    n_trees_list = list(range(20, args.n_trees_max + 1, 20))

    for name in args.datasets:
        print(f"\n{'='*50}")
        print(f"Dataset: {name}  |  sims={args.n_sims}  |  trees={n_trees_list}  |  n_jobs={args.n_jobs}")
        print('='*50)
        cfg = ExperimentConfig(
            dataset=name,
            n_trees_list=n_trees_list,
            n_fronts_list=[1, 2, 3],
            n_simulations=args.n_sims,
            data_dir="data",
            results_dir=args.results_dir,
            logs_dir="logs",
            n_jobs=args.n_jobs,
            seed=seed,
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            selection_scores=args.selection_scores,
            save_trees=args.save_trees,
            **({"performance_metrics": args.perf_metrics} if args.perf_metrics else {}),
        )
        exp = Experiment(cfg)
        exp.run()
        print(f"[done] {name}")


if __name__ == "__main__":
    main()
